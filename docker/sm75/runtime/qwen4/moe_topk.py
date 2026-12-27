# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental inference-time expert counts for the Qwen4 SM75 target."""

import torch

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)


@triton.jit
def _rescale_routed_weights(
    logits,
    weights,
    stride_token: tl.constexpr,
    stride_expert: tl.constexpr,
    num_experts: tl.constexpr,
    routed_topk: tl.constexpr,
    training_topk: tl.constexpr,
    block_experts: tl.constexpr,
    block_weights: tl.constexpr,
):
    token = tl.program_id(0)
    ranks = tl.arange(0, block_experts)
    row = tl.load(
        logits + token * stride_token + ranks * stride_expert,
        ranks < num_experts,
        other=-float("inf"),
    ).to(tl.float32)
    # The softmax denominator cancels in Eq. (4) of Ebing & Glavaš.
    scores = tl.sort(row, descending=True)
    mass = tl.exp(scores - tl.max(row, axis=0))
    selected = tl.sum(tl.where(ranks < routed_topk, mass, 0.0), axis=0)
    reference = tl.sum(tl.where(ranks < training_topk, mass, 0.0), axis=0)
    slots = tl.arange(0, block_weights)
    addresses = weights + token * routed_topk + slots
    routed = tl.load(addresses, slots < routed_topk, other=0.0)
    tl.store(addresses, routed * (selected / reference), slots < routed_topk)


class Qwen4CalibratedTopKRouter(FusedTopKRouter):
    def __init__(self, top_k: int, num_experts: int, training_topk: int):
        super().__init__(top_k=top_k, global_num_experts=num_experts)
        self.training_topk = training_topk

    @property
    def supports_monolithic_kernels(self) -> bool:
        return False

    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weights, ids = super()._compute_routing(
            hidden_states, router_logits, indices_type, input_ids=input_ids
        )
        if weights.numel():
            _rescale_routed_weights[(weights.shape[0],)](
                router_logits,
                weights,
                router_logits.stride(0),
                router_logits.stride(1),
                self.global_num_experts,
                self.top_k,
                self.training_topk,
                triton.next_power_of_2(self.global_num_experts),
                triton.next_power_of_2(self.top_k),
            )
        return weights, ids


def make_qwen4_moe_router(vllm_config: VllmConfig) -> FusedTopKRouter | None:
    options = vllm_config.additional_config
    if not isinstance(options, dict) or "qwen4_moe" not in options:
        return None

    settings = options["qwen4_moe"]
    if not isinstance(settings, dict) or settings.keys() - {"top_k", "norm_calibration"}:
        raise ValueError(
            "additional_config.qwen4_moe accepts top_k and norm_calibration"
        )

    config = vllm_config.model_config.hf_text_config
    training_topk = config.num_experts_per_tok
    top_k = settings.get("top_k", training_topk)
    calibration = settings.get("norm_calibration", "none")
    if type(top_k) is not int or not 1 <= top_k <= config.num_experts:
        raise ValueError(f"qwen4_moe.top_k must be an integer in [1, {config.num_experts}]")
    if calibration not in ("none", "token_alpha"):
        raise ValueError("qwen4_moe.norm_calibration must be none or token_alpha")
    if top_k == training_topk:
        return None

    if current_platform.get_device_capability() != (7, 5):
        raise ValueError("qwen4_moe expert count override requires an SM75 GPU")
    if vllm_config.parallel_config.enable_eplb:
        raise ValueError("qwen4_moe expert count override requires EPLB to be disabled")
    if vllm_config.aux_output_config.enable_return_routed_experts:
        raise ValueError("qwen4_moe expert count override cannot return routed experts")

    renormalize = getattr(config, "norm_topk_prob", True)
    if calibration == "token_alpha" and not renormalize:
        raise ValueError("qwen4_moe token_alpha requires normalized routing weights")
    logger.info_once(
        "Qwen4 routed experts per token: %d (checkpoint: %d, calibration: %s).",
        top_k,
        training_topk,
        calibration,
    )
    if calibration == "token_alpha":
        return Qwen4CalibratedTopKRouter(top_k, config.num_experts, training_topk)
    return FusedTopKRouter(top_k, config.num_experts, renormalize=renormalize)
