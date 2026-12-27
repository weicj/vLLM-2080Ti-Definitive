# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig

from .checkpoint import Qwen4DSpine2Config

ARCHITECTURE = "Qwen4DSpine2DraftModel"
AUX_LAYERS = (20, 24, 28, 32, 34, 36, 38)
QSA_LAYERS = (23, 27, 31, 35, 39)
GDN_LAYERS = (34, 38)


class DSpine2SpeculatorConfig(DFlashSpeculatorConfig):
    speculator_class = "vllm.models.qwen4_exp.nvidia.dspine2.worker.DSpine2Speculator"
    supports_watermarking = False
    num_lookahead_tokens = 0
    num_prefill_lookahead_tokens = 0

    def max_num_draft_seqs(self, max_num_batched_tokens: int) -> int:
        return 1

    @classmethod
    def apply_options(cls, spec) -> None:
        draft = spec.draft_model_config
        hf = draft.hf_config
        raw = getattr(hf, "dspine2_config", None)
        if not isinstance(raw, dict) or raw.get("version") != 2:
            raise ValueError("Expected a version 2 DSpine checkpoint.")
        config = Qwen4DSpine2Config.from_hf_config(hf)
        expected = Qwen4DSpine2Config(use_fp8_weights=config.use_fp8_weights)
        if config != expected or spec.num_speculative_tokens != 7:
            raise ValueError(
                "This DSpine2 route requires the Qwen4 b8 checkpoint and seven drafts."
            )
        target = spec.target_model_config
        if (
            target.architecture != "Qwen4MoeForConditionalGeneration"
            or target.dtype != torch.float16
        ):
            raise ValueError(
                "DSpine2 requires the FP16 compute route for Qwen4-35B-A3B."
            )
        if (
            spec.draft_sample_method != "greedy"
            or spec.rejection_sample_method != "standard"
            or spec.enable_adaptive_verification
            or spec.uses_dynamic_speculative_decoding()
        ):
            raise ValueError(
                "DSpine2 requires fixed greedy proposals and standard verification."
            )
        draft.dtype = torch.float16
        hf.eagle_aux_hidden_state_layer_ids = list(AUX_LAYERS)
