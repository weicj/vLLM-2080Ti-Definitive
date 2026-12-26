# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (C) 2026 Tencent
# Adapted from Tencent/DSpine (63d70e56a381c0e11c648a1a57746f9bbdb273a7).
# The port uses FP16 tensor cores and vLLM's tensor-parallel collectives.

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton

from vllm.config import VllmConfig
from vllm.distributed import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)

from .checkpoint import Qwen4DSpine2Config
from .config import DSpine2SpeculatorConfig
from .kernels import (
    _aux5_rmsnorm_kernel,
    _clsm_gate_apply_add_kernel,
    _conv2_residual_norm_kernel,
    _conv2_prepare_kernel,
    _entry_dual_eh_norm_kernel,
    _gdn_conv4_silu_l2norm_prep_kernel,
    _gdn_state_wy7_gated_norm_kernel,
    _qsa_combine_blk7_sink_gate_kernel,
    _qsa_qkv_exact_prep_kernel,
    _qsa_splitk_indirect_flash_kernel,
    _qsp_spine7_fused_kernel,
    _rmsnorm_kernel,
    _slot_init_assemble_with_ctx0_kernel,
    _swiglu_kernel,
    choose_qsa_split_k,
    max_qsa_split_rows,
)
from .kernels import (
    _anchor_rows_local_kernel,
    _add_and_rmsnorm_kernel,
    _score_sharded_candidates_kernel,
    _pfx7_kv_store_and_attn_kernel,
    _qsp_core_dyn_softmax_kernel,
    _qsp_rms_writeback_ctx_rmsnorm_kernel,
    _tail_select_argmax_kernel,
    _tail_innov_finish_kernel,
    _tail_innov_prep_kernel,
    _weighted_gather_acc_2d_kernel,
)


def _fp16_weight(weight: torch.Tensor) -> torch.Tensor:
    return weight.to(torch.float16).contiguous()


@dataclass(frozen=True)
class QSAKVPoolDesc:
    """FP8 target K/V views in [page, head, token, dimension] order."""

    k_buf: torch.Tensor
    v_buf: torch.Tensor
    k_global_scale: float = 1.0
    v_global_scale: float = 1.0

    @classmethod
    def from_plain_tensors(
        cls, k_buf, v_buf, *, k_global_scale=1.0, v_global_scale=1.0
    ):
        if (
            k_buf.ndim != 4
            or k_buf.dtype != torch.uint8
            or k_buf.shape != v_buf.shape
            or k_buf.shape[-1] != 256
            or k_buf.stride(-1) != 1
            or v_buf.stride(-1) != 1
        ):
            raise ValueError("DSpine2 requires the SM75 paged FP8 QSA cache layout.")
        return cls(k_buf, v_buf, k_global_scale, v_global_scale)


class DSpine2GraphWorkspace:
    """Static pre-allocated scratch buffers for zero-allocation CUDA-Graph draft execution."""

    def __init__(
        self,
        max_bs: int,
        cfg: Qwen4DSpine2Config,
        device: torch.device,
        *,
        num_sms: int = 78,
        local_q_heads: int = 16,
        local_kv_heads: int = 2,
        local_v_heads: int = 32,
        tp_size: int = 1,
        clsm_gate_rank: int = 128,
    ):
        B = cfg.num_proposals  # 7
        H = cfg.hidden_size  # 2048
        K_cand_cap = max(2048, int(cfg.pass1_topk_cand))
        max_rows = max_bs * B
        max_snd = max_bs * (B - 1)
        g_per_kv = local_q_heads // local_kv_heads
        m_grp = B * g_per_kv

        self.max_bs = max_bs
        self.k_cand = int(cfg.pass1_topk_cand)

        # Entry scratch
        self.aux_norm_cat = torch.empty(
            (max_bs, 5 * H), device=device, dtype=torch.float16
        )
        self.mtp_cat = torch.empty((max_bs, 2 * H), device=device, dtype=torch.float16)
        self.si_cat = torch.empty((max_bs, 2 * H), device=device, dtype=torch.float16)
        self.anc_rms = torch.empty((max_bs,), device=device, dtype=torch.float32)
        self.ctx5_norm = torch.empty(
            (5 * max_bs, H), device=device, dtype=torch.float16
        )
        self.h_buf = torch.empty((max_bs, B, H), device=device, dtype=torch.float16)
        self.hn_buf = torch.empty((max_bs, B, H), device=device, dtype=torch.float16)
        self.hn_conv = torch.empty((max_bs, B, H), device=device, dtype=torch.float16)

        # QSA scratch (compact flat `o_part` saves ~220 MB while unlocking SPLIT_K up to 64)
        split_rows = max_qsa_split_rows(max_bs, num_sms, local_kv_heads)
        self.q_grp = torch.empty(
            (max_bs, local_kv_heads, m_grp, 256), device=device, dtype=torch.float16
        )
        self.k_blk = torch.empty(
            (max_bs, local_kv_heads, B, 256), device=device, dtype=torch.float16
        )
        self.v_blk = torch.empty(
            (max_bs, local_kv_heads, B, 256), device=device, dtype=torch.float16
        )
        self.o_part = torch.empty(
            (split_rows, m_grp, 256), device=device, dtype=torch.float32
        )
        self.lse_part = torch.empty(
            (split_rows, m_grp), device=device, dtype=torch.float32
        )
        self.ao_heads = torch.empty(
            (max_bs, B, local_q_heads * 256), device=device, dtype=torch.float16
        )
        self.mlp_act_bf = torch.empty(
            (max_rows, cfg.dense_intermediate_size // tp_size),
            device=device,
            dtype=torch.float16,
        )
        self.qsa_stats = torch.empty(
            (max_bs, B, 2 * local_q_heads), device=device, dtype=torch.float32
        )

        # GDN scratch
        self.gdn_q = torch.empty(
            (max_bs, local_v_heads, B, 128), device=device, dtype=torch.float32
        )
        self.gdn_k = torch.empty(
            (max_bs, local_v_heads, B, 128), device=device, dtype=torch.float32
        )
        self.gdn_v = torch.empty(
            (max_bs, local_v_heads, B, 128), device=device, dtype=torch.float32
        )
        self.gdn_g = torch.empty(
            (max_bs, local_v_heads, B), device=device, dtype=torch.float32
        )
        self.gdn_beta = torch.empty(
            (max_bs, local_v_heads, B), device=device, dtype=torch.float32
        )
        self.gdn_ogated = torch.empty(
            (max_rows, local_v_heads * 128), device=device, dtype=torch.float16
        )

        # TP all-reduce scratch (`[N_rows, 2048 + 2048 + clsm_gate_rank]` fp32 = 3.8 MB at bs=32)
        self.tp_comm_f32 = (
            torch.empty(
                (max_rows, 2 * H + clsm_gate_rank), device=device, dtype=torch.float32
            )
            if tp_size > 1
            else None
        )

        # QSP scratch
        K_dyn = cfg.qsp_top_clusters * cfg.qsp_cluster_cap
        self.qsp_hq_n = torch.empty((max_snd, H), device=device, dtype=torch.float16)
        self.qsp_vact = torch.empty(
            (max_snd, cfg.qsp_translator_rank), device=device, dtype=torch.float16
        )
        self.qsp_logits_core_local = torch.zeros(
            (max_snd, cfg.qsp_core_k),
            device=device,
            dtype=torch.float16,
        )
        self.qsp_logits_dyn = torch.empty(
            (max_snd, max(K_dyn, 16)), device=device, dtype=torch.float32
        )
        self.qsp_core_emb = torch.empty(
            (max_snd, H), device=device, dtype=torch.float16
        )
        self.qsp_e_partial = torch.empty(
            (max_snd, H), device=device, dtype=torch.float32
        )
        self.qsp_p_core = torch.empty(
            (max_snd, cfg.qsp_core_k), device=device, dtype=torch.float16
        )
        self.qsp_p_dyn = torch.empty(
            (max_snd, max(K_dyn, 16)), device=device, dtype=torch.float16
        )
        self.qsp_en7 = torch.empty((max_bs, B, H), device=device, dtype=torch.float16)
        self.qsp_hn7 = torch.empty((max_bs, B, H), device=device, dtype=torch.float16)
        self.qsp_u = torch.empty(
            (max_bs, B, cfg.qsp_spine_dim), device=device, dtype=torch.float32
        )
        self.qsp_umod = torch.empty(
            (max_bs, B, cfg.qsp_spine_dim), device=device, dtype=torch.float16
        )
        self.qsp_steer_in = torch.empty(
            (max_bs, B, cfg.qsp_spine_dim * 2), device=device, dtype=torch.float16
        )

        # Pass-1 Fast Top-K & Tail Corrector scratch
        self.tail_cat_fp16 = torch.empty(
            (max_bs, 3 * H), device=device, dtype=torch.float16
        )
        self.tail_innov = torch.empty(
            (max_bs, H + cfg.qsp_spine_dim), device=device, dtype=torch.float16
        )
        self.tail_swiglu_fp16 = torch.empty(
            (max_bs, cfg.tail_intermediate_size), device=device, dtype=torch.float16
        )
        self.tail_m = torch.empty((max_bs, H), device=device, dtype=torch.float16)
        self.tail_mn_fp16 = torch.empty((max_bs, H), device=device, dtype=torch.float16)
        self.tail_ao = torch.empty((max_bs, H), device=device, dtype=torch.float16)
        self.tail_k = torch.empty(
            (max_bs, cfg.tail_num_heads, B, H // cfg.tail_num_heads),
            device=device,
            dtype=torch.float32,
        )
        self.tail_v = torch.empty(
            (max_bs, cfg.tail_num_heads, B, H // cfg.tail_num_heads),
            device=device,
            dtype=torch.float32,
        )

        self.cand_scores = torch.empty(
            (max_bs, K_cand_cap), device=device, dtype=torch.float32
        )
        self.cur_tok = torch.empty((max_bs,), device=device, dtype=torch.int64)
        self.out_toks = torch.empty((max_bs, B), device=device, dtype=torch.int64)
        self.tail_anchor = torch.empty(
            (max_bs, 2, H), device=device, dtype=torch.float16
        )
        # Exact E4M3-FP8 -> FP16 lookup table matching the reference software formula.
        u = torch.arange(256, device=device, dtype=torch.int32)
        mag = u & 127
        exp = (mag >> 3) - 7
        frac = (mag & 7).to(torch.float32) * 0.125
        val = torch.where(
            exp == -7,
            frac * 0.015625,
            (1.0 + frac) * torch.exp2(exp.to(torch.float32)),
        )
        val = torch.where((u & 128) != 0, -val, val)
        self.qsa_dq_lut = val.to(torch.float16).contiguous()


class Qwen4DSpine2DraftModel(nn.Module):
    """Qwen4 b8 draft weights and tensor-parallel proposal computation."""

    speculator_config_class = DSpine2SpeculatorConfig

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.cfg = Qwen4DSpine2Config.from_hf_config(vllm_config.model_config.hf_config)
        self.block_size = self.cfg.block_size
        self.num_proposals = self.cfg.num_proposals
        self._raw_state: Dict[str, torch.Tensor] = {}
        self._packed: bool = False
        self._ws: Optional[DSpine2GraphWorkspace] = None
        self._tp_rank: int = 0
        self._tp_size: int = 1
        self._clsm_gate_rank: int = 128

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> set[str]:
        loaded = set()
        for name, tensor in weights:
            clean = name[len("model.") :] if name.startswith("model.") else name
            self._raw_state[clean] = tensor.detach()
            loaded.add(name)
        return loaded

    def _tp_all_reduce_inplace(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor_model_parallel_all_reduce(tensor) if self._tp_size > 1 else tensor

    @torch.no_grad()
    def _local_vocab_rows(self, weight, ids):
        local_ids = ids - self.vocab_start
        owned = (local_ids >= 0) & (local_ids < self.vocab_shard_size)
        rows = F.embedding(local_ids.clamp(0, self.vocab_shard_size - 1), weight)
        return rows.masked_fill_(~owned[..., None], 0)

    def bind_target_vocab_and_pack(
        self,
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        device: Optional[torch.device] = None,
        max_bs: int = 32,
        tp_rank: int = 0,
        tp_size: int = 1,
    ) -> None:
        """Pack projections, shard QSA/GDN across TP, pre-fold norms/scales, and quantize to FP8."""
        if (
            self._packed
            and self._ws is not None
            and self._ws.max_bs >= max_bs
            and self._tp_size == tp_size
            and self._tp_rank == tp_rank
        ):
            return
        dev = device or embed_weight.device
        cfg = self.cfg
        if cfg.qsa_num_heads % tp_size != 0 or 32 % tp_size != 0 or 16 % tp_size != 0:
            raise ValueError(
                f"Qwen4-DSpine2 requires tp_size dividing 16 QSA heads and 16/32 GDN heads, got tp_size={tp_size}."
            )

        self._tp_rank = int(tp_rank)
        self._tp_size = int(tp_size)

        self._local_q_heads = cfg.qsa_num_heads // tp_size
        self._local_kv_heads = max(1, cfg.qsa_num_kv_heads // tp_size)
        self._g_per_kv = self._local_q_heads // self._local_kv_heads
        self._m_grp = cfg.num_proposals * self._g_per_kv
        self._m_pad = max(16, triton.next_power_of_2(self._m_grp))
        self._local_v_heads = 32 // tp_size
        self._local_k_heads = 16 // tp_size

        q_h0 = tp_rank * self._local_q_heads
        q_h1 = q_h0 + self._local_q_heads
        if cfg.qsa_num_kv_heads >= tp_size:
            kv_h0 = tp_rank * self._local_kv_heads
        else:
            kv_rep = tp_size // cfg.qsa_num_kv_heads
            kv_h0 = tp_rank // kv_rep
        kv_h1 = kv_h0 + self._local_kv_heads
        hv0 = tp_rank * self._local_v_heads
        hv1 = hv0 + self._local_v_heads
        hk0 = tp_rank * self._local_k_heads
        hk1 = hk0 + self._local_k_heads
        sd = {k: v.to(dev) for k, v in self._raw_state.items()}

        self.device = dev
        if dev.type == "cuda":
            props = torch.cuda.get_device_properties(dev)
            self._num_sms = int(props.multi_processor_count)
            self._qsa_num_stages = (
                2 if int(props.shared_memory_per_multiprocessor) >= 163840 else 1
            )
        else:
            self._num_sms = 78
            self._qsa_num_stages = 1

        self.embed_w = embed_weight
        self.head_w = lm_head_weight
        self.vocab_shard_size = embed_weight.shape[0]
        self.vocab_start = tp_rank * self.vocab_shard_size

        self.core_ids = sd["bridge.core_ids"].long().contiguous()
        if cfg.qsp_core_k % tp_size:
            raise ValueError("Qwen4-DSpine2 requires qsp_core_k divisible by TP.")
        self._core_k_local = cfg.qsp_core_k // tp_size
        self._core_k_start = self._tp_rank * self._core_k_local
        self._core_k_end = self._core_k_start + self._core_k_local
        lm_core_full = self._tp_all_reduce_inplace(
            self._local_vocab_rows(self.head_w, self.core_ids)
        )
        self.lm_core_t = lm_core_full.to(torch.float16).t().contiguous()
        emb_core_full = self._tp_all_reduce_inplace(
            self._local_vocab_rows(self.embed_w, self.core_ids)
        )
        self.emb_core_bf = emb_core_full[
            self._core_k_start : self._core_k_end
        ].contiguous()

        # 1. Pre-folded Entry & 5-Layer Target Context Conditioning
        self.aux_norm_w5 = torch.stack(
            [sd[f"aux_fusion.norms.{i}.weight"] for i in range(5)], dim=0
        ).contiguous()
        self.aux_down = _fp16_weight(
            sd["aux_fusion.down.weight"],
        )
        self.aux_up_w = sd["aux_fusion.up.weight"].to(torch.float16).contiguous()

        self.mtp_ew = sd["mtp_slot0.enorm.weight"].to(torch.float16).contiguous()
        self.mtp_hw = sd["mtp_slot0.hnorm.weight"].to(torch.float16).contiguous()
        mtp_eh_gated = (
            sd["mtp_slot0.eh_proj.weight"].float()
            * sd["mtp_slot0.gate"].float()[:, None]
        )
        self.mtp_eh = _fp16_weight(
            mtp_eh_gated.to(torch.float16),
        )

        self.si_ew = sd["slot_init.enorm.weight"].to(torch.float16).contiguous()
        self.si_hw = sd["slot_init.hnorm.weight"].to(torch.float16).contiguous()
        self.si_down = _fp16_weight(
            sd["slot_init.down.weight"],
        )
        self.si_up = sd["slot_init.up"].to(torch.float16).contiguous()
        self.si_embed = sd["slot_init.slot_embed"].to(torch.float16).contiguous()

        self.ctx_proj = _fp16_weight(
            sd["context_proj.weight"],
        )
        self.ctx_norm_w = sd["context_norm.weight"].to(torch.float16).contiguous()
        probs_5x6 = (
            F.softmax(sd["layer_fusion_weights"].float(), dim=-1)
            .to(torch.float16)
            .contiguous()
        )
        self.probs_5x6_t = probs_5x6.t().contiguous()
        w_ci_list = []
        for li in range(cfg.num_hidden_layers):
            w_ci = (
                sd[f"layers.{li}.ctx_inject_proj.weight"].float()
                * sd[f"layers.{li}.ctx_inject_gate"].float()[:, None]
            )
            w_ci_list.append(w_ci.to(torch.float16).t().contiguous())
        self.w_ctx_inject_5_t = torch.stack(w_ci_list, dim=0).contiguous()

        inv_freq = 1.0 / (
            cfg.rope_theta
            ** (
                torch.arange(0, cfg.qsa_rotary_dim, 2, device=dev, dtype=torch.float32)
                / float(cfg.qsa_rotary_dim)
            )
        )
        self.rope_inv_freq = inv_freq.contiguous()

        # 2. Pack 5 Decoder Layers (`QSA` + `CLSM GDN` + `DenseSwiGLU`) with exact TP head slicing
        self.layers_pack: List[dict] = []
        for li in range(cfg.num_hidden_layers):
            p = f"layers.{li}"
            wq_full = sd[f"{p}.qsa_reader.q_proj.weight"]
            wk_full = sd[f"{p}.qsa_reader.k_proj.weight"]
            wv_full = sd[f"{p}.qsa_reader.v_proj.weight"]

            wq = wq_full[q_h0 * 512 : q_h1 * 512, :].contiguous()
            wk = wk_full[kv_h0 * 256 : kv_h1 * 256, :].contiguous()
            wv = wv_full[kv_h0 * 256 : kv_h1 * 256, :].contiguous()
            w_qkv = torch.cat((wq, wk, wv), dim=0).contiguous()
            w_kv = torch.cat((wk, wv), dim=0).contiguous()
            o_proj_tp = sd[f"{p}.qsa_reader.o_proj.weight"][
                :, q_h0 * 256 : q_h1 * 256
            ].contiguous()
            mlp_width = cfg.dense_intermediate_size // tp_size
            mlp_shard = slice(tp_rank * mlp_width, (tp_rank + 1) * mlp_width)
            w_gu = torch.cat(
                (
                    sd[f"{p}.mlp.gate_proj.weight"][mlp_shard],
                    sd[f"{p}.mlp.up_proj.weight"][mlp_shard],
                ),
                dim=0,
            )

            q_norm_1p = (1.0 + sd[f"{p}.qsa_reader.q_norm.weight"].float()).contiguous()
            k_norm_1p = (1.0 + sd[f"{p}.qsa_reader.k_norm.weight"].float()).contiguous()
            q_scale_1p = (
                (1.0 + sd[f"{p}.qsa_reader.q_scale"].float())
                .view(cfg.qsa_num_heads, 256)[q_h0:q_h1]
                .contiguous()
            )
            qsa_sink_tp = (
                sd[f"{p}.qsa_reader.sink_logits"].float()[q_h0:q_h1].contiguous()
            )

            g_mode = cfg.gdn_modes[li] if cfg.enable_clsm_gdn else "none"
            g_lid = cfg.gdn_layer_map[li] if cfg.enable_clsm_gdn else None
            gdn_d = None
            if (
                cfg.enable_clsm_gdn
                and g_lid is not None
                and g_mode in ("readonly", "inblock_wy")
            ):
                gp = f"{p}.gdn_reader"
                cp = f"{p}.clsm_gate"
                gq_tp = sd[f"{gp}.q_proj.weight"][hk0 * 128 : hk1 * 128, :].contiguous()
                gz_tp = sd[f"{gp}.in_proj_z.weight"][
                    hv0 * 128 : hv1 * 128, :
                ].contiguous()
                gout_tp = sd[f"{gp}.out_proj.weight"][
                    :, hv0 * 128 : hv1 * 128
                ].contiguous()
                conv_q_tp = (
                    sd[f"{gp}.conv_q_weight"][hk0 * 128 : hk1 * 128, :]
                    .to(torch.float16)
                    .contiguous()
                )
                if g_mode == "readonly":
                    w_qz = torch.cat((gq_tp, gz_tp), dim=0).contiguous()
                    gdn_d = {
                        "mode": "readonly",
                        "target_lid": int(g_lid),
                        "w_qz": _fp16_weight(
                            w_qz,
                        ),
                        "w_q": _fp16_weight(
                            gq_tp,
                        ),
                        "w_z": _fp16_weight(
                            gz_tp,
                        ),
                        "conv_w": conv_q_tp,
                        "norm_w": sd[f"{gp}.norm.weight"]
                        .to(torch.float16)
                        .contiguous(),
                        "out_proj": _fp16_weight(
                            gout_tp,
                        ),
                        "dummy_f32": torch.zeros(
                            (self._local_v_heads,), device=dev, dtype=torch.float32
                        ),
                    }
                else:
                    kv_full = sd[f"{gp}.kv_proj.weight"]
                    gk_tp = kv_full[hk0 * 128 : hk1 * 128, :]
                    gv_tp = kv_full[2048 + hv0 * 128 : 2048 + hv1 * 128, :]
                    gkv_tp = torch.cat((gk_tp, gv_tp), dim=0).contiguous()
                    ga_tp = sd[f"{gp}.in_proj_a.weight"][hv0:hv1, :].contiguous()
                    gb_tp = sd[f"{gp}.in_proj_b.weight"][hv0:hv1, :].contiguous()
                    w_kvzab = torch.cat(
                        (gkv_tp, gz_tp, ga_tp, gb_tp), dim=0
                    ).contiguous()
                    w_qkv_bnd = torch.cat((gq_tp, gkv_tp), dim=0).contiguous()

                    ckv_full = sd[f"{gp}.conv_kv_weight"]
                    conv_qkv = torch.cat(
                        (
                            sd[f"{gp}.conv_q_weight"][hk0 * 128 : hk1 * 128, :],
                            ckv_full[hk0 * 128 : hk1 * 128, :],
                            ckv_full[2048 + hv0 * 128 : 2048 + hv1 * 128, :],
                        ),
                        dim=0,
                    )
                    gdn_d = {
                        "mode": "inblock_wy",
                        "target_lid": int(g_lid),
                        "w_q": _fp16_weight(
                            gq_tp,
                        ),
                        "w_kvzab": _fp16_weight(
                            w_kvzab,
                        ),
                        "w_qkv_bnd": _fp16_weight(
                            w_qkv_bnd,
                        ),
                        "conv_w": conv_qkv.to(torch.float16).contiguous(),
                        "dt_bias": sd[f"{gp}.dt_bias"].float()[hv0:hv1].contiguous(),
                        "A_log": sd[f"{gp}.A_log"].float()[hv0:hv1].contiguous(),
                        "norm_w": sd[f"{gp}.norm.weight"]
                        .to(torch.float16)
                        .contiguous(),
                        "out_proj": _fp16_weight(
                            gout_tp,
                        ),
                    }
                s_down_full = sd[f"{cp}.s_down.weight"].float()
                s_down_tp = torch.cat(
                    (
                        s_down_full[:, q_h0:q_h1],
                        s_down_full[
                            :, cfg.qsa_num_heads + q_h0 : cfg.qsa_num_heads + q_h1
                        ],
                    ),
                    dim=1,
                ).contiguous()
                gdn_d["gate_base_scale"] = sd[f"{cp}.base_scale"].float().contiguous()
                gdn_d["gate_h_down_w"] = (
                    sd[f"{cp}.h_down.weight"].to(torch.float16).contiguous()
                )
                gdn_d["gate_s_down_w"] = s_down_tp
                gdn_d["gate_s_down_b"] = sd[f"{cp}.s_down.bias"].float().contiguous()
                gdn_d["gate_up_w"] = (
                    sd[f"{cp}.gate_up.weight"].to(torch.float16).contiguous()
                )

            self.layers_pack.append(
                {
                    "qsa_lid": int(cfg.qsa_target_layers[li]),
                    "in_norm_w": sd[f"{p}.input_layernorm.weight"]
                    .to(torch.float16)
                    .contiguous(),
                    "post_norm_w": sd[f"{p}.post_attention_layernorm.weight"]
                    .to(torch.float16)
                    .contiguous(),
                    "attn_conv_base": sd[f"{p}.attn_conv.base_kernel"]
                    .to(torch.float16)
                    .contiguous(),
                    "attn_conv_proj": sd[f"{p}.attn_conv.kernel_projection.weight"]
                    .to(torch.float16)
                    .contiguous(),
                    "mlp_conv_base": sd[f"{p}.mlp_conv.base_kernel"]
                    .to(torch.float16)
                    .contiguous(),
                    "mlp_conv_proj": sd[f"{p}.mlp_conv.kernel_projection.weight"]
                    .to(torch.float16)
                    .contiguous(),
                    "qsa_w_qkv": _fp16_weight(
                        w_qkv,
                    ),
                    "qsa_w_q": _fp16_weight(
                        wq,
                    ),
                    "qsa_w_kv": _fp16_weight(
                        w_kv,
                    ),
                    "qsa_o_proj": _fp16_weight(
                        o_proj_tp,
                    ),
                    "qsa_q_norm_1p": q_norm_1p,
                    "qsa_k_norm_1p": k_norm_1p,
                    "qsa_q_scale_1p": q_scale_1p,
                    "qsa_sink": qsa_sink_tp,
                    "qsa_oadapt_down": sd[f"{p}.qsa_reader.o_adapt_down.weight"]
                    .to(torch.float16)
                    .contiguous(),
                    "qsa_oadapt_up": sd[f"{p}.qsa_reader.o_adapt_up.weight"]
                    .to(torch.float16)
                    .contiguous(),
                    "gdn": gdn_d,
                    "mlp_w_gu": _fp16_weight(
                        w_gu,
                    ),
                    "mlp_down": _fp16_weight(
                        sd[f"{p}.mlp.down_proj.weight"][:, mlp_shard],
                    ),
                }
            )

        self.final_norm_w = sd["norm.weight"].to(torch.float16).contiguous()

        # 3. Pack QSP-Bridge
        self.cluster_token_ids = (
            sd["bridge.cluster_token_ids"].to(torch.int32).contiguous()
        )
        self.cluster_is_novel = (
            sd["bridge.cluster_is_novel"].to(torch.bool).contiguous()
        )

        B = cfg.num_proposals
        nh_q = cfg.qsp_num_heads
        slopes_q = torch.tensor(
            [-0.25 * (2.0 ** (i / max(1, nh_q - 1))) for i in range(nh_q)],
            device=dev,
            dtype=torch.float32,
        )
        dist_q = (
            (
                torch.arange(B, device=dev).unsqueeze(1)
                - torch.arange(B, device=dev).unsqueeze(0)
            )
            .clamp_min(0)
            .float()
        )
        self.qsp_alibi = (slopes_q.view(nh_q, 1, 1) * dist_q.unsqueeze(0)).contiguous()

        self.qsp_hops: List[dict] = []
        num_hops = cfg.num_hidden_layers - 1
        for hop in range(num_hops):
            w_rgd = torch.cat(
                (
                    sd[f"bridge.read_gate.{hop}.weight"],
                    sd[f"bridge.read_down.{hop}.weight"],
                ),
                dim=0,
            ).contiguous()
            w_hna = torch.cat(
                (
                    sd["bridge.pfx_q.weight"],
                    sd["bridge.gate_q.weight"],
                    sd[f"bridge.ctx_mods.{hop}.weight"],
                ),
                dim=0,
            ).contiguous()
            w_ena = torch.cat(
                (
                    sd["bridge.pfx_k.weight"],
                    sd["bridge.pfx_v.weight"],
                    sd["bridge.adj_v.weight"],
                    sd["bridge.gate_e.weight"],
                    sd[f"bridge.steer_e_projs.{hop}.weight"],
                ),
                dim=0,
            ).contiguous()
            beta_v = float(
                (
                    0.5 + 11.5 * torch.sigmoid(sd["bridge.raw_inv_temp"][hop].float())
                ).item()
            )
            w_sc_v = float(sd["bridge.write_scales"][hop].float().item())
            st_sc_v = float(sd["bridge.steer_scales"][hop].float().item())
            res_sc_v = float(sd["bridge.read_res_scales"][hop].float().item())
            read_up_scaled = (
                (sd[f"bridge.read_up.{hop}.weight"].float() * res_sc_v)
                .to(torch.float16)
                .contiguous()
            )
            steer_out_scaled = (
                (sd[f"bridge.steer_out_projs.{hop}.weight"].float() * st_sc_v)
                .to(torch.float16)
                .contiguous()
            )
            self.qsp_hops.append(
                {
                    "read_norm_w": sd[f"bridge.read_norms.{hop}.weight"]
                    .to(torch.float16)
                    .contiguous(),
                    "w_read_gd": _fp16_weight(
                        w_rgd,
                    ),
                    "read_up_w": read_up_scaled,
                    "router_w": _fp16_weight(
                        sd[f"bridge.cluster_routers.{hop}.weight"],
                    ),
                    "beta": beta_v,
                    "emb_norm_w": sd[f"bridge.emb_norms.{hop}.weight"]
                    .to(torch.float16)
                    .contiguous(),
                    "state_norm_w": sd[f"bridge.state_norms.{hop}.weight"]
                    .to(torch.float16)
                    .contiguous(),
                    "w_hn_all": _fp16_weight(
                        w_hna,
                    ),
                    "w_en_all": _fp16_weight(
                        w_ena,
                    ),
                    "gate_bias": sd["bridge.gate_biases"][hop].float().contiguous(),
                    "rec_bias": sd["bridge.rec_gate_biases"][max(0, hop - 1)]
                    .float()
                    .contiguous(),
                    "write_proj": _fp16_weight(
                        sd[f"bridge.write_projs.{hop}.weight"],
                    ),
                    "write_scale": w_sc_v,
                    "steer_out": _fp16_weight(
                        steer_out_scaled,
                    ),
                }
            )

        self.innov_norm_w = (
            sd["bridge.innov_norm.weight"].to(torch.float16).contiguous()
        )
        self.spine_norm_w = (
            sd["bridge.spine_norm.weight"].to(torch.float16).contiguous()
        )
        self.innov_down = _fp16_weight(
            sd["bridge.innov_down.weight"],
        )
        self.innov_up = _fp16_weight(
            sd["bridge.innov_up.weight"],
        )

        # 4. Pack L2-Resident `CausalTailCorrector`
        self.tail_hn_w = (
            sd["tail_corrector.h_norm.weight"].to(torch.float16).contiguous()
        )
        self.tail_en_w = (
            sd["tail_corrector.embed_norm.weight"].to(torch.float16).contiguous()
        )
        self.tail_ln_w = (
            sd["tail_corrector.lm_norm.weight"].to(torch.float16).contiguous()
        )
        t_gu = torch.cat(
            (
                sd["tail_corrector.gate_proj.weight"],
                sd["tail_corrector.up_proj.weight"],
            ),
            dim=0,
        ).contiguous()
        t_qkv = torch.cat(
            (
                sd["tail_corrector.pfx_q.weight"],
                sd["tail_corrector.pfx_k.weight"],
                sd["tail_corrector.pfx_v.weight"],
            ),
            dim=0,
        ).contiguous()
        self.tail_w_gu = _fp16_weight(
            t_gu,
        )
        self.tail_down = _fp16_weight(
            sd["tail_corrector.down_proj.weight"],
        )
        self.tail_pfx_norm_w = (
            sd["tail_corrector.pfx_norm.weight"].to(torch.float16).contiguous()
        )
        self.tail_w_qkv = _fp16_weight(
            t_qkv,
        )
        self.tail_pfx_o = _fp16_weight(
            sd["tail_corrector.pfx_o.weight"],
        )

        nh_t = cfg.tail_num_heads
        slopes_t = torch.tensor(
            [-0.25 * (2.0 ** (i / max(1, nh_t - 1))) for i in range(nh_t)],
            device=dev,
            dtype=torch.float32,
        )
        self.tail_alibi = (slopes_t.view(nh_t, 1, 1) * dist_q.unsqueeze(0)).contiguous()

        self._clsm_gate_rank = max(
            (
                int(lp["gdn"]["gate_s_down_b"].numel())
                for lp in self.layers_pack
                if lp["gdn"] is not None
            ),
            default=128,
        )
        self._ws = DSpine2GraphWorkspace(
            max_bs=max_bs,
            cfg=cfg,
            device=dev,
            num_sms=self._num_sms,
            local_q_heads=self._local_q_heads,
            local_kv_heads=self._local_kv_heads,
            local_v_heads=self._local_v_heads,
            tp_size=self._tp_size,
            clsm_gate_rank=self._clsm_gate_rank,
        )
        self._raw_state.clear()
        self._packed = True

    def ensure_workspace(self, max_bs: int) -> DSpine2GraphWorkspace:
        if self._ws is None or self._ws.max_bs < max_bs:
            self._ws = DSpine2GraphWorkspace(
                max_bs=max_bs,
                cfg=self.cfg,
                device=self.device,
                num_sms=self._num_sms,
                local_q_heads=self._local_q_heads,
                local_kv_heads=self._local_kv_heads,
                local_v_heads=self._local_v_heads,
                tp_size=self._tp_size,
                clsm_gate_rank=self._clsm_gate_rank,
            )
        return self._ws

    @torch.no_grad()
    def forward_draft_step(
        self,
        *,
        anc_tok: torch.Tensor,  # [c] int64
        anc_pos: torch.Tensor,  # [c] int64 (RoPE base pos `a`)
        valid_prev: torch.Tensor,  # [c] bool
        h_prev: torch.Tensor,  # [c, 2048] fp16
        aux_prev: torch.Tensor,  # [c, 5, 2048] fp16
        qsa_sel_slots: Dict[int, torch.Tensor],  # lid -> [c, k_sel] int32
        qsa_sel_cnts: Dict[int, torch.Tensor],  # lid -> [c] int32
        gdn_ssm_pools: Dict[int, torch.Tensor],  # lid -> [slots, N_HV, 128, 128]
        gdn_mamba_slots: Dict[int, torch.Tensor],  # target state slots per layer
        gdn_bnd_x: Dict[int, torch.Tensor],  # lid -> [c, 3, 2048] fp16
        gdn_bnd_valid: torch.Tensor,  # [c, 3] bool
        qsa_kv_descs: Dict[int, QSAKVPoolDesc],
        gdn_k_last: bool = True,
    ) -> torch.Tensor:
        """Propose seven tokens from the last committed target state."""
        cfg = self.cfg
        c = anc_tok.shape[0]
        B = cfg.num_proposals  # 7
        H = cfg.hidden_size  # 2048
        eps = cfg.rms_norm_eps
        ws = self.ensure_workspace(c)
        N_rows = c * B

        n_qh = self._local_q_heads
        n_kvh = self._local_kv_heads
        g_per_kv = self._g_per_kv
        m_grp = self._m_grp
        m_pad = self._m_pad
        n_hv = self._local_v_heads
        n_hk = self._local_k_heads
        q_cols = n_qh * 512
        kv_cols = n_kvh * 512
        k_dim_gdn = n_hk * 128
        v_dim_gdn = n_hv * 128
        wy_kvzab_cols = k_dim_gdn + 2 * v_dim_gdn + 2 * n_hv

        # --- 1. Fused Entry & Pre-Folded 5-Layer Target Context ---
        raw_e_a = self._tp_all_reduce_inplace(
            self._local_vocab_rows(self.embed_w, anc_tok)
        )
        aux_cat = ws.aux_norm_cat[:c]
        _aux5_rmsnorm_kernel[(c, 5)](
            aux_prev, valid_prev, self.aux_norm_w5, aux_cat, eps, D=H, num_warps=8
        )
        aux_lat = F.silu(
            F.linear(
                aux_cat,
                self.aux_down,
            ).float()
        ).to(torch.float16)
        h_fused = h_prev + F.linear(aux_lat, self.aux_up_w)

        mtp_cat = ws.mtp_cat[:c]
        si_cat = ws.si_cat[:c]
        anc_rms = ws.anc_rms[:c]
        _entry_dual_eh_norm_kernel[(c,)](
            raw_e_a,
            h_fused,
            valid_prev,
            self.mtp_ew,
            self.mtp_hw,
            self.si_ew,
            self.si_hw,
            mtp_cat,
            si_cat,
            anc_rms,
            eps,
            D=H,
            num_warps=8,
        )
        mtp_delta = F.linear(
            mtp_cat,
            self.mtp_eh,
        )
        si_lat_raw = F.linear(
            si_cat,
            self.si_down,
        )
        si_lat = F.silu(si_lat_raw.float()).to(torch.float16)
        tail_delta = (
            torch.bmm(si_lat.view(c, 6, 512).transpose(0, 1), self.si_up)
            .transpose(0, 1)
            .contiguous()
        )

        vp_m = valid_prev.view(c, 1).to(torch.float16)
        taps6 = torch.cat(
            (aux_prev * vp_m.unsqueeze(-1), (h_prev * vp_m).unsqueeze(1)), dim=1
        )
        base_ctx = F.linear(
            taps6.reshape(c, 6 * H),
            self.ctx_proj,
        )
        res_ctx_5 = torch.matmul(taps6.permute(0, 2, 1), self.probs_5x6_t).permute(
            2, 0, 1
        )
        raw_ctx_5 = (base_ctx.unsqueeze(0) + res_ctx_5).contiguous().view(5 * c, H)
        ctx5_n = ws.ctx5_norm[: 5 * c]
        _rmsnorm_kernel[(5 * c,)](
            raw_ctx_5,
            self.ctx_norm_w,
            ctx5_n,
            H,
            eps,
            D=H,
            num_warps=8,
        )
        all_ctx_deltas = torch.bmm(ctx5_n.view(5, c, H), self.w_ctx_inject_5_t)

        h = ws.h_buf[:c]
        hn = ws.hn_buf[:c]
        _slot_init_assemble_with_ctx0_kernel[(c, B)](
            raw_e_a,
            mtp_delta,
            tail_delta,
            self.si_embed,
            anc_rms,
            valid_prev,
            all_ctx_deltas[0],
            self.layers_pack[0]["in_norm_w"],
            h,
            hn,
            eps,
            D=H,
            num_warps=8,
        )

        # --- 2. Five-Layer Backbone (`QSA` + `CLSM GDN` + `DenseSwiGLU` + `QSP-Bridge`) ---
        split_k = choose_qsa_split_k(c, self._num_sms, n_kvh)
        qsa_block_n = 32 if split_k >= 64 else 64
        q_steer: Optional[torch.Tensor] = None
        u_spine: Optional[torch.Tensor] = None
        e_in_last: Optional[torch.Tensor] = None
        hn_conv = ws.hn_conv[:c]

        gdn_bnd_proj_cache: Dict[Tuple[int, str], torch.Tensor] = {}
        for lp in self.layers_pack:
            gd = lp["gdn"]
            if gd is not None:
                key_b = (gd["target_lid"], gd["mode"])
                if key_b not in gdn_bnd_proj_cache:
                    bx = gdn_bnd_x[gd["target_lid"]]
                    w_b = gd["w_q"] if gd["mode"] == "readonly" else gd["w_qkv_bnd"]
                    gdn_bnd_proj_cache[key_b] = F.linear(
                        bx,
                        w_b,
                    ).contiguous()

        for li, lp in enumerate(self.layers_pack):
            res_attn = h
            has_steer = q_steer is not None
            ak = F.linear(hn, lp["attn_conv_proj"])
            _conv2_prepare_kernel[(c, B)](
                hn,
                ak,
                lp["attn_conv_base"],
                hn_conv,
                B=B,
                D=H,
                num_warps=8,
            )

            # 2A. Zero-Copy Split-K Indirect Paged QSA Flash-GQA
            if not has_steer:
                qkv_all = F.linear(
                    hn_conv,
                    lp["qsa_w_qkv"],
                )
                q_src = qkv_all.view(N_rows, q_cols + kv_cols)
                kv_src = q_src
                kv_col_off = q_cols
            else:
                hq_bf = hn_conv + q_steer
                hkv_bf = hn_conv + 0.5 * q_steer
                qg_out = F.linear(
                    hq_bf,
                    lp["qsa_w_q"],
                )
                kv_out = F.linear(
                    hkv_bf,
                    lp["qsa_w_kv"],
                )
                q_src = qg_out.view(N_rows, q_cols)
                kv_src = kv_out.view(N_rows, kv_cols)
                kv_col_off = 0

            q_grp = ws.q_grp[:c]
            k_blk = ws.k_blk[:c]
            v_blk = ws.v_blk[:c]
            _qsa_qkv_exact_prep_kernel[(N_rows, n_qh + n_kvh)](
                q_src,
                kv_src,
                anc_pos,
                self.rope_inv_freq,
                lp["qsa_q_norm_1p"],
                lp["qsa_q_scale_1p"],
                lp["qsa_k_norm_1p"],
                q_grp,
                k_blk,
                v_blk,
                q_src.stride(0),
                kv_src.stride(0),
                kv_col_off,
                eps,
                N_QH=n_qh,
                N_KVH=n_kvh,
                G_PER_KV=g_per_kv,
                M_GRP=m_grp,
                num_warps=4,
            )

            tl_id = lp["qsa_lid"]
            kvd = qsa_kv_descs[tl_id]
            s_slots = qsa_sel_slots[tl_id]
            s_cnts = qsa_sel_cnts[tl_id]

            o_part = ws.o_part.view(-1)
            lse_part = ws.lse_part.view(-1)
            has_kv_gscale = (kvd.k_global_scale != 1.0) or (kvd.v_global_scale != 1.0)
            _qsa_splitk_indirect_flash_kernel[(c * n_kvh, split_k)](
                q_grp,
                kvd.k_buf,
                kvd.v_buf,
                s_slots,
                s_cnts,
                o_part,
                lse_part,
                ws.qsa_dq_lut,
                *kvd.k_buf.stride()[:3],
                *kvd.v_buf.stride()[:3],
                s_slots.stride(0),
                kvd.k_global_scale,
                kvd.v_global_scale,
                K_SEL=s_slots.shape[1],
                SPLIT_K=split_k,
                BLOCK_N=qsa_block_n,
                N_KVH=n_kvh,
                M_GRP=m_grp,
                M_PAD=m_pad,
                PAGE_SIZE=kvd.k_buf.shape[2],
                HAS_KV_GLOBAL_SCALE=has_kv_gscale,
                num_warps=4,
                num_stages=self._qsa_num_stages,
            )

            ao_heads = ws.ao_heads[:c]
            qsa_stats = ws.qsa_stats[:c]
            _qsa_combine_blk7_sink_gate_kernel[(N_rows, n_qh)](
                q_grp,
                k_blk,
                v_blk,
                q_src,
                o_part,
                lse_part,
                lp["qsa_sink"],
                ao_heads,
                qsa_stats,
                q_src.stride(0),
                SPLIT_K=split_k,
                N_QH=n_qh,
                N_KVH=n_kvh,
                G_PER_KV=g_per_kv,
                M_GRP=m_grp,
                num_warps=4,
            )

            ao = F.linear(
                ao_heads,
                lp["qsa_o_proj"],
            )

            # 2B. Register-Resident CLSM GDN Reader (`L2: readonly`, `L3, L4: inblock_wy`)
            gd = lp["gdn"]
            if gd is None:
                if self._tp_size > 1:
                    ao = self._tp_all_reduce_inplace(ao.view(N_rows, H)).view(c, B, H)
                ao = ao + F.linear(
                    F.silu(F.linear(ao, lp["qsa_oadapt_down"])), lp["qsa_oadapt_up"]
                )
            else:
                gl = gd["target_lid"]
                qkv_bnd = gdn_bnd_proj_cache[(gl, gd["mode"])]
                ssm_pool = gdn_ssm_pools[gl]
                direct_st = False
                mslots = gdn_mamba_slots[gl]

                if gd["mode"] == "readonly":
                    if not has_steer:
                        qz = F.linear(
                            hn_conv,
                            gd["w_qz"],
                        ).view(c, B, k_dim_gdn + v_dim_gdn)
                        q_d = qz
                        z_src = qz.view(N_rows, k_dim_gdn + v_dim_gdn)
                        z_off = k_dim_gdn
                    else:
                        q_d = F.linear(
                            (hn_conv + q_steer),
                            gd["w_q"],
                        ).view(c, B, k_dim_gdn)
                        z_only = F.linear(
                            hn_conv,
                            gd["w_z"],
                        )
                        z_src = z_only.view(N_rows, v_dim_gdn)
                        z_off = 0

                    _gdn_conv4_silu_l2norm_prep_kernel[(c, n_hv)](
                        q_d,
                        q_d,
                        qkv_bnd,
                        gdn_bnd_valid,
                        gd["conv_w"],
                        gd["dummy_f32"],
                        gd["dummy_f32"],
                        ws.gdn_q[:c],
                        ws.gdn_k[:c],
                        ws.gdn_v[:c],
                        ws.gdn_g[:c],
                        ws.gdn_beta[:c],
                        q_d.stride(1),
                        q_d.stride(1),
                        qkv_bnd.stride(1),
                        0,
                        IS_WY=False,
                        N_HV=n_hv,
                        N_HK=n_hk,
                        num_warps=4,
                    )
                    _gdn_state_wy7_gated_norm_kernel[(c, n_hv)](
                        ws.gdn_q[:c],
                        ws.gdn_k[:c],
                        ws.gdn_v[:c],
                        ws.gdn_g[:c],
                        ws.gdn_beta[:c],
                        z_src,
                        ssm_pool,
                        mslots,
                        valid_prev,
                        gd["norm_w"],
                        ws.gdn_ogated[:N_rows],
                        ssm_pool.stride(0),
                        ssm_pool.stride(1),
                        z_src.stride(0),
                        z_off,
                        eps,
                        IS_WY=False,
                        K_LAST=gdn_k_last,
                        DIRECT_BATCH_STATE=direct_st,
                        N_HV=n_hv,
                        num_warps=4,
                    )
                else:
                    q_in_bf = (hn_conv + q_steer) if has_steer else hn_conv
                    q_d = F.linear(
                        q_in_bf,
                        gd["w_q"],
                    ).view(c, B, k_dim_gdn)
                    kvzab = F.linear(
                        hn_conv,
                        gd["w_kvzab"],
                    ).view(c, B, wy_kvzab_cols)
                    _gdn_conv4_silu_l2norm_prep_kernel[(c, n_hv)](
                        q_d,
                        kvzab,
                        qkv_bnd,
                        gdn_bnd_valid,
                        gd["conv_w"],
                        gd["dt_bias"],
                        gd["A_log"],
                        ws.gdn_q[:c],
                        ws.gdn_k[:c],
                        ws.gdn_v[:c],
                        ws.gdn_g[:c],
                        ws.gdn_beta[:c],
                        q_d.stride(1),
                        kvzab.stride(1),
                        qkv_bnd.stride(1),
                        0,
                        IS_WY=True,
                        N_HV=n_hv,
                        N_HK=n_hk,
                        num_warps=4,
                    )
                    kvzab_2d = kvzab.view(N_rows, wy_kvzab_cols)
                    _gdn_state_wy7_gated_norm_kernel[(c, n_hv)](
                        ws.gdn_q[:c],
                        ws.gdn_k[:c],
                        ws.gdn_v[:c],
                        ws.gdn_g[:c],
                        ws.gdn_beta[:c],
                        kvzab_2d,
                        ssm_pool,
                        mslots,
                        valid_prev,
                        gd["norm_w"],
                        ws.gdn_ogated[:N_rows],
                        ssm_pool.stride(0),
                        ssm_pool.stride(1),
                        kvzab_2d.stride(0),
                        k_dim_gdn + v_dim_gdn,
                        eps,
                        IS_WY=True,
                        K_LAST=gdn_k_last,
                        DIRECT_BATCH_STATE=direct_st,
                        N_HV=n_hv,
                        num_warps=4,
                    )

                go = F.linear(
                    ws.gdn_ogated[:N_rows],
                    gd["out_proj"],
                )
                s_lat_part = F.linear(
                    qsa_stats.view(N_rows, 2 * n_qh), gd["gate_s_down_w"]
                )
                if self._tp_size > 1:
                    s_dim = s_lat_part.shape[1]
                    comm_cols = 2 * H + s_dim
                    comm = ws.tp_comm_f32.view(-1)[: N_rows * comm_cols].view(
                        N_rows, comm_cols
                    )
                    comm[:, :H].copy_(ao.view(N_rows, H))
                    comm[:, H : 2 * H].copy_(go)
                    comm[:, 2 * H : comm_cols].copy_(s_lat_part)
                    comm = self._tp_all_reduce_inplace(comm)
                    ao = comm[:, :H].to(torch.float16).view(c, B, H)
                    go = comm[:, H : 2 * H].to(torch.float16)
                    s_lat_full = comm[:, 2 * H : comm_cols] + gd["gate_s_down_b"]
                else:
                    s_lat_full = s_lat_part + gd["gate_s_down_b"]

                ao = ao + F.linear(
                    F.silu(F.linear(ao, lp["qsa_oadapt_down"])), lp["qsa_oadapt_up"]
                )
                lat_g = F.silu(
                    F.linear(hn_conv.view(N_rows, H), gd["gate_h_down_w"]).float()
                    + s_lat_full
                ).to(torch.float16)
                dyn_g = F.linear(lat_g, gd["gate_up_w"])
                _clsm_gate_apply_add_kernel[(N_rows,)](
                    ao.view(N_rows, H),
                    go,
                    dyn_g,
                    gd["gate_base_scale"],
                    D=H,
                    num_warps=8,
                )

            # 2C. Fused Attn-Conv Finish + Residual + Post-Attn RMSNorm -> MLP Conv + DenseSwiGLU
            _conv2_residual_norm_kernel[(c, B)](
                ao,
                ak,
                lp["attn_conv_base"],
                res_attn,
                res_attn,
                lp["post_norm_w"],
                h,
                hn,
                eps,
                B=B,
                HAS_EXTRA=False,
                DO_NORM=True,
                D=H,
                num_warps=8,
            )
            res_mlp = h
            mk = F.linear(hn, lp["mlp_conv_proj"])
            _conv2_prepare_kernel[(c, B)](
                hn,
                mk,
                lp["mlp_conv_base"],
                hn_conv,
                B=B,
                D=H,
                num_warps=8,
            )
            gu_mlp = F.linear(
                hn_conv,
                lp["mlp_w_gu"],
            )
            D_FF = cfg.dense_intermediate_size // self._tp_size
            mlp_act_bf = ws.mlp_act_bf[:N_rows]
            _swiglu_kernel[(N_rows,)](
                gu_mlp,
                mlp_act_bf,
                D_FF=D_FF,
                BLOCK_FF=2048,
                num_warps=8,
            )
            mo = self._tp_all_reduce_inplace(F.linear(mlp_act_bf, lp["mlp_down"])).view(
                c, B, H
            )

            is_last_layer = li == (cfg.num_hidden_layers - 1)
            has_bridge_hop = cfg.enable_qsp_bridge and (not is_last_layer)
            if has_bridge_hop:
                _conv2_residual_norm_kernel[(c, B)](
                    mo,
                    mk,
                    lp["mlp_conv_base"],
                    res_mlp,
                    res_mlp,
                    self.final_norm_w,
                    h,
                    hn,
                    eps,
                    B=B,
                    HAS_EXTRA=False,
                    DO_NORM=False,
                    D=H,
                    num_warps=8,
                )
            elif not is_last_layer:
                _conv2_residual_norm_kernel[(c, B)](
                    mo,
                    mk,
                    lp["mlp_conv_base"],
                    res_mlp,
                    all_ctx_deltas[li + 1],
                    self.layers_pack[li + 1]["in_norm_w"],
                    h,
                    hn,
                    eps,
                    B=B,
                    HAS_EXTRA=True,
                    DO_NORM=True,
                    D=H,
                    num_warps=8,
                )
            else:
                _conv2_residual_norm_kernel[(c, B)](
                    mo,
                    mk,
                    lp["mlp_conv_base"],
                    res_mlp,
                    res_mlp,
                    self.final_norm_w,
                    h,
                    hn,
                    eps,
                    B=B,
                    HAS_EXTRA=False,
                    DO_NORM=True,
                    D=H,
                    num_warps=8,
                )

            # 2D. Inter-Layer QSP-Bridge Hop (`L0->L1 .. L3->L4`)
            if has_bridge_hop:
                hv = self.qsp_hops[li]
                S_snd = B - 1
                N_snd = c * S_snd
                hq_n = ws.qsp_hq_n[:N_snd]
                _rmsnorm_kernel[(N_snd,)](
                    h,
                    hv["read_norm_w"],
                    hq_n,
                    H,
                    eps,
                    D=H,
                    B_SRC=B,
                    B_DST=S_snd,
                    num_warps=8,
                )
                gd_qsp = F.linear(
                    hq_n,
                    hv["w_read_gd"],
                )
                v_act = ws.qsp_vact[:N_snd]
                _swiglu_kernel[(N_snd,)](
                    gd_qsp,
                    v_act,
                    D_FF=cfg.qsp_translator_rank,
                    BLOCK_FF=512,
                    num_warps=4,
                )
                h_q = hq_n + F.linear(v_act, hv["read_up_w"])

                logits_core = ws.qsp_logits_core_local[:N_snd]
                torch.mm(h_q, self.lm_core_t, out=logits_core)
                K_dyn = cfg.qsp_top_clusters * cfg.qsp_cluster_cap
                c_logits = F.linear(
                    h_q,
                    hv["router_w"],
                )
                top_c = c_logits.topk(cfg.qsp_top_clusters, dim=-1).indices
                dyn_ids = self.cluster_token_ids[top_c].contiguous().view(N_snd, K_dyn)
                dyn_nov = self.cluster_is_novel[top_c].contiguous().view(N_snd, K_dyn)

                logits_dyn = ws.qsp_logits_dyn[:N_snd, :K_dyn]
                _score_sharded_candidates_kernel[(N_snd, triton.cdiv(K_dyn, 4))](
                    h_q,
                    self.head_w,
                    dyn_ids,
                    logits_dyn,
                    K_dyn,
                    self.vocab_start,
                    self.vocab_shard_size,
                    D=H,
                    BLOCK_K=4,
                    OUT_STRIDE=K_dyn,
                    num_warps=4,
                )
                logits_dyn = self._tp_all_reduce_inplace(logits_dyn)
                logits_dyn.masked_fill_(~dyn_nov, -1.0e9)

                p_core = ws.qsp_p_core[:N_snd]
                p_dyn = ws.qsp_p_dyn[:N_snd, :K_dyn]
                _qsp_core_dyn_softmax_kernel[(N_snd,)](
                    logits_core,
                    logits_dyn,
                    p_core,
                    p_dyn,
                    hv["beta"],
                    K_dyn,
                    K_CORE=cfg.qsp_core_k,
                    K_DYN=K_dyn,
                    HAS_DYN=True,
                    BLOCK=1024,
                    num_warps=8,
                )
                torch.mm(
                    p_core[:, self._core_k_start : self._core_k_end],
                    self.emb_core_bf,
                    out=ws.qsp_core_emb[:N_snd],
                )
                _weighted_gather_acc_2d_kernel[(N_snd, H // 256)](
                    ws.qsp_core_emb[:N_snd],
                    p_dyn,
                    self.embed_w,
                    dyn_ids,
                    ws.qsp_e_partial[:N_snd],
                    K_dyn,
                    self.vocab_start,
                    self.vocab_shard_size,
                    D=H,
                    BLOCK_K=64,
                    BLOCK_D=256,
                    num_warps=8,
                )
                e_pred = self._tp_all_reduce_inplace(ws.qsp_e_partial[:N_snd]).to(
                    torch.float16
                )

                e_in_7 = torch.cat(
                    (raw_e_a.unsqueeze(1), e_pred.view(c, S_snd, H)), dim=1
                )
                e_in_last = e_in_7

                en_7 = ws.qsp_en7[:c]
                hn_7 = ws.qsp_hn7[:c]
                _rmsnorm_kernel[(N_rows,)](
                    e_in_7,
                    hv["emb_norm_w"],
                    en_7,
                    H,
                    eps,
                    D=H,
                    num_warps=8,
                )
                en_all = F.linear(
                    en_7,
                    hv["w_en_all"],
                ).view(c, B, -1)

                _rmsnorm_kernel[(N_rows,)](
                    h,
                    hv["state_norm_w"],
                    hn_7,
                    H,
                    eps,
                    D=H,
                    num_warps=8,
                )
                hn_all = F.linear(
                    hn_7,
                    hv["w_hn_all"],
                ).view(c, B, 1536)

                u_buf = ws.qsp_u[:c]
                u_mod = ws.qsp_umod[:c]
                steer_in = ws.qsp_steer_in[:c]
                _qsp_spine7_fused_kernel[(c,)](
                    hn_all,
                    en_all,
                    u_buf,
                    u_buf,
                    self.qsp_alibi,
                    hv["gate_bias"],
                    hv["rec_bias"],
                    u_mod,
                    steer_in,
                    en_all.stride(1),
                    HAS_UPREV=(li > 0),
                    HAS_STEER=True,
                    num_warps=4,
                )
                u_spine = u_buf

                wproj_out = F.linear(
                    u_mod,
                    hv["write_proj"],
                )
                _qsp_rms_writeback_ctx_rmsnorm_kernel[(c, B)](
                    h,
                    wproj_out,
                    all_ctx_deltas[li + 1],
                    valid_prev,
                    self.layers_pack[li + 1]["in_norm_w"],
                    h,
                    hn,
                    hv["write_scale"],
                    eps,
                    B=B,
                    HAS_CTX_NEXT=True,
                    DO_NORM=True,
                    D=H,
                    num_warps=8,
                )

                q_steer = F.linear(
                    steer_in,
                    hv["steer_out"],
                ).view(c, B, H)

        h_raw = hn

        # --- 3. Pass-1 Fast LM-Head + 2-Stage Triton Top-K Candidate Shortlist ---
        K_cand = ws.k_cand
        local_logits = F.linear(h_raw.view(N_rows, H), self.head_w)
        scores, indices = local_logits.topk(K_cand, dim=-1)
        scores = tensor_model_parallel_all_gather(scores, dim=-1)
        indices = tensor_model_parallel_all_gather(
            indices.to(torch.int32) + self.vocab_start, dim=-1
        )
        selected = indices.gather(1, scores.topk(K_cand, dim=-1).indices)
        p1_cand_ids = selected.view(c, B, K_cand).transpose(0, 1).contiguous()

        # --- 4. L2-Resident `CausalTailCorrector` 7-Step Walk ---
        cur_tok = ws.cur_tok[:c]
        cur_tok.copy_(anc_tok)
        out_toks = ws.out_toks[:c]
        cat_bf = ws.tail_cat_fp16[:c]
        innov_b = ws.tail_innov[:c]
        sw_bf = ws.tail_swiglu_fp16[:c]
        m_buf = ws.tail_m[:c]
        mn_bf = ws.tail_mn_fp16[:c]
        ao_t = ws.tail_ao[:c]
        k_t = ws.tail_k[:c]
        v_t = ws.tail_v[:c]
        n_tiles = triton.cdiv(K_cand, 4)
        cand_sc = ws.cand_scores.view(-1)[: c * K_cand].view(c, K_cand)

        for s in range(B):
            _anchor_rows_local_kernel[(c,)](
                self.embed_w,
                self.head_w,
                cur_tok,
                ws.tail_anchor[:c],
                self.vocab_start,
                self.vocab_shard_size,
                D=H,
            )
            anchor_rows = self._tp_all_reduce_inplace(
                ws.tail_anchor[:c].view(2 * c, H)
            ).view(c, 2, H)
            hs_slice = h_raw[:, s, :]
            eh_slice = e_in_last[:, s, :]
            u_slice = u_spine[:, s, :]
            _tail_innov_prep_kernel[(c,)](
                eh_slice,
                u_slice,
                anchor_rows,
                self.tail_en_w,
                self.tail_ln_w,
                self.innov_norm_w,
                self.spine_norm_w,
                cat_bf,
                innov_b,
                eh_slice.stride(0),
                u_slice.stride(0),
                eps,
                D=H,
                DS=cfg.qsp_spine_dim,
                num_warps=8,
            )
            in_lat = F.silu(
                F.linear(
                    innov_b,
                    self.innov_down,
                ).float()
            ).to(torch.float16)
            in_delta = F.linear(
                in_lat,
                self.innov_up,
            )
            _tail_innov_finish_kernel[(c,)](
                hs_slice,
                in_delta,
                self.tail_hn_w,
                cat_bf,
                m_buf,
                hs_slice.stride(0),
                eps,
                D=H,
                num_warps=8,
            )
            h_base_s = m_buf

            gu_t = F.linear(
                cat_bf,
                self.tail_w_gu,
            )
            _swiglu_kernel[(c,)](
                gu_t,
                sw_bf,
                D_FF=cfg.tail_intermediate_size,
                BLOCK_FF=2048,
                num_warps=8,
            )
            sw_delta = F.linear(
                sw_bf,
                self.tail_down,
            )

            _add_and_rmsnorm_kernel[(c,)](
                h_base_s,
                sw_delta,
                self.tail_pfx_norm_w,
                m_buf,
                mn_bf,
                h_base_s.stride(0),
                sw_delta.stride(0),
                eps,
                D=H,
                num_warps=8,
            )
            qkv_t = F.linear(
                mn_bf,
                self.tail_w_qkv,
            )
            _pfx7_kv_store_and_attn_kernel[(c, cfg.tail_num_heads)](
                qkv_t,
                k_t,
                v_t,
                self.tail_alibi,
                ao_t,
                STEP_S=s,
                NH=cfg.tail_num_heads,
                B_MAX=B,
                HD=H // cfg.tail_num_heads,
                num_warps=4,
            )
            pfx_delta = F.linear(
                ao_t,
                self.tail_pfx_o,
            )

            c_ids_s = p1_cand_ids[s]
            _score_sharded_candidates_kernel[(c, n_tiles)](
                m_buf + pfx_delta,
                self.head_w,
                c_ids_s,
                cand_sc,
                K_cand,
                self.vocab_start,
                self.vocab_shard_size,
                D=H,
                BLOCK_K=4,
                OUT_STRIDE=K_cand,
                num_warps=4,
            )
            cand_sc = self._tp_all_reduce_inplace(cand_sc)
            _tail_select_argmax_kernel[(c,)](
                cand_sc,
                c_ids_s,
                cur_tok,
                ws.out_toks,
                s,
                K_cand,
                B=B,
                K_CAND=K_cand,
                TILE=triton.next_power_of_2(K_cand),
            )
        return out_toks
