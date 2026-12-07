# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dual-anchor Qwen4 D-MTP draft model for text evaluation."""

import torch
from torch import nn

from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3DecoderLayer
from vllm.model_executor.models.qwen3_dflash2 import (
    DFlash2Qwen3ForCausalLM,
    DFlash2Qwen3Model,
    DFlashGroupedConv,
)
from vllm.model_executor.models.utils import WeightsMapper
from vllm.models.qwen4_exp.nvidia.hyperconnection import (
    GatedResidual,
    HyperConnectionConfig,
)
from vllm.v1.worker.gpu.spec_decode.qwen4_dmtp import Qwen4DMTPConfig


def hc_config(config, dtype):
    draft = config.dflash_config
    return HyperConnectionConfig(
        hc_count=draft["hc_count"],
        hidden_size=config.hidden_size,
        params_dtype=dtype,
        hc_lowrank=draft["hc_lowrank"],
        rms_norm_eps=config.rms_norm_eps,
        hc_per_branch_norm=draft["hc_per_branch_norm"],
    )


class Qwen4DMTPDecoderLayer(DFlashQwen3DecoderLayer):
    use_sm75_transport = False

    def __init__(self, vllm_config, *, config, prefix, **kwargs):
        super().__init__(vllm_config, config=config, prefix=prefix, **kwargs)
        del self.input_layernorm, self.post_attention_layernorm
        draft = config.dflash_config
        dtype = vllm_config.model_config.dtype
        hc = hc_config(config, dtype)
        self.attn_hc = GatedResidual(hc, prefix=f"{prefix}.attn_hc")
        self.mlp_hc = GatedResidual(hc, prefix=f"{prefix}.mlp_hc")
        conv_args = dict(
            hidden_size=config.hidden_size,
            taps=draft["conv_kernel_size"],
            group_size=draft["conv_group_size"],
            block_size=draft["block_size"],
            params_dtype=dtype,
        )
        self.attention_conv = DFlashGroupedConv(**conv_args, prefix=f"{prefix}.attention_conv")
        self.mlp_conv = DFlashGroupedConv(**conv_args, prefix=f"{prefix}.mlp_conv")
        attention = self.self_attn
        attention.q_norm = GemmaRMSNorm(attention.head_dim, eps=config.rms_norm_eps)
        attention.k_norm = GemmaRMSNorm(attention.head_dim, eps=config.rms_norm_eps)
        attention.output_gate_proj = ColumnParallelLinear(
            config.hidden_size, attention.total_num_heads * attention.head_dim,
            bias=False, prefix=f"{prefix}.self_attn.output_gate_proj",
        )
        self.clip_mlp_output = draft["clip_mlp_output"]

    def forward(self, positions, hidden_states):
        hidden_states, mixed, inject = self.attn_hc.mix(hidden_states)
        mixed, kernel = self.attention_conv.prepare(mixed)
        attention = self.self_attn
        qkv, _ = attention.qkv_proj(mixed)
        q, k, v = qkv.split([attention.q_size, attention.kv_size, attention.kv_size], dim=-1)
        q = attention.q_norm(q.unflatten(-1, (-1, attention.head_dim))).flatten(-2)
        k = attention.k_norm(k.unflatten(-1, (-1, attention.head_dim))).flatten(-2)
        q, k = attention.rotary_emb(positions, q.contiguous(), k.contiguous())
        output = attention.attn(q, k, v)
        gate, _ = attention.output_gate_proj(mixed)
        output, _ = attention.o_proj(output * gate.sigmoid())
        output = self.attention_conv.finish(output, kernel)
        hidden_states = self.attn_hc.combine(hidden_states, output, inject)
        hidden_states, mixed, inject = self.mlp_hc.mix(hidden_states)
        mixed, kernel = self.mlp_conv.prepare(mixed)
        output = self.mlp_conv.finish(self.mlp(mixed), kernel)
        return self.mlp_hc.combine(
            hidden_states, output.clamp(-self.clip_mlp_output, self.clip_mlp_output), inject
        )


class Qwen4DMTPModel(DFlash2Qwen3Model):
    decoder_layer_cls = Qwen4DMTPDecoderLayer
    hf_to_vllm_mapper = DFlash2Qwen3Model.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_stacked={
            ".attn_hc.input_mix_weight_down.": (".attn_hc.input_mix_weight_down_block_inject.", 0),
            ".attn_hc.block_inject_weight.": (".attn_hc.input_mix_weight_down_block_inject.", 1),
            ".mlp_hc.input_mix_weight_down.": (".mlp_hc.input_mix_weight_down_block_inject.", 0),
            ".mlp_hc.block_inject_weight.": (".mlp_hc.input_mix_weight_down_block_inject.", 1),
        }
    )

    def __init__(self, *, vllm_config, **kwargs):
        # Initialize the common DFlash2 FC, embeddings and selector. This draft
        # uses HC mixing in place of the dense draft's final residual norm.
        super().__init__(vllm_config=vllm_config, **kwargs)
        del self.norm
        config = self.config
        draft = config.dflash_config
        dtype = vllm_config.model_config.dtype
        self.hc_count = draft["hc_count"]
        self.hc_mixer = GatedResidual(hc_config(config, dtype), use_combine=False)
        self.hidden_norm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        rank = draft["mtp_t1_residual_rank"]
        conditioner = self.mtp_prefix_conditioner = nn.Module()
        conditioner.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps, dtype=dtype)
        conditioner.down_proj = nn.Linear(config.hidden_size, rank, bias=False, dtype=dtype)
        conditioner.proj = nn.Linear(rank, config.hidden_size, bias=False, dtype=dtype)

    def forward(self, input_ids, positions, input_embeds=None):
        hidden = input_embeds.repeat(1, self.hc_count)
        for layer in self.layers:
            hidden = layer(positions, hidden)
        return self.hc_mixer.mix(hidden)[1]

    def _normalize_context_states(self, context_states):
        return self.hidden_norm(context_states)

    def _normalize_context_k(self, all_k):
        return torch.stack([
            layer.self_attn.k_norm(key)
            for layer, key in zip(self.layers, all_k)
        ])

    def initialize_sm75_transport(self):
        pass


class Qwen4DMTPDraftModel(DFlash2Qwen3ForCausalLM):
    speculator_config_class = Qwen4DMTPConfig
    model_cls = Qwen4DMTPModel

    def embed_dmtp_inputs(self, input_ids, mtp_hidden):
        embeds = self.model.embed_input_ids(input_ids).view(-1, 8, self.config.hidden_size)
        adapter = self.model.mtp_prefix_conditioner
        embeds[:, 1].add_(adapter.proj(adapter.down_proj(adapter.norm(mtp_hidden))))
        return embeds.flatten(0, 1)
