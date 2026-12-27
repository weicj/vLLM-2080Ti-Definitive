# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native vLLM DeepSeek V4.1 attention for FP16 activations on Turing."""

from typing import ClassVar

import torch

from vllm.forward_context import get_forward_context
from vllm.models.deepseek_v41.attention import DeepseekV4Attention, DeepseekV4Indexer
from vllm.models.deepseek_v41.nvidia.flashinfer_sparse import (
    DeepseekSparseSWAFlashInferBackend,
    DeepseekV4FlashInferMLAAttention,
)
from vllm.models.deepseek_v41.sparse_mla import DeepseekV4SparseMLABackend
from vllm.platforms.interface import DeviceCapability

from .sm75_rope import apply_position_rope, apply_rope
from .sparse_mla_sm75 import (
    rotate_and_store_packed_kv,
    round_mxfp8_rows,
    sparse_mla,
    store_index_k,
    store_packed_kv,
)


class DeepseekV41SM75Backend(DeepseekV4SparseMLABackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16]
    supported_kv_cache_dtypes = [
        *DeepseekV4SparseMLABackend.supported_kv_cache_dtypes, "nvfp4_ds_mla",
    ]

    @staticmethod
    def get_name() -> str:
        return "SM75_SPARSE_MLA_DSV41"

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return (capability.major, capability.minor) == (7, 5)


class DeepseekV41SM75Indexer(DeepseekV4Indexer):
    def forward(self, *args, **kwargs):
        if not isinstance(get_forward_context().attn_metadata, dict):
            return None, None, None
        return super().forward(*args, **kwargs)

    def _produce_k(self, latent, positions, rotary_emb):
        if latent is None:
            return
        metadata = get_forward_context().attn_metadata[self.k_cache.prefix]
        keys, _ = self.wk(latent.to(self.wk.weight.dtype))
        keys = self.k_norm(keys)
        slots = metadata.slot_mapping.masked_fill(
            (positions[:metadata.slot_mapping.numel()] + 1) % self.compress_ratio != 0,
            -1,
        )
        positions = positions // self.compress_ratio * self.compress_ratio
        cos, sin = rotary_emb.cos_sin_cache[positions].float().chunk(2, dim=-1)
        keys = _rope(keys, cos, sin)
        cache = self.k_cache.kv_cache
        assert cache.dtype == torch.uint8 and cache.shape[-1] == 132
        if slots.numel():
            store_index_k[(slots.numel(),)](
                keys, slots, cache, keys.stride(0), cache.stride(0), cache.shape[1],
                num_warps=1,
            )

    def forward_q(self, qr, qr_scale, indexer_weights, positions, rotary_emb):
        q = self._wq_b_proj(qr, qr_scale).view(-1, self.n_head, self.head_dim)
        cos, sin = rotary_emb.cos_sin_cache[positions].float().chunk(2, dim=-1)
        q = _rope(q, cos[:, None], sin[:, None]).float()
        scale = torch.exp2(torch.ceil(torch.log2(
            (q.abs().amax(dim=-1) / 448.0).clamp_min(1e-30)
        )))
        q = (q / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
        weights = indexer_weights.float() * scale * self.softmax_scale * self.n_head**-0.5
        return q, None, weights


def _rope(
    values: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    if 0 < values.shape[0] <= 2 and values.stride(-1) == 1:
        return apply_rope(values, cos, sin)
    rope_dim = cos.shape[-1] * 2
    even = values[..., -rope_dim::2].float()
    odd = values[..., -rope_dim + 1::2].float()
    rotated = torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1)
    return torch.cat((values[..., :-rope_dim], rotated.flatten(-2).to(values.dtype)), dim=-1)


def store_compressed_kv(latent, positions, rotary_emb, cache, slots, compress_ratio):
    if 0 < slots.numel() <= 2 and latent.stride(-1) == 1:
        rotate_and_store_packed_kv(latent, positions, rotary_emb.cos_sin_cache,
                                   cache, slots, cache.shape[1],
                                   compress_ratio=compress_ratio)
        return
    slots = slots.masked_fill((positions[:slots.numel()] + 1) % compress_ratio != 0, -1)
    positions = positions // compress_ratio * compress_ratio
    cos, sin = rotary_emb.cos_sin_cache[positions].float().chunk(2, dim=-1)
    values = _rope(latent.float(), cos, sin)
    store_packed_kv(values, cache, slots, cache.shape[1], nvfp4=cache.shape[-1] == 288)


class DeepseekV41SM75Attention(DeepseekV4FlashInferMLAAttention):
    # Share mixed-batch index construction with FlashInfer. Slot IDs are
    # logical page offsets for this kernel, which reads the byte stride itself.
    backend_cls = DeepseekV41SM75Backend
    swa_backend_cls = DeepseekSparseSWAFlashInferBackend
    use_fp8_ds_mla_layout: ClassVar[bool] = True
    sparse_indices_use_packed_block_span = False
    uses_sm75_kv_records = True

    @property
    def packed_kv_cache_dtype(self):
        return "nvfp4_ds_mla"

    def __init__(self, *args, **kwargs) -> None:
        DeepseekV4Attention.__init__(self, *args, **kwargs)

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        return num_heads

    def _indexer_cls(self, k_cache):
        return DeepseekV41SM75Indexer

    def _store_swa_kv(self, kv, positions, slots, block_size):
        cos, sin = self.rotary_emb.cos_sin_cache[positions].float().chunk(2, dim=-1)
        kv = _rope(kv.float(), cos, sin)
        store_packed_kv(kv, self.swa_cache_layer.kv_cache, slots, block_size)
        return cos, sin

    def _fused_qnorm_rope_kv_insert(self, q, kv, positions, attn_metadata):
        if not isinstance(attn_metadata, dict):
            return q
        metadata = attn_metadata[self.swa_cache_layer.prefix]
        if (0 < q.shape[0] <= 2 and q.stride(-1) == kv.stride(-1) == 1
                and metadata.slot_mapping.numel() == q.shape[0]):
            factors = self.rotary_emb.cos_sin_cache
            rotate_and_store_packed_kv(kv, positions, factors, self.swa_cache_layer.kv_cache,
                                       metadata.slot_mapping, metadata.block_size)
            return apply_position_rope(q, positions, factors)
        cos, sin = self._store_swa_kv(kv, positions, metadata.slot_mapping, metadata.block_size)
        return _rope(q, cos[:, None], sin[:, None])

    def _o_proj(self, attn_out, positions):
        factors = self.rotary_emb.cos_sin_cache
        if 0 < attn_out.shape[0] <= 2 and attn_out.stride(-1) == 1:
            values = apply_position_rope(attn_out, positions, factors, inverse=True)
        else:
            cos, sin = factors[positions].float().chunk(2, dim=-1)
            values = _rope(attn_out, cos[:, None], -sin[:, None])
        groups = values.reshape(values.size(0), self.n_local_groups, -1)
        weight = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
        # The reference rounds the inverse-rotated activations to MXFP8
        # before wo_a. Retain that rounding with the SM75 FP16 grouped GEMM.
        groups = round_mxfp8_rows(groups.contiguous())
        projected = torch.bmm(groups.transpose(0, 1), weight.transpose(1, 2))
        return self._wo_b_proj(projected.transpose(0, 1).reshape(values.size(0), -1))

    def _sparse_indexer_and_attn(
        self, hidden_states, index_q, index_q_scale, index_weights, q, kv, positions, out
    ):
        forward_context = get_forward_context()
        descriptor = forward_context.batch_descriptor
        if descriptor is not None and descriptor.uniform and self.indexer is None:
            metadata = forward_context.attn_metadata[self.swa_cache_layer.prefix]
            assert metadata.num_prefill_tokens == 0
            assert metadata.num_decode_tokens == q.shape[0]
            self.forward_mqa(q, kv, positions, out)
            return
        return super()._sparse_indexer_and_attn(
            hidden_states, index_q, index_q_scale, index_weights, q, kv, positions, out
        )

    def _forward(
        self, q, kv_cache, swa_k_cache, swa_metadata, attn_metadata, swa_only, output
    ):
        tokens = swa_metadata.num_decode_tokens + swa_metadata.num_prefill_tokens
        if tokens == 0:
            output.zero_()
            return
        compressed, _, indices, lengths = self._build_sparse_index_metadata(
            kv_cache, swa_k_cache, swa_metadata, attn_metadata, swa_only
        )
        compressed_block_size = (
            swa_metadata.block_size if swa_only
            else attn_metadata.block_size // self.compress_ratio
        )
        sparse_mla(
            q[:tokens], swa_k_cache, compressed, indices, lengths, self.attn_sink,
            output[:tokens],
            swa_width=swa_metadata.decode_swa_width,
            swa_block_size=swa_metadata.block_size,
            compressed_block_size=compressed_block_size,
            scale=self.scale,
        )
        output[tokens:].zero_()
