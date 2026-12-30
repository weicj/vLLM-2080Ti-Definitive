# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVIDIA QSA owner with Triton kernels."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from typing import ClassVar, cast

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.utils.torch_compat import has_usable_symm_mem
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import (
    VllmConfig,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
)
from vllm.config.cache import CacheDType
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention.attention import (
    set_default_quant_scales,
)
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import MRotaryEmbedding, get_rope
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
from vllm.model_executor.models.qwen3_vl import mrope_positions_factor
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import (
    kv_cache_dtype_str_to_dtype,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImplBase,
    AttentionType,
    MultipleOf,
)
from vllm.v1.attention.ops.dcp import (
    CPTritonContext,
    cp_lse_ag_out_rs,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheSpec,
    get_kv_quant_mode,
)

from ..common.qsa import Qwen4ExpQSAMetadata, Qwen4ExpQSAMetadataBuilder
from ..common.qsa_indexer import QSAIndexerMetadata, qsa_kv_cache_dtype
from . import model
from .ops.qsa_indexer import _TOPK_WORKSPACE_BYTES
from .qsa_indexer import QSAIndexer


logger = init_logger(__name__)


class Qwen4ExpQSAQKVIndexerLinear(MergedColumnParallelLinear):
    """Pack sharded Q/gate, K, V and replicated indexer Q/K in one GEMM."""

    def __init__(
        self,
        qkv_proj: QKVParallelLinear,
        index_size: int,
        quant_config: QuantizationConfig | None,
    ) -> None:
        self.num_kv_head_replicas = qkv_proj.num_kv_head_replicas
        super().__init__(
            input_size=qkv_proj.input_size,
            output_sizes=[*qkv_proj.output_sizes, index_size * qkv_proj.tp_size],
            bias=False,
            params_dtype=qkv_proj.params_dtype,
            quant_config=quant_config,
            prefix=qkv_proj.prefix,
        )

    def _load_shard(
        self,
        loader: Callable[..., None],
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int | tuple[int, ...] | None,
    ) -> None:
        tp_rank = self.tp_rank
        param_tp_rank = getattr(param, "tp_rank", None)
        if loaded_shard_id == 3:
            shard_rank = 0
        elif loaded_shard_id in (1, 2):
            shard_rank = tp_rank // self.num_kv_head_replicas
        else:
            shard_rank = tp_rank
        self.tp_rank = shard_rank
        if param_tp_rank is not None:
            param.tp_rank = shard_rank
        try:
            loader(param, loaded_weight, loaded_shard_id)
        finally:
            self.tp_rank = tp_rank
            if param_tp_rank is not None:
                param.tp_rank = param_tp_rank

    def weight_loader(self, param, loaded_weight, loaded_shard_id=None) -> None:
        self._load_shard(super().weight_loader, param, loaded_weight, loaded_shard_id)

    def weight_loader_v2(self, param, loaded_weight, loaded_shard_id=None) -> None:
        self._load_shard(
            super().weight_loader_v2, param, loaded_weight, loaded_shard_id
        )

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        def remap_shards():
            for name, weight in weights:
                shard_id = getattr(weight, "shard_id", None)
                if isinstance(shard_id, str):
                    weight = weight.detach()
                    weight.shard_id = {"q": 0, "k": 1, "v": 2}[shard_id]
                yield name, weight

        return super().load_weights(remap_shards())


class Qwen4ExpQSABackend(AttentionBackend):
    """FullAttentionSpec backend used by the merged QSA owner."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]
    # fp8/fp8_e4m3: e4m3 bytes in a uint8 cache, written by reshape_and_cache
    # with the layer's per-tensor scales and dequantized on load inside the QSA
    # Triton kernel.
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "nvfp4",
    ]

    # The owner writes K/V before calling the sparse attention implementation.
    forward_includes_kv_cache_update: bool = False

    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_QSA_TRITON"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        # QSA consumes manager pages directly and does not use FA4 paged attention.
        return [MultipleOf(16)]

    @staticmethod
    def get_impl_cls() -> type[Qwen4ExpQSAImpl]:
        return Qwen4ExpQSAImpl

    @staticmethod
    def get_builder_cls() -> type[Qwen4ExpQSAMetadataBuilder]:
        return Qwen4ExpQSAMetadataBuilder

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return False


class Qwen4ExpQSAImpl(AttentionImplBase[Qwen4ExpQSAMetadata]):
    """Run paged sparse GQA with the QSA Triton kernel."""

    can_return_lse_for_decode = True
    supports_dcp = True
    lse_base_on_e = False

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        kv_cache_dtype: str,
    ) -> None:
        self.cp_kv_cache_interleave_size = 1
        self._dcp_combine_ctx = CPTritonContext()
        if self.dcp_world_size > 1:
            config = get_current_vllm_config()
            self.cp_kv_cache_interleave_size = (
                config.parallel_config.cp_kv_cache_interleave_size
            )
            if config.cache_config.block_size % self.cp_kv_cache_interleave_size:
                raise NotImplementedError(
                    "Qwen4Exp QSA DCP requires a block size divisible by "
                    "cp_kv_cache_interleave_size"
                )
        if kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3", "nvfp4"):
            raise NotImplementedError(
                "Qwen4Exp QSA requires BF16, FP8 E4M3 or NVFP4 main KV"
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.nvfp4 = kv_cache_dtype == "nvfp4"
        if self.nvfp4 and (
            current_platform.get_device_capability() != (7, 5)
            or self.dcp_world_size != 1
            or head_size != 256
        ):
            raise NotImplementedError("Qwen4 NVFP4 KV requires SM75, DCP1 and 256-wide heads")

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Scatter K/V using the same layout and scales as the fused writer."""
        if self.nvfp4:
            from .ops.qsa_nvfp4 import store_nvfp4

            store_nvfp4(key, value, kv_cache, slot_mapping)
            return
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        ops.reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Qwen4ExpQSAMetadata,
        output: torch.Tensor,
        *,
        token_to_req: torch.Tensor,
        use_prefill_config: bool,
        output_gate: torch.Tensor,
        seq_lens: torch.Tensor | None = None,
        prefill_max_seq_len: int = 0,
    ) -> torch.Tensor:
        """Run sparse attention over the owner's indexer-selected K/V rows."""
        num_tokens = attn_metadata.num_actual_tokens
        output.zero_()
        if num_tokens == 0:
            return output

        topk_buffer = getattr(layer, "topk_indices_buffer", None)
        if topk_buffer is None:
            raise RuntimeError("QSA owner did not provide its top-k buffer")
        logical_indices = topk_buffer[:num_tokens]
        token_to_req = token_to_req[:num_tokens]
        key_cache, value_cache = kv_cache.transpose(1, 2).chunk(2, dim=-1)
        k_scale = v_scale = None
        if self.kv_cache_dtype in ("fp8", "fp8_e4m3"):
            # The cache is allocated as uint8; on sm_89+ reinterpret the e4m3
            # bytes (same itemsize, so shape and strides are preserved). Below
            # sm_89 the kernel byte-decodes the raw uint8 storage instead.
            if current_platform.has_device_capability(89):
                key_cache = key_cache.view(torch.float8_e4m3fn)
                value_cache = value_cache.view(torch.float8_e4m3fn)
            # Host-side per-tensor dequant scales (Python floats), as used by
            # other host-scale backends; folded into the kernel's scales.
            k_scale = layer._k_scale_float
            v_scale = layer._v_scale_float
        if query.dtype not in (torch.bfloat16, torch.float16) or key_cache.dtype not in (
            query.dtype,
            torch.float8_e4m3fn,
            torch.uint8,
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires K/V to match Q or use FP8 E4M3"
            )

        from .ops.qsa import qsa_sparse_paged_attention

        if self.dcp_world_size > 1:
            self._forward_qsa_dcp(
                query[:num_tokens],
                key_cache,
                value_cache,
                logical_indices,
                attn_metadata.block_table,
                token_to_req,
                use_prefill_config,
                output[:num_tokens],
                output_gate[:num_tokens],
                k_scale,
                v_scale,
                prefill_max_seq_len,
            )
            return output

        if (
            use_prefill_config
            and os.environ.get("VLLM_QWEN4_SM75_TUNING") == "1"
            and 0 < prefill_max_seq_len <= 4096
            and num_tokens > 32
            and attn_metadata.block_table.shape[0] == 1
            and key_cache.shape[2] == 1
            and query.dtype == torch.float16
            and key_cache.dtype == torch.uint8
            and (self.nvfp4 or (k_scale is not None and v_scale is not None))
            and current_platform.get_device_capability() == (7, 5)
        ):
            from .qsa_sm75_prefill import qsa_short_prefill

            qsa_short_prefill(
                query[:num_tokens], key_cache, value_cache, logical_indices,
                attn_metadata.block_table, prefill_max_seq_len, k_scale, v_scale,
                output=output[:num_tokens], output_gate=output_gate[:num_tokens],
                nvfp4=self.nvfp4,
            )
            logger.info_once("SM75 local short QSA prefill, %d rows.", num_tokens)
            return output

        qsa_sparse_paged_attention(
            query[:num_tokens],
            key_cache,
            value_cache,
            logical_indices,
            attn_metadata.block_table,
            token_to_req,
            use_prefill_config,
            output[:num_tokens],
            k_scale=k_scale,
            v_scale=v_scale,
            output_gate=output_gate[:num_tokens],
            nvfp4=self.nvfp4,
        )
        return output

    def _forward_qsa_dcp(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        logical_indices: torch.Tensor,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
        use_prefill_config: bool,
        output: torch.Tensor,
        output_gate: torch.Tensor,
        k_scale: float | None,
        v_scale: float | None,
        prefill_max_seq_len: int,
    ) -> None:
        from vllm.distributed.parallel_state import get_dcp_group

        from .ops.qsa import qsa_sparse_paged_attention
        from .ops.qsa_dcp import qsa_localize_dcp_indices

        group = get_dcp_group()
        if (
            use_prefill_config
            and os.environ.get("VLLM_QWEN4_SM75_TUNING") == "1"
            and 0 < prefill_max_seq_len <= 4096
            and query.shape[0] > 32
            and block_table.shape[0] == 1
            and query.shape[1:] == (4, 256)
            and key_cache.shape[2] == 1
            and query.dtype == torch.float16
            and key_cache.dtype == torch.uint8
            and self.dcp_world_size == 2
            and self.cp_kv_cache_interleave_size == 1
            and k_scale is not None
            and v_scale is not None
            and current_platform.get_device_capability() == (7, 5)
        ):
            from .qsa_sm75_prefill import qsa_short_prefill_rows

            context = prefill_max_seq_len
            padded_local_rows = (context + 1) // 2
            page_size = key_cache.shape[1]
            slots = torch.arange(padded_local_rows, device=query.device)
            pages = block_table[0, slots // page_size].long()
            valid = (pages >= 0) & (pages < key_cache.shape[0])
            pages = pages.clamp(0, key_cache.shape[0] - 1)
            packed = torch.empty(
                (padded_local_rows, 2 * query.shape[-1] + 1),
                dtype=torch.uint8, device=query.device,
            )
            packed[:, :256] = key_cache[pages, slots % page_size, 0]
            packed[:, 256:512] = value_cache[pages, slots % page_size, 0]
            packed[:, 512] = valid
            reached = group.all_gather(packed, dim=0)
            ordered = reached.reshape(2, padded_local_rows, 513).transpose(0, 1)
            ordered = ordered.reshape(-1, 513)[:context]
            local_out, _ = qsa_short_prefill_rows(
                query, ordered[:, :256].contiguous(), ordered[:, 256:512].contiguous(),
                ordered[:, 512].bool(), logical_indices, k_scale, v_scale,
                causal_suffix=True,
            )
            output.copy_(local_out * torch.sigmoid(output_gate.view_as(local_out).float()))
            return

        local_indices = qsa_localize_dcp_indices(
            logical_indices,
            torch.empty_like(logical_indices),
            self.dcp_world_size,
            self.dcp_rank,
            self.cp_kv_cache_interleave_size,
        )
        query_all_heads = group.all_gather(query.contiguous(), dim=1)
        grouped_attention = None
        if (
            use_prefill_config
            and os.environ.get("VLLM_QWEN4_SM75_TUNING") == "1"
            and prefill_max_seq_len > 4096
            and block_table.shape[0] == 1
            and query_all_heads.shape[1:] == (8, 256)
            and key_cache.shape[2] == 1
            and query.dtype == torch.float16
            and key_cache.dtype == torch.uint8
            and self.dcp_world_size == 2
            and self.cp_kv_cache_interleave_size == 1
            and k_scale is not None
            and v_scale is not None
            and current_platform.get_device_capability() == (7, 5)
        ):
            from .qsa_sm75_wmma import grouped_qsa_prefill

            grouped_attention = grouped_qsa_prefill(
                query_all_heads, key_cache, value_cache, local_indices,
                block_table, (prefill_max_seq_len + 1 - self.dcp_rank) // 2,
                k_scale, v_scale,
            )
        if grouped_attention is not None:
            partial_out, partial_lse, group_width = grouped_attention
            logger.info_once(
                "SM75 grouped QSA prefill context=%d rows=%d union=%d",
                prefill_max_seq_len, query.shape[0], group_width,
            )
        elif (
            use_prefill_config
            and os.environ.get("VLLM_QWEN4_SM75_TUNING") == "1"
            and 0 < prefill_max_seq_len <= 4096
            and query.shape[0] > 32
            and block_table.shape[0] == 1
            and query_all_heads.shape[1:] == (8, 256)
            and key_cache.shape[2] == 1
            and query.dtype == torch.float16
            and key_cache.dtype == torch.uint8
            and self.dcp_world_size == 2
            and self.cp_kv_cache_interleave_size == 1
            and k_scale is not None
            and v_scale is not None
            and current_platform.get_device_capability() == (7, 5)
        ):
            from .qsa_sm75_prefill import qsa_short_prefill

            partial_out, partial_lse = qsa_short_prefill(
                query_all_heads, key_cache, value_cache, local_indices,
                block_table, (prefill_max_seq_len + 1 - self.dcp_rank) // 2,
                k_scale, v_scale,
            )
        else:
            partial_out, partial_lse = qsa_sparse_paged_attention(
                query_all_heads,
                key_cache,
                value_cache,
                local_indices,
                block_table,
                token_to_req,
                use_prefill_config,
                k_scale=k_scale,
                v_scale=v_scale,
                return_lse=True,
            )
        # An empty shard emits zero output and -inf LSE.
        workspace = self.direct_sm75_dcp_workspace
        if (
            workspace is not None
            and not use_prefill_config
            and query.shape[0] <= 8
            and partial_out.dtype == torch.float32
        ):
            logger.info_once("SM75 QSA direct DCP2 merge, %d rows.", query.shape[0])
            merged = workspace.lse_reduce(partial_out, partial_lse, self.lse_base_on_e)
            output.copy_(merged * torch.sigmoid(output_gate.view_as(merged).float()))
            return

        merged = cp_lse_ag_out_rs(
            partial_out,
            partial_lse,
            group,
            ctx=self._dcp_combine_ctx,
            is_lse_base_on_e=self.lse_base_on_e,
        )
        output.copy_(merged * torch.sigmoid(output_gate.view_as(merged).float()))


class Qwen4ExpQSAAttention(Qwen3NextAttention, AttentionLayerBase):
    """Merged Qwen full-attention owner with a QSA indexer branch."""

    supports_dcp = True

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        topk_indices_buffer: torch.Tensor,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config
        self.page4_device_kv = not getattr(model_config.hf_text_config, "gguf_qsa_cpu_gib", 0)
        if cache_config is None:
            raise ValueError("Qwen4Exp QSA requires a paged KV cache")
        self.activation_dtype = model_config.dtype
        fp16_sm75 = (
            self.activation_dtype == torch.float16
            and current_platform.get_device_capability() == (7, 5)
        )
        if self.activation_dtype != torch.bfloat16 and not fp16_sm75:
            raise NotImplementedError("Qwen4Exp QSA requires BF16 or SM75 FP16")
        if fp16_sm75 and cache_config.cache_dtype == "bfloat16":
            raise NotImplementedError("SM75 QSA requires FP16 or FP8 E4M3 KV")
        if cache_config.cache_dtype not in (
            "auto",
            "bfloat16",
            "fp8",
            "fp8_e4m3",
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires BF16, FP8 E4M3 or NVFP4 main KV"
            )
        if getattr(quant_config, "kv_cache_scheme", None) is not None:
            raise NotImplementedError("Qwen4Exp QSA does not support KV quantization")
        parallel_config = vllm_config.parallel_config
        if parallel_config.prefill_context_parallel_size > 1:
            raise NotImplementedError(
                "Qwen4Exp QSA does not support prefill context parallelism"
            )
        if not getattr(config, "is_causal", True):
            raise NotImplementedError("Qwen4Exp QSA requires causal decoder attention")

        self.config = config
        self.hidden_size = int(config.hidden_size)
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = int(config.num_attention_heads)
        if self.total_num_heads % tp_size:
            raise ValueError("QSA attention heads must be divisible by TP size")
        self.num_heads = self.total_num_heads // tp_size
        # Decode/verify batches have at most 1 + num_spec query tokens per
        # request; use_prefill_config (max_query_len > this) steers the
        # config table. Shorter batches take the decode profile — harmless,
        # the difference is tile-shape tuning, not correctness.
        self._max_decode_query_len = 1 + vllm_config.num_speculative_tokens
        self.total_num_kv_heads = int(config.num_key_value_heads)
        if self.total_num_kv_heads >= tp_size:
            if self.total_num_kv_heads % tp_size:
                raise ValueError("QSA KV heads must be divisible by TP size")
        elif tp_size % self.total_num_kv_heads:
            raise ValueError("TP size must be divisible by replicated QSA KV heads")
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = int(config.head_dim or self.hidden_size // self.total_num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.dual_chunk_attention_config = getattr(
            config, "dual_chunk_attention_config", None
        )
        if self.dual_chunk_attention_config is not None:
            raise NotImplementedError("Qwen4Exp QSA does not support dual-chunk RoPE")
        # Qwen4Exp full-attention checkpoints always pack a sigmoid output
        # gate next to Q, even when an inherited config default says otherwise.
        self.attn_output_gate = True

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads * (1 + self.attn_output_gate),
            self.total_num_kv_heads,
            bias=False,
            quant_config=model.without_modelopt_fp4(quant_config),
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
            mrope_positions_factor=mrope_positions_factor(vllm_config),
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        mm_config = model_config.multimodal_config
        text_only = mm_config is None or mm_config.language_model_only
        mrope_section = getattr(self.rotary_emb, "mrope_section", None)
        supports_mrope = bool(
            type(self.rotary_emb) is MRotaryEmbedding
            and mrope_section
            and len(mrope_section) == 3
            and sum(mrope_section) == self.rotary_emb.rotary_dim // 2
            and getattr(self.rotary_emb, "mrope_interleaved", False)
        )
        supports_dtype = getattr(self.rotary_emb, "dtype", None) in (
            torch.float16,
            torch.bfloat16,
        )
        self.use_fused_qk_norm_rope_gate = (
            self.attn_output_gate
            and getattr(self.rotary_emb, "is_neox_style", False)
            and current_platform.is_cuda()
            and supports_dtype
            and (text_only or supports_mrope)
        )

        self.layer_name = f"{prefix}.attn"
        self.attn_type = AttentionType.DECODER
        self.kv_cache_dtype = qsa_kv_cache_dtype(cache_config, prefix)
        if self.kv_cache_dtype == "fp8" and os.environ.get("VLLM_QWEN4_NVFP4_KV") == "1":
            self.kv_cache_dtype = "nvfp4"
        self.kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(
            self.kv_cache_dtype, model_config
        )
        if self.kv_cache_torch_dtype not in (self.activation_dtype, torch.uint8):
            raise NotImplementedError(
                "Qwen4Exp QSA requires matching or FP8 E4M3 cache storage"
            )
        self.kv_sharing_target_layer_name = None
        self.kv_cache = torch.tensor([])
        set_default_quant_scales(self, register_buffer=True)

        self.attn_backend = Qwen4ExpQSABackend
        self.impl: Qwen4ExpQSAImpl = Qwen4ExpQSAImpl(  # type: ignore[assignment]
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
            self.kv_cache_dtype,
        )
        self.impl.direct_sm75_dcp_workspace = None
        if (
            fp16_sm75
            and os.environ.get("VLLM_QWEN4_SM75_TUNING") == "1"
            and tp_size == 4
            and parallel_config.decode_context_parallel_size == 2
            and vllm_config.scheduler_config.max_num_seqs == 1
            and self._max_decode_query_len == 8
            and (self.num_heads, self.head_dim) == (4, 256)
            and not parallel_config.use_ubatching
            # The workspace is a symmetric-memory rendezvous; skip it where
            # multicast is unavailable instead of failing at construction.
            and has_usable_symm_mem()
        ):
            from vllm.distributed.parallel_state import get_dcp_group
            from .qsa_direct_dcp_fp32 import get_fp32_workspace

            self.impl.direct_sm75_dcp_workspace = get_fp32_workspace(
                get_dcp_group().device_group,
                torch.device("cuda", torch.cuda.current_device()),
                8, self.num_heads, self.head_dim,
            )
        self.indexer = QSAIndexer(
            vllm_config=vllm_config,
            config=config,
            layer_id=layer_id,
            rotary_emb=self.rotary_emb,
            quant_config=quant_config,
            prefix=f"{prefix}.indexer",
        )
        # One launch does the indexer prepare, the main QK-norm/RoPE/gate and
        # the main K/V cache write (see QSAIndexer.forward); otherwise all of
        # them take the separate kernels. The fused writer receives an fp8
        # pointer, which Triton cannot lower below sm_89.
        self.use_fused_qsa_prepare = (
            not fp16_sm75
            and not self.impl.nvfp4
            and self.use_fused_qk_norm_rope_gate
            and self.indexer.use_fused_pre_indexer
            and (
                self.kv_cache_torch_dtype != torch.uint8
                or current_platform.has_device_capability(89)
            )
        )
        # Without a quant config here (BF16, or ModelOpt FP4, which keeps
        # attention in BF16) the fused layer is unquantized. Otherwise the
        # indexer shares the q/k/v GEMM only if it uses the same quant method.
        fused_quant_config = model.without_modelopt_fp4(quant_config)
        projection_method = type(self.qkv_proj.quant_method)
        self.fuse_indexer_projection = vllm_config.lora_config is None and (
            fused_quant_config is None
            or projection_method is type(self.indexer.index_qk_proj.quant_method)
        )
        if self.fuse_indexer_projection:
            self.index_qk_size = self.indexer.index_qk_proj.output_size
            self.qkv_proj = Qwen4ExpQSAQKVIndexerLinear(
                self.qkv_proj,
                self.index_qk_size,
                fused_quant_config,
            )
            del self.indexer.index_qk_proj

        # MTP skip_topk steps reuse rows frozen from step 0; the valid count
        # is a row column, so compaction/reuse keep it paired with the content.
        self.topk_indices_buffer = topk_indices_buffer

        static_context = vllm_config.compilation_config.static_forward_context
        if self.layer_name in static_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static_context[self.layer_name] = self

    def process_weights_after_loading(self) -> None:
        self._k_scale_float = self._k_scale.item()
        self._v_scale_float = self._v_scale.item()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = None
        if self.fuse_indexer_projection:
            mapper = WeightsMapper(
                orig_to_new_stacked={
                    "indexer.index_qk_proj.": ("qkv_proj.", 3),
                }
            )
        return AutoWeightsLoader(self).load_weights(weights, mapper=mapper)

    def get_attn_backend(self) -> type[AttentionBackend]:
        return self.attn_backend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        return FullAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            head_size_v=self.head_dim,
            dtype=self.kv_cache_torch_dtype,
            kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),
            state_content_bytes=(
                2 * (self.head_dim // 2 + self.head_dim // 16)
                if self.impl.nvfp4 else None
            ),
        )

    @eager_break_during_capture
    def _run_qsa(
        self,
        projected_qk: torch.Tensor,
        positions: torch.Tensor,
        query: torch.Tensor | None,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        output: torch.Tensor,
        output_gate: torch.Tensor | None,
        qkv: torch.Tensor,
    ) -> None:
        # query/key/value/output_gate are None when the fused prepare runs
        # inside the indexer launch.
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            # Profiling/dummy run: the indexer allocates its selection scratch
            # on demand, so touch its peak here for the memory profiler (as
            # sparse_attn_indexer does): the prefill logits budget or the
            # worst-case decode logits [decode tokens, compressed columns],
            # plus the top-k workspace.
            logits_bytes = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
            cfg = get_current_vllm_config_or_none()
            if cfg is not None:
                spec = cfg.speculative_config
                num_spec = spec.num_speculative_tokens if spec is not None else 0
                decode_tokens = min(
                    cfg.scheduler_config.max_num_seqs * (num_spec + 1),
                    cfg.scheduler_config.max_num_batched_tokens,
                )
                block_size = cfg.cache_config.block_size
                columns = cdiv(cfg.model_config.max_model_len, block_size) * cdiv(
                    block_size, self.indexer.compress_ratio
                )
                logits_bytes = max(logits_bytes, decode_tokens * columns * 4)
            _ = torch.empty(
                logits_bytes + _TOPK_WORKSPACE_BYTES,
                dtype=torch.uint8,
                device=output.device,
            )
            output.zero_()
            return
        main_metadata = cast(Qwen4ExpQSAMetadata, metadata[self.layer_name])
        if self.kv_cache.numel() == 0:
            raise RuntimeError("QSA main K/V cache is not bound")

        num_tokens = main_metadata.num_actual_tokens
        indexer_metadata = cast(
            QSAIndexerMetadata,
            metadata[self.indexer.raw_key_cache.prefix],
        )
        selected, main_outputs = self.indexer(
            projected_qk,
            positions,
            self.topk_indices_buffer[:num_tokens],
            attn=self,
            qkv=qkv,
            slot_mapping=main_metadata.slot_mapping,
        )
        if selected.shape != (num_tokens, self.indexer.packed_output_width):
            raise RuntimeError("QSA indexer returned an invalid selection shape")
        if main_outputs is None:
            assert key is not None and value is not None
            self.impl.do_kv_cache_update(
                self,
                key,
                value,
                self.kv_cache,
                main_metadata.slot_mapping,
            )
        else:
            query, output_gate = main_outputs
        assert query is not None and output_gate is not None
        self.impl.forward(
            self,
            query,
            self.kv_cache,
            main_metadata,
            output,
            token_to_req=indexer_metadata.token_to_req,
            seq_lens=indexer_metadata.seq_lens,
            prefill_max_seq_len=indexer_metadata.max_seq_len,
            use_prefill_config=main_metadata.max_query_len > self._max_decode_query_len,
            output_gate=output_gate,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        if self.fuse_indexer_projection:
            qkv, projected_qk = qkv.split(
                [2 * self.q_size + 2 * self.kv_size, self.index_qk_size], dim=-1
            )
        else:
            projected_qk, _ = self.indexer.index_qk_proj(hidden_states)
        num_tokens = hidden_states.shape[0]
        if not self.use_fused_qsa_prepare:
            q, k, v, gate = self._project_qkv_gate(qkv, positions)
            assert gate is not None
            query = q.view(num_tokens, self.num_heads, self.head_dim)
            key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
            value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        else:
            # Norm/RoPE/gate and the K/V cache write happen inside _run_qsa.
            query = key = value = gate = None
        attn_output = qkv.new_empty(num_tokens, self.num_heads, self.head_dim)
        self._run_qsa(
            projected_qk,
            positions,
            query,
            key,
            value,
            attn_output,
            gate,
            qkv,
        )
        flat_output = attn_output.view(num_tokens, -1)
        output, _ = self.o_proj(flat_output)
        return output


__all__ = [
    "QSAIndexer",
    "Qwen4ExpQSAAttention",
    "Qwen4ExpQSABackend",
    "Qwen4ExpQSAImpl",
]
