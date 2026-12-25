# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from functools import partial

import torch
import triton

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_tp_group, graph_capture
from vllm.logger import init_logger
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.eagle.utils import get_target_lm_head
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

from .config import AUX_LAYERS, GDN_LAYERS, QSA_LAYERS
from .kernels import _stage_gdn_layer_kernel, _stage_step_kernel, stage_qsa_slots
from .model import QSAKVPoolDesc

logger = init_logger(__name__)
FEATURE_TAPS = tuple(AUX_LAYERS.index(layer) for layer in (20, 24, 28, 32, 36))
STATE_TAPS = tuple(AUX_LAYERS.index(layer) for layer in GDN_LAYERS)
SELECTION_SIZE = 2048
RECENT_WINDOW = 512


def vocabulary_shard(layer, vocab_size, tp):
    shard_size, remainder = divmod(vocab_size, tp.world_size)
    indices = layer.shard_indices
    first = shard_size * tp.rank_in_group
    weight = layer.weight.detach()
    if (
        remainder
        or not isinstance(layer.quant_method, UnquantizedEmbeddingMethod)
        or layer.org_vocab_size != vocab_size
        or indices.org_vocab_start_index != first
        or indices.org_vocab_end_index != first + shard_size
        or weight.dtype != torch.float16
        or weight.shape[0] != shard_size
        or not weight.is_contiguous()
    ):
        raise ValueError("DSpine2 requires contiguous FP16 target vocabulary shards.")
    return weight


class DSpine2Speculator(DraftModelSpeculator):
    """Stages committed Qwen4 state and replays a single-request draft graph."""

    def __init__(self, vllm_config, device):
        super().__init__(vllm_config, device)
        parallel = vllm_config.parallel_config
        model = vllm_config.model_config
        cache = vllm_config.cache_config
        if (
            not current_platform.is_device_capability(75)
            or parallel.tensor_parallel_size != 4
            or parallel.pipeline_parallel_size != 1
            or parallel.data_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or self.speculative_config.draft_tensor_parallel_size != 4
            or self.max_num_reqs != 1
            or model.enforce_eager
        ):
            raise ValueError(
                "DSpine2 requires SM75 TP4, a single sequence and CUDA Graphs."
            )
        if (
            model.supports_multimodal_inputs
            and not model.multimodal_config.language_model_only
            or cache.enable_prefix_caching
            or cache.cache_dtype not in ("fp8", "fp8_e4m3")
            or vllm_config.kv_transfer_config is not None
            or vllm_config.lora_config is not None
            or self.draft_watermarker is not None
        ):
            raise ValueError(
                "DSpine2 requires text-only FP8 KV with prefix caching disabled."
            )
        self.attn_groups = []
        self.graph = None
        self.qsa = {}
        self.gdn = {}
        self.qsa_rows = {}
        self.qsa_hooks = []
        self.history = {
            layer: torch.zeros(
                (2, 3, self.hidden_size), device=device, dtype=self.dtype
            )
            for layer in GDN_LAYERS
        }
        self.history_valid = torch.zeros((2, 3), device=device, dtype=torch.bool)

        self.anchor = torch.zeros((1,), device=device, dtype=torch.long)
        self.length = torch.zeros_like(self.anchor)
        self.active = torch.zeros_like(self.anchor, dtype=torch.bool)
        self.req_slot = torch.zeros_like(self.anchor)
        self.committed = torch.zeros_like(self.anchor)
        self.last_row = torch.zeros_like(self.anchor)
        self.hidden = torch.zeros(
            (1, self.hidden_size), device=device, dtype=self.dtype
        )
        self.features = torch.zeros(
            (1, 5, self.hidden_size), device=device, dtype=self.dtype
        )
        self.boundary = {
            layer: torch.zeros_like(self.history[layer][:1]) for layer in GDN_LAYERS
        }
        self.boundary_valid = torch.zeros_like(self.history_valid[:1])
        self.state_slots = {
            layer: torch.zeros_like(self.anchor, dtype=torch.int32)
            for layer in GDN_LAYERS
        }
        self.cache_slots = {
            layer: torch.zeros((1, SELECTION_SIZE), device=device, dtype=torch.int32)
            for layer in QSA_LAYERS
        }
        self.cache_counts = {
            layer: torch.zeros_like(self.anchor, dtype=torch.int32)
            for layer in QSA_LAYERS
        }

    def add_request(self, req_index):
        self.history_valid[req_index].zero_()

    def reset_state(self):
        self.history_valid.zero_()

    def shutdown(self):
        for hook in self.qsa_hooks:
            hook.remove()
        self.qsa_hooks.clear()
        self.graph = None

    def _save_qsa_selection(self, layer_id, attn, args, kwargs, output):
        if isinstance(output, torch.Tensor):
            rows = output.shape[0]
            self.qsa_rows[layer_id][:rows].copy_(attn.topk_indices_buffer[:rows])

    def load_draft_model(self, target_model, target_attn_layer_names):
        language_model = target_model.get_language_model()
        decoder = language_model.model
        if tuple(getattr(decoder, "_dflash_aux_boundaries", ())) != AUX_LAYERS:
            raise RuntimeError("DSpine2 target did not configure the required HC taps.")
        for index in QSA_LAYERS:
            attn = decoder.layers[index].self_attn
            self.qsa[index] = attn
            width = attn.indexer.packed_output_width
            self.qsa_rows[index] = torch.empty(
                (self.max_num_tokens, width), device=self.device, dtype=torch.int32
            )
            hook = attn.register_forward_hook(
                partial(self._save_qsa_selection, index), with_kwargs=True
            )
            self.qsa_hooks.append(hook)
        self.gdn = {index: decoder.layers[index].linear_attn for index in GDN_LAYERS}

        tp = get_tp_group()
        head = get_target_lm_head(target_model, language_model)
        draft = get_model(
            vllm_config=self.vllm_config,
            model_config=self.draft_model_config,
            load_config=get_draft_load_config(self.vllm_config),
        )
        draft.bind_target_vocab_and_pack(
            vocabulary_shard(decoder.embed_tokens, self.vocab_size, tp),
            vocabulary_shard(head, self.vocab_size, tp),
            device=self.device,
            max_bs=1,
            tp_rank=tp.rank_in_group,
            tp_size=tp.world_size,
        )
        return draft

    def set_attn(
        self,
        model_state,
        kv_cache_config,
        block_tables,
        target_input_buffers,
        target_attn_groups,
    ):
        self.tables = block_tables
        group_by_name = {
            name: group_idx
            for group_idx, group in enumerate(kv_cache_config.kv_cache_groups)
            for name in group.layer_names
        }
        self.qsa_groups = {
            layer: group_by_name[attn.layer_name] for layer, attn in self.qsa.items()
        }

    def init_cudagraph_manager(self, cudagraph_mode):
        if cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY:
            raise ValueError(
                f"DSpine2 requires FULL_DECODE_ONLY, got {cudagraph_mode}."
            )

    def _draft(self, qsa, gdn):
        tokens = self.model.forward_draft_step(
            anc_tok=self.anchor,
            anc_pos=self.length,
            valid_prev=self.active,
            h_prev=self.hidden,
            aux_prev=self.features,
            qsa_sel_slots=self.cache_slots,
            qsa_sel_cnts=self.cache_counts,
            gdn_ssm_pools=gdn,
            gdn_mamba_slots=self.state_slots,
            gdn_bnd_x=self.boundary,
            gdn_bnd_valid=self.boundary_valid,
            qsa_kv_descs=qsa,
        )
        self.draft_tokens.copy_(tokens)

    def _profile(self):
        # Profile kernel workspaces before target KV allocation.
        kv = torch.zeros(
            (1, self.model._local_kv_heads, 16, 256),
            device=self.device,
            dtype=torch.uint8,
        )
        qsa = dict.fromkeys(QSA_LAYERS, QSAKVPoolDesc.from_plain_tensors(kv, kv))
        state = torch.zeros(
            (1, self.model._local_v_heads, 128, 128),
            device=self.device,
            dtype=torch.float32,
        )
        self._draft(qsa, dict.fromkeys(GDN_LAYERS, state))

    def capture(self):
        if self.graph is not None:
            return
        qsa = {}
        for layer, attn in self.qsa.items():
            key, value = attn.kv_cache.split(attn.head_dim, dim=-1)
            qsa[layer] = QSAKVPoolDesc.from_plain_tensors(
                key,
                value,
                k_global_scale=attn._k_scale_float,
                v_global_scale=attn._v_scale_float,
            )
        gdn = {layer: attn.kv_cache[1] for layer, attn in self.gdn.items()}
        with graph_capture(self.device) as context:
            self._draft(qsa, gdn)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=context.stream):
                self._draft(qsa, gdn)
        logger.info("Captured Qwen4 DSpine2 draft CUDA Graph for batch size 1.")

    def _stage_selection(self):
        # Packed QSA rows already contain expanded token indices. The final
        # column is the valid count. Append the recent window after sparse rows.
        for layer, group in self.qsa_groups.items():
            packed = self.qsa_rows[layer]
            block_table = self.tables.input_block_tables[group]
            width = packed.shape[1] - 1
            stage_qsa_slots[(1,)](
                packed,
                block_table,
                self.length,
                self.last_row,
                self.active,
                self.cache_slots[layer],
                self.cache_counts[layer],
                WIDTH=width,
                TILE=triton.next_power_of_2(width),
                MAX_BLOCKS=block_table.shape[1],
                PAGE=self.tables.block_sizes[group],
                SELECT=SELECTION_SIZE,
                RECENT=RECENT_WINDOW,
                num_warps=8,
            )

    def _stage_gdn(self, attn_metadata, aux):
        for layer_index, (layer, tap) in enumerate(zip(GDN_LAYERS, STATE_TAPS)):
            metadata = attn_metadata[self.gdn[layer].prefix]
            spec = metadata.spec_state_indices_tensor
            has_spec = spec is not None and spec.numel() > 0
            if has_spec:
                spec_ptr = spec
                spec_stride = spec.shape[-1]
            else:
                spec_ptr = metadata.non_spec_state_indices_tensor
                spec_stride = 1
            _stage_gdn_layer_kernel[(triton.cdiv(self.hidden_size, 256),)](
                self.req_slot,
                self.committed,
                self.last_row,
                aux[tap],
                spec_ptr,
                metadata.non_spec_state_indices_tensor,
                self.history[layer],
                self.boundary[layer],
                self.history_valid,
                self.boundary_valid,
                self.state_slots[layer],
                spec_stride,
                HAS_SPEC=has_spec,
                UPDATE_VALID=layer_index == 0,
                H=self.hidden_size,
                BLOCK_D=256,
                num_warps=8,
            )

    def propose(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        aux_hidden_states,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
        temperature,
        seeds,
        dp_sync_state=None,
        dummy_run=False,
        skip_attn_for_dummy_run=False,
        mm_inputs=None,
        is_profile=False,
        num_speculative_tokens=None,
    ):
        if dummy_run:
            if self.graph is None:
                self._profile()
            return self.draft_tokens
        if self.graph is None:
            # Extensible KV cache runs scheduler warmup before target capture.
            # Capture the draft as soon as the bound caches are in use.
            self.capture()
        _stage_step_kernel[(triton.cdiv(self.hidden_size, 256),)](
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            num_rejected,
            input_batch.seq_lens,
            num_sampled,
            last_sampled,
            last_hidden_states,
            aux_hidden_states[FEATURE_TAPS[0]],
            aux_hidden_states[FEATURE_TAPS[1]],
            aux_hidden_states[FEATURE_TAPS[2]],
            aux_hidden_states[FEATURE_TAPS[3]],
            aux_hidden_states[FEATURE_TAPS[4]],
            self.active,
            self.length,
            self.anchor,
            self.hidden,
            self.features,
            self.req_slot,
            self.committed,
            self.last_row,
            last_hidden_states.shape[0],
            H=self.hidden_size,
            BLOCK_D=256,
            num_warps=4,
        )
        self._stage_gdn(attn_metadata, aux_hidden_states)
        if (
            input_batch.num_computed_prefill_tokens_np[0]
            + input_batch.num_scheduled_tokens[0]
            < input_batch.prefill_len_np[0]
        ):
            return self.draft_tokens.fill_(-1)
        self._stage_selection()
        self.graph.replay()
        return self.draft_tokens.masked_fill(~self.active[:, None], -1)
