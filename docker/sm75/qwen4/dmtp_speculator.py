# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 D-MTP with a native MTP anchor and a six-token parallel draft."""

from copy import copy

import torch

from vllm.config import SpeculativeConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.config.vllm import get_layers_from_vllm_config
from vllm.v1.worker.gpu.attn_utils import init_attn_backend
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import prepare_prefill_inputs


class Qwen4DMTPConfig(DFlash2SpeculatorConfig):
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.qwen4_dmtp.Qwen4DMTPSpeculator"
    )

    @classmethod
    def adapt_draft_model_config(cls, spec):
        config = spec.draft_model_config.hf_config
        draft = getattr(config, "dflash_config", {})
        if draft.get("target_hidden_source") != "post_next_hc_mix":
            raise ValueError("D-MTP requires a Qwen4 dual-anchor draft checkpoint")
        # EAGLEConfig preserves architecture names already prefixed with DFlash.
        config.architectures = ["DFlashQwen4DMTPDraftModel"]
        super().adapt_draft_model_config(spec)
        config = spec.draft_model_config.hf_config
        draft = config.dflash_config
        if draft["scored_query_slots"] != list(range(1, 7)) or spec.num_speculative_tokens != 7:
            raise ValueError("Expected the Qwen4 dual-anchor 7-1-8 draft")
        # Plain text positions are identical along the three MRoPE axes.
        config.rope_parameters = dict(
            rope_type="default", rope_theta=config.rope_parameters["rope_theta"],
            partial_rotary_factor=draft["partial_rotary_factor"]
        )
        draft["sample_from_anchor"] = False


class Qwen4DMTPSpeculator(DFlash2Speculator):
    _speculator_name = "Qwen4 D-MTP"

    def __init__(self, vllm_config, device):
        self.mtp_config = copy(vllm_config)
        self.mtp_config.parallel_config = copy(vllm_config.parallel_config)
        # The native MTP step consumes the target's gathered HC states.
        self.mtp_config.parallel_config.enable_hc_sp = False
        super().__init__(vllm_config, device)
        if self.dcp_size != 1:
            raise ValueError("Qwen4 D-MTP requires draft DCP1")
        self.mask_ids = (
            torch.arange(1, 7, device=device) + self.parallel_drafting_token_id
        )
        self.mtp_inputs = InputBuffers(
            max_num_reqs=self.max_num_reqs, max_num_tokens=self.max_num_tokens,
            device=device,
        )
        self.mtp_last_rows = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
        self.mtp_step = torch.zeros(1, dtype=torch.int32, device=device)
        self.t1 = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
        self.t1_hidden = torch.zeros(self.max_num_reqs, self.hidden_size, dtype=self.dtype, device=device)

    def load_draft_model(self, target_model, target_attn_layer_names):
        def registered_layers():
            return set(get_layers_from_vllm_config(self.vllm_config, AttentionLayerBase))

        mtp_config = self.mtp_config
        mtp_config.speculative_config = SpeculativeConfig(
            method="mtp", num_speculative_tokens=1,
            target_model_config=mtp_config.model_config,
            target_parallel_config=mtp_config.parallel_config,
        )
        self.mtp = load_eagle_model(target_model, mtp_config)
        self.mtp_layers = registered_layers() - target_attn_layer_names
        return super().load_draft_model(target_model, target_attn_layer_names)

    def set_attn(self, model_state, kv_cache_config, block_tables,
                 target_input_buffers, target_attn_groups):
        all_draft_layers = self.draft_attn_layer_names
        self.draft_attn_layer_names = all_draft_layers - self.mtp_layers
        try:
            super().set_attn(model_state, kv_cache_config, block_tables,
                             target_input_buffers, target_attn_groups)
        finally:
            self.draft_attn_layer_names = all_draft_layers
        self.mtp_attn_groups, _, _ = init_attn_backend(
            kv_cache_config, self.mtp_config, self.device,
            active_layer_names=self.mtp_layers,
            block_table_widths=[t.shape[1] for t in block_tables.input_block_tables],
        )

    def _propose_t1(self, batch, slot_mappings, hc, sampled, rejected,
                    last_sampled, next_prefill, *, skip_attn_for_profiling):
        n = batch.num_tokens_after_padding
        num_reqs = batch.num_reqs
        prepare_prefill_inputs(
            self.mtp_last_rows, self.mtp_step, self.mtp_inputs, batch,
            sampled, rejected, last_sampled, next_prefill, self.max_num_reqs,
        )
        metadata = None
        if not skip_attn_for_profiling:
            metadata = self.model_state.prepare_attn(
                batch, CUDAGraphMode.NONE,
                tuple(t[:batch.num_reqs_after_padding] for t in self.block_tables.input_block_tables),
                self.block_tables.slot_mappings[:, :n],
                self.mtp_attn_groups, self.kv_cache_config,
            )
            slot_mappings = {name: slot_mappings[name] for name in self.mtp_layers}
        # The initial KV sizing pass has no bound cache or MTP attention groups.
        # QSA handles metadata=None by reserving indexer scratch without KV writes.
        with set_forward_context(metadata, self.mtp_config, num_tokens=n,
                                 slot_mapping=slot_mappings):
            hidden, _ = self.mtp(
                input_ids=self.mtp_inputs.input_ids[:n],
                positions=self.mtp_inputs.positions[:n],
                hidden_states=hc[:n],
            )
            self.t1_hidden[:num_reqs] = hidden[self.mtp_last_rows[:num_reqs]]
            logits = self.mtp.compute_logits(self.t1_hidden[:num_reqs])
            self.t1[:num_reqs] = logits.argmax(dim=-1)

    @torch.inference_mode()
    def propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states,
                aux_hidden_states, num_sampled, num_rejected, last_sampled,
                next_prefill_tokens, temperature, seeds, dp_sync_state=None,
                dummy_run=False, skip_attn_for_dummy_run=False, mm_inputs=None,
                is_profile=False, num_speculative_tokens=None):
        # Include the native MTP prefill workspace in startup KV budgeting.
        if not dummy_run or is_profile:
            self._propose_t1(input_batch, slot_mappings, last_hidden_states,
                             num_sampled, num_rejected, last_sampled,
                             next_prefill_tokens,
                             skip_attn_for_profiling=skip_attn_for_dummy_run)
        return super().propose(
            input_batch, attn_metadata, slot_mappings,
            last_hidden_states[:, :self.hidden_size], aux_hidden_states,
            num_sampled, num_rejected, last_sampled, next_prefill_tokens,
            temperature, seeds, dp_sync_state, dummy_run,
            skip_attn_for_dummy_run, mm_inputs, is_profile, num_speculative_tokens
        )

    def _generate_draft(self, num_reqs, num_tokens_padded, attn_metadata,
                        slot_mappings, num_tokens_across_dp,
                        cudagraph_runtime_mode=None):
        mode = cudagraph_runtime_mode or CUDAGraphMode.NONE
        blocks = self.input_buffers.input_ids[:num_tokens_padded].view(-1, 8)
        blocks[:, 1] = self.t1[:blocks.shape[0]]
        blocks[:, 2:] = self.mask_ids
        with set_forward_context(
            attn_metadata, self.vllm_config, num_tokens=num_tokens_padded,
            cudagraph_runtime_mode=mode, num_tokens_across_dp=num_tokens_across_dp,
            slot_mapping=slot_mappings,
            is_padding=self.input_buffers.is_padding[:num_tokens_padded],
        ):
            embedded = self.model.embed_dmtp_inputs(blocks.flatten(), self.t1_hidden[:blocks.shape[0]])
            hidden = self.model(
                blocks.flatten(),
                self.input_buffers.positions[:num_tokens_padded],
                embedded,
            ).view(-1, 8, self.hidden_size)[:num_reqs, 1:7].contiguous()
        ids, unary = self.model.compute_candidates(hidden.flatten(0, 1))
        ids = ids.view(num_reqs, 6, self.top_k)
        scores = self.model.model.candidate_selector(
            ids, unary.view_as(ids), hidden, self.t1[:num_reqs]
        )
        requests = torch.arange(num_reqs, device=ids.device)
        previous = torch.zeros_like(requests)
        self.draft_tokens[:num_reqs, 0] = self.t1[:num_reqs]
        for step in range(6):
            previous = scores[requests, step, previous].argmax(dim=-1)
            self.draft_tokens[:num_reqs, step + 1] = ids[requests, step, previous]
