# SPDX-License-Identifier: MIT
# Recurrence adapted from LoopedQwen, copyright (c) 2026 Jason Titus.
# See loopedqwen-LICENSE alongside this source.

import hashlib
from copy import copy
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.platforms import current_platform

logger = init_logger(__name__)
ADAPTER_SHA256 = "cd1328a223cf9e8b30da5f44c8b051d909de5a1e7e6abf6f1cc3fb963c968494"
CORE_START = 12
CORE_END = 28
PASSES = 3


def _rms(streams):
    return (streams.square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()


class WorkspaceEntry(nn.Module):
    def __init__(self, weights, pass_index, device, shared=None):
        super().__init__()
        if shared is None:
            self.register_buffer("state_norm", weights["norm_s.weight"].to(device))
            self.register_buffer("anchor_norm", weights["norm_a.weight"].to(device))
            self.register_buffer("down", weights["entry_a"].T.contiguous().to(device))
            self.register_buffer("up", weights["entry_b"].T.contiguous().to(device))
        else:
            for name in ("state_norm", "anchor_norm", "down", "up"):
                self.register_buffer(name, getattr(shared, name))
        for name in ("state", "mix"):
            gate = (
                weights[f"g_{name}_base"]
                + weights[f"g_{name}_pass"][pass_index]
                + weights[f"g_{name}_rem"][PASSES - 2 - pass_index]
            )
            self.register_buffer(f"{name}_gate", gate.tanh().to(device))

    def forward(self, anchor, previous):
        a = anchor.float()
        anchor_streams = a.unflatten(-1, (4, 2048))
        anchor_rms = _rms(anchor_streams)
        state_streams = previous.float().unflatten(-1, (4, 2048))
        state_norm = state_streams.div_(_rms(state_streams)).flatten(-2)
        state_norm.mul_(self.state_norm)
        anchor_norm = (anchor_streams / anchor_rms).flatten(-2).mul_(self.anchor_norm)
        delta = (torch.cat((state_norm, anchor_norm), dim=-1) @ self.down) @ self.up
        del anchor_norm
        delta = delta.unflatten(-1, (4, 2048))
        delta.mul_(anchor_rms / _rms(delta))
        delta = delta.flatten(-2).mul_(self.mix_gate)
        state_norm.unflatten(-1, (4, 2048)).mul_(anchor_rms)
        state_norm.sub_(a).mul_(self.state_gate)
        return (a + state_norm).add_(delta).to(anchor.dtype)


class CrossPassMixer(nn.Module):
    def __init__(self, weights, pass_index, device, shared=None):
        super().__init__()
        if shared is None:
            self.register_buffer("norm", weights["norm.weight"].to(device))
            self.register_buffer("down", weights["mix_a"].T.contiguous().to(device))
            self.register_buffer("up", weights["mix_b"].T.contiguous().to(device))
        else:
            for name in ("norm", "down", "up"):
                self.register_buffer(name, getattr(shared, name))
        for name, stem in (("gamma", "gamma"), ("delta_kappa", "dkappa")):
            gate = (
                weights[name]
                + weights[f"{stem}_pass"][pass_index]
                + weights[f"{stem}_rem"][PASSES - 2 - pass_index]
            )
            self.register_buffer(name, gate.tanh().to(device))

    def forward(self, hidden, previous):
        x = hidden.float()
        streams = previous.float().unflatten(-1, (4, 2048))
        normalized = streams.div_(_rms(streams)).flatten(-2).mul_(self.norm)
        delta = ((normalized @ self.down) @ self.up).unflatten(-1, (4, 2048))
        del normalized, streams
        x_rms = _rms(x.unflatten(-1, (4, 2048)))
        delta.mul_(x_rms / _rms(delta))
        delta = delta.flatten(-2).mul_(self.gamma)
        return (x + self.delta_kappa * x).add_(delta).to(hidden.dtype)


class AdapterLinear(nn.Module):
    """Apply local LoRA shards while preserving the base kernel and reduce point."""

    def __init__(self, base, shards, weights, pass_index, device, dtype):
        super().__init__()
        self.base = base
        self.row_parallel = isinstance(base, RowParallelLinear)
        self.parts = []
        offset = 0
        for name, width, rank in shards:
            a = weights[f"{name}.lora_a"]
            b = weights[f"{name}.lora_b"]
            scale = 32.0 / a.shape[0]
            if pass_index is not None:
                scale = scale * (
                    1 + weights[f"{name}.pass_delta"][pass_index]
                    + weights[f"{name}.rem_delta"][PASSES - 2 - pass_index]
                )
            if self.row_parallel:
                a = a.narrow(1, base.tp_rank * base.input_size_per_partition,
                             base.input_size_per_partition)
            else:
                b = b.narrow(0, rank * width, width)
            index = len(self.parts)
            self.register_buffer(f"a_{index}", a.T.contiguous().to(device, dtype))
            self.register_buffer(f"b_{index}", (b * scale).T.contiguous().to(device, dtype))
            self.parts.append((index, offset, width))
            offset += width
        self.adapted_width = offset

    def forward(self, x):
        if self.row_parallel:
            base = self.base
            if not base.input_is_parallel:
                x = x.split(base.input_size_per_partition, dim=-1)[base.tp_rank].contiguous()
            bias = None if base.tp_rank > 0 or base.skip_bias_add else base.bias
            y = base.quant_method.apply(base, x, bias) + (x @ self.a_0) @ self.b_0
            if base.reduce_results and base.tp_size > 1:
                y = tensor_model_parallel_all_reduce(y)
            return (y, base.bias if base.skip_bias_add else None) if base.return_bias else y

        result = self.base(x)
        y = result[0] if isinstance(result, tuple) else result
        parts = [
            y.narrow(-1, offset, width)
            + (x @ getattr(self, f"a_{index}")) @ getattr(self, f"b_{index}")
            for index, offset, width in self.parts
        ]
        # The fused QSA projection ends with the unchanged, replicated indexer.
        if y.shape[-1] > self.adapted_width:
            parts.append(y[..., self.adapted_width:])
        y = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        return (y, *result[1:]) if isinstance(result, tuple) else y


def _adapt_layer(layer, weights, pass_index, device, dtype):
    def adapt(owner, attr, names, widths, ranks=None):
        base = getattr(owner, attr)
        if ranks is None:
            ranks = [getattr(base, "tp_rank", 0)] * len(names)
        setattr(owner, attr, AdapterLinear(
            base, zip(names, widths, ranks, strict=True), weights, pass_index, device, dtype
        ))

    if layer.layer_type == "linear_attention":
        attn = layer.linear_attn
        tp = attn.tp_size
        adapt(attn, "in_proj_qkvz",
              ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
              (attn.conv_dim // tp, attn.value_dim // tp))
        adapt(attn, "in_proj_ba", ("linear_attn.in_proj_b", "linear_attn.in_proj_a"),
              (attn.num_v_heads // tp,) * 2)
        adapt(attn, "out_proj", ("linear_attn.out_proj",), (layer.config.hidden_size,))
    else:
        attn = layer.self_attn
        proj = attn.qkv_proj
        kv_rank = proj.tp_rank // proj.num_kv_head_replicas
        adapt(attn, "qkv_proj", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
              (2 * attn.q_size, attn.kv_size, attn.kv_size),
              (proj.tp_rank, kv_rank, kv_rank))
        adapt(attn, "o_proj", ("self_attn.o_proj",), (layer.config.hidden_size,))

    mlp = layer.mlp
    if pass_index is not None:
        adapt(mlp, "gate", ("mlp.gate",), (layer.config.num_experts,), (0,))
        mlp.experts.gate = mlp.gate
    shared = mlp.shared_expert
    if shared is None:
        raise ValueError("Looped Qwen4 requires an unfused shared expert")
    width = shared.gate_up_proj.output_size_per_partition // 2
    adapt(shared, "gate_up_proj", ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"),
          (width, width))
    adapt(shared, "down_proj", ("mlp.shared_expert.down_proj",), (layer.config.hidden_size,))


def _shell(module):
    shell = copy(module)
    # The shell owns its child bindings. Loaded parameters stay shared.
    shell._modules = module._modules.copy()
    return shell


def _clone_layer(layer, vllm_config, virtual_index):
    cfg = vllm_config.compilation_config
    src_marker = f".layers.{layer.layer_idx}."
    dst_marker = f".layers.{virtual_index}."

    def rename(name):
        if src_marker not in name:
            raise RuntimeError(f"Could not assign a new loop cache owner for {name}")
        return name.replace(src_marker, dst_marker, 1)

    def cache_owner(src, name_attr):
        dst = _shell(src)
        name = rename(getattr(src, name_attr))
        if name in cfg.static_forward_context:
            raise RuntimeError(f"Duplicate loop cache owner {name}")
        setattr(dst, name_attr, name)
        cfg.static_forward_context[name] = dst
        return dst

    dst = _shell(layer)
    if layer.layer_type == "linear_attention":
        dst.linear_attn = cache_owner(layer.linear_attn, "prefix")
        dst.linear_attn._forward_method = dst.linear_attn.forward_cuda
    else:
        src = layer.self_attn
        dst.self_attn = cache_owner(src, "layer_name")
        indexer = _shell(src.indexer)
        indexer.prefix = rename(indexer.prefix)
        indexer.raw_key_cache = cache_owner(indexer.raw_key_cache, "prefix")
        indexer.compressed_key_cache = cache_owner(indexer.compressed_key_cache, "prefix")
        dst.self_attn.indexer = indexer

    mlp = dst.mlp = _shell(layer.mlp)
    mlp.shared_expert = _shell(layer.mlp.shared_expert)
    runner = layer.mlp.experts
    mlp.experts = MoERunner(
        layer_name=rename(runner.layer_name),
        moe_config=runner.moe_config,
        router=runner.router,
        routed_experts=runner.routed_experts,
        gate=mlp.gate,
        shared_experts=None if mlp.replicate_shared_expert else mlp.shared_expert,
    )
    return dst


def _subtree(weights, prefix):
    return {key[len(prefix):]: val for key, val in weights.items() if key.startswith(prefix)}


class LoopedCore(nn.Module):
    def __init__(self, model, vllm_config, adapter, device):
        super().__init__()
        parallel = vllm_config.parallel_config
        if (not current_platform.is_cuda()
                or current_platform.get_device_capability() != (7, 5)
                or parallel.pipeline_parallel_size != 1
                or parallel.tensor_parallel_size not in (2, 4)
                or parallel.enable_expert_parallel
                or parallel.enable_hc_sp
                or parallel.use_sequence_parallel_moe):
            raise ValueError("Looped Qwen4 requires SM75, TP2 or TP4, PP1 and replicated HC")
        if vllm_config.model_config.dtype != torch.float16:
            raise ValueError("Looped Qwen4 on SM75 requires FP16 activations")
        if (model.config.num_hidden_layers, model.config.hc_count, model.config.hidden_size) != (40, 4, 2048):
            raise ValueError("The Looped Qwen4 adapter requires the 40-layer Qwen4-35B-A3B model")
        if any(layer > CORE_START for layer in model.config.ple_layer_ids):
            raise ValueError("The Looped Qwen4 adapter requires PLE in the prelude")

        path = Path(adapter)
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != ADAPTER_SHA256:
                raise ValueError("Unexpected Looped Qwen4 adapter checksum")
        weights = {key: value.float() for key, value in load_file(path).items()}
        dtype = vllm_config.model_config.dtype
        self.entries = nn.ModuleList()
        self.passes = nn.ModuleList()
        self.mixers = nn.ModuleList()
        moe_order = vllm_config.compilation_config.static_all_moe_layers
        before = moe_order.index(model.layers[CORE_END].mlp.experts.layer_name)
        original_count = len(moe_order)

        for pass_index in range(PASSES - 1):
            self.entries.append(WorkspaceEntry(
                _subtree(weights, "workspace_entry."),
                pass_index,
                device,
                self.entries[0] if pass_index else None,
            ))
            layers = nn.ModuleList()
            mixers = nn.ModuleDict()
            for step, layer_index in enumerate(range(CORE_START, CORE_END)):
                virtual_index = model.config.num_hidden_layers + pass_index * (CORE_END - CORE_START) + step
                layer = _clone_layer(model.layers[layer_index], vllm_config, virtual_index)
                prefix = f"core_steps.{step}."
                _adapt_layer(layer, _subtree(weights, prefix + "layer."), pass_index, device, dtype)
                layers.append(layer)
                mixer = _subtree(weights, prefix + "mixer.")
                if mixer:
                    mixers[str(step)] = CrossPassMixer(
                        mixer,
                        pass_index,
                        device,
                        self.mixers[0][str(step)] if pass_index else None,
                    )
            self.passes.append(layers)
            self.mixers.append(mixers)
        moe_order[:] = moe_order[:before] + moe_order[original_count:] + moe_order[before:original_count]

        for step in range(8):
            _adapt_layer(model.layers[CORE_END + step], _subtree(weights, f"coda.{step}."), None, device, dtype)
        logger.info("Loaded Looped Qwen4 v3 (three passes, layers 12–27)")

    def forward(self, anchor, previous, positions, aux_states, boundaries):
        for pass_index, layers in enumerate(self.passes):
            hidden = self.entries[pass_index](anchor, previous)
            mixers = self.mixers[pass_index]
            output = injection = None
            for step, layer in enumerate(layers):
                if str(step) in mixers:
                    if output is not None:
                        hidden = layers[step - 1].mlp_hyper_connection.combine(hidden, output, injection)
                        output = injection = None
                    hidden = mixers[str(step)](hidden, previous)
                hidden, output, injection = layer(
                    hidden_states=hidden,
                    prev_block_output=output,
                    prev_injection=injection,
                    positions=positions,
                    input_ids=None,
                    query_start_loc=None,
                    ngram_context=None,
                    dflash_aux_states=(
                        aux_states
                        if pass_index == PASSES - 2 and CORE_START + step in boundaries
                        else None
                    ),
                )
            previous = layers[-1].mlp_hyper_connection.combine(hidden, output, injection)
        return previous
