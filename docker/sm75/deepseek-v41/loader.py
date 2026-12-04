# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load ISTA's text-only DeepSeek V4.1 Coder GGUF in native vLLM."""

from dataclasses import replace

import gguf
import numpy as np
import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.utils import remap_topk_to_local
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_make_workspace_new,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
    apply_fp8_marlin_linear,
    prepare_fp8_layer_for_marlin,
)
from vllm.model_executor.model_loader.base_loader import BaseModelLoader

from .deepseek_v41_checkpoint import DeepseekV41Checkpoint
from .quantization.config import GGUFConfig
from .quantization.fused_moe import GGUFMoEMethod, fused_moe_gguf
from .quantization.gguf_grouped_prefill import grouped_prefill


logger = init_logger("vllm.sm75.deepseek_v41_gguf")


# Converter tensor names are also documented in 1CatAI/1Cat-vLLM #1277.
_DENSE = {
    "attn_norm.weight": "attn_norm.weight",
    "ffn_norm.weight": "ffn_norm.weight",
    "attn_q_a.weight": "attn.wq_a.weight",
    "attn_q_a_norm.weight": "attn.q_norm.weight",
    "attn_q_b.weight": "attn.wq_b.weight",
    "attn_kv.weight": "attn.wkv.weight",
    "attn_kv_a_norm.weight": "attn.kv_norm.weight",
    "attn_output_a.weight": "attn.wo_a.weight",
    "attn_output_b.weight": "attn.wo_b.weight",
    "attn_sinks.weight": "attn.attn_sink",
    "attn_compressor_kv.weight": "attn.compressor.wkv.weight",
    "attn_compressor_gate.weight": "attn.compressor.wgate.weight",
    "attn_compressor_norm.weight": "attn.compressor.norm.weight",
    "indexer.attn_q_b.weight": "attn.indexer.wq_b.weight",
    "indexer.proj.weight": "attn.indexer.weights_proj.weight",
    "indexer.attn_k.weight": "attn.indexer.wk.weight",
    "indexer.k_norm.weight": "attn.indexer.k_norm.weight",
    "ffn_gate_inp.weight": "ffn.gate.weight",
    "exp_probs_b.bias": "ffn.gate.e_score_correction_bias",
    "ffn_gate_shexp.weight": "ffn.shared_experts.w1.weight",
    "ffn_up_shexp.weight": "ffn.shared_experts.w3.weight",
    "ffn_down_shexp.weight": "ffn.shared_experts.down_proj.weight",
    "engram_kv.weight": "engram.wkv.weight",
    "engram_gate.weight": "engram.q_weight",
    **{
        f"hc_{branch}_{part}.weight": f"hc_{branch}_{part}"
        for branch in ("attn", "ffn")
        for part in ("fn", "base", "scale")
    },
}


class DeepseekV41MoEMethod(GGUFMoEMethod):
    def create_weights(
        self, layer, num_experts, hidden_size, intermediate_size_per_partition,
        params_dtype, **extra_weight_attrs,
    ):
        # The loader installs already packed whole local experts. Keep
        # parameters registered for the usual vLLM model residency accounting.
        for name in ("w13_weight", "w2_weight"):
            layer.register_parameter(
                name, torch.nn.Parameter(torch.empty(0, dtype=torch.uint8),
                                         requires_grad=False)
            )

    def process_weights_after_loading(self, layer):
        pass

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        if layer.expert_map is not None:
            topk_ids = remap_topk_to_local(
                topk_ids.contiguous(), layer.expert_map, out_dtype=torch.int32
            )
        if x.shape[0] >= 128:
            # IQ MMVQ repeats the dot product for every token. Prefill reuses
            # each dequantized local expert across its routed tokens.
            return grouped_prefill(
                x, layer.w13_weight, layer.w2_weight, topk_weights, topk_ids,
                *layer.gguf_types, MoEActivation.from_str(layer.activation.value),
                experts_per_batch=6, swiglu_limit=self.moe.swiglu_limit,
            )
        return fused_moe_gguf(
            x, layer.w13_weight, layer.w2_weight, topk_weights, topk_ids,
            *layer.gguf_types, layer.activation.value,
            swiglu_limit=self.moe.swiglu_limit,
        )


class DeepseekV41MarlinLinear(UnquantizedLinearMethod):
    """Requantize a loaded FP16 TP shard to channel-scaled E4M3."""

    def process_weights_after_loading(self, layer):
        weight = layer.weight.detach()
        size_n, size_k = weight.shape
        layer.orig_dtype = weight.dtype
        layer.output_size_per_partition = size_n
        layer.input_size_per_partition = size_k
        # The SM75 kernel folds the E4M3 exponent bias into the FP16 scale.
        # Floor the scale before conversion so the folded scale is representable.
        scale = weight.abs().amax(dim=1).float().div_(448.0).clamp_min_(2.0 ** -20)
        quantized = (weight.float() / scale[:, None]).to(torch.float8_e4m3fn)
        layer.weight = torch.nn.Parameter(quantized, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
        prepare_fp8_layer_for_marlin(layer, size_k_first=False)
        layer.marlin_workspace = marlin_make_workspace_new(weight.device)

    def apply(self, layer, x, bias=None):
        return apply_fp8_marlin_linear(
            x, layer.weight, layer.weight_scale, layer.marlin_workspace,
            layer.output_size_per_partition, layer.input_size_per_partition, bias,
        )


class DeepseekV41Quantization(GGUFConfig):
    def __init__(self, marlin=False):
        super().__init__()
        self.marlin = marlin

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, RoutedExperts):
            return DeepseekV41MoEMethod(self, layer.moe_config)
        if isinstance(layer, LinearBase):
            # wo_a is consumed as a dense grouped matrix by sparse attention.
            if self.marlin and prefix.endswith((
                ".attn.fused_wqa_wkv", ".attn.wq_b", ".attn.wo_b",
                ".attn.indexer.wq_b", ".shared_experts.gate_up_proj",
                ".shared_experts.down_proj", ".main_proj",
            )):
                return DeepseekV41MarlinLinear()
            return UnquantizedLinearMethod()
        return None


def _dense(tensor, dtype):
    if tensor.tensor_type == gguf.GGMLQuantizationType.F32:
        return torch.from_numpy(np.array(tensor.data, copy=True))
    if tensor.tensor_type == gguf.GGMLQuantizationType.F16:
        return torch.from_numpy(np.array(tensor.data, copy=True)).to(dtype)
    shape = tuple(reversed(tensor.shape))
    if len(shape) != 2:
        raise ValueError(f"Expected a matrix for {tensor.name}")
    result = torch.empty(shape, dtype=dtype, device="cpu")
    for begin in range(0, shape[0], 256):
        rows = gguf.dequantize(tensor.data[begin:begin + 256], tensor.tensor_type)
        result[begin:begin + len(rows)].copy_(torch.from_numpy(rows))
    return result


class DeepseekV41GGUFLoader(BaseModelLoader):
    def download_model(self, model_config):
        self._checkpoint()

    def _checkpoint(self):
        options = self.load_config.model_loader_extra_config
        if "gguf_file" not in options or options.keys() - {"gguf_file", "marlin"}:
            raise ValueError("Set the first shard in model_loader_extra_config.gguf_file")
        return DeepseekV41Checkpoint(options["gguf_file"])

    def load_model(self, vllm_config, model_config, prefix=""):
        parallel = vllm_config.parallel_config
        if (
            parallel.pipeline_parallel_size != 1
            or parallel.data_parallel_size != 1
            or parallel.enable_eplb
            or (parallel.tensor_parallel_size > 1 and not parallel.enable_expert_parallel)
        ):
            raise ValueError("DeepSeek Coder GGUF requires TP+EP, with PP=DP=1")
        self.checkpoint = self._checkpoint()
        config = model_config.hf_config
        if not getattr(config, "sm75_sparse_mla", False):
            raise ValueError("DeepSeek Coder GGUF requires sm75_sparse_mla")
        if (
            config.num_hidden_layers != self.checkpoint.num_layers
            or config.hidden_size != self.checkpoint.hidden_size
            or config.moe_intermediate_size != self.checkpoint.expert_size
            or config.n_routed_experts != self.checkpoint.num_experts
            or tuple(config.engram_layer_ids) != self.checkpoint.engram_metadata.layers
        ):
            raise ValueError("DeepSeek Coder GGUF metadata does not match its config")
        marlin = self.load_config.model_loader_extra_config.get("marlin", False)
        if not isinstance(marlin, bool):
            raise ValueError("model_loader_extra_config.marlin must be a boolean")
        config._sm75_engram_checkpoint = self.checkpoint
        try:
            model = super().load_model(
                replace(vllm_config, quant_config=DeepseekV41Quantization(marlin)),
                model_config,
                prefix,
            )
            if marlin:
                count = sum(
                    isinstance(getattr(module, "quant_method", None), DeepseekV41MarlinLinear)
                    for module in model.modules()
                )
                logger.info("DeepSeek GGUF FP8 Marlin enabled for %d linear shards", count)
            return model
        finally:
            del config._sm75_engram_checkpoint

    def load_weights(self, model, model_config):
        checkpoint = self.checkpoint
        llm = getattr(model, "language_model", model)
        params = dict(llm.named_parameters())
        loaded = set()
        for name, target in (
            ("token_embd.weight", "model.embed_tokens.weight"),
            ("output.weight", "lm_head.weight"),
            ("output_norm.weight", "model.norm.weight"),
        ):
            param = params[target]
            weight = _dense(checkpoint.backbone[name], model_config.dtype)
            loader = getattr(param, "weight_loader", None)
            loader(param, weight) if loader is not None else param.data.copy_(weight)
            loaded.add(target)
        loaded.update("model." + n for n in llm.model.load_weights(self._layer_tensors(model_config)))

        for layer_id, layer in enumerate(llm.model.layers):
            experts = layer.ffn.experts.routed_experts
            count = layer.ffn.n_local_experts
            begin = layer.ffn.experts_start_idx
            ref = layer.ffn.gate.weight
            gate, up, down = checkpoint.expert_weights(layer_id, begin, begin + count)
            if gate[1] != up[1]:
                raise ValueError(f"Layer {layer_id} gate and up expert quantizations differ")
            _, rows, width = gate[2].shape
            w13 = torch.empty((count, rows * 2, width), dtype=torch.uint8, device=ref.device)
            for shard, source in zip(w13.split(rows, dim=1), (gate, up)):
                shard.copy_(torch.from_numpy(np.array(source[2], copy=True)))
            w2 = torch.from_numpy(np.array(down[2], copy=True)).to(ref.device)
            experts.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
            experts.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
            experts.gguf_types = (int(gate[1]), int(down[1]))

        missing = {
            name for name in params.keys() - loaded
            if not name.endswith((".w13_weight", ".w2_weight", ".engram.k_weight"))
        }
        if missing:
            raise ValueError(f"Missing DeepSeek Coder parameters: {sorted(missing)[:12]}")

    def _layer_tensors(self, model_config):
        for name, tensor in self.checkpoint.backbone.items():
            if not name.startswith("blk."):
                continue
            _, layer, suffix = name.split(".", 2)
            if suffix.endswith("_exps.weight"):
                continue
            if suffix == "exp_probs_b_vl.bias" and not model_config.hf_config.vision_n_layers:
                continue
            target = "ffn.gate.bias_vl" if suffix == "exp_probs_b_vl.bias" else _DENSE[suffix]
            yield f"layers.{layer}.{target}", _dense(tensor, model_config.dtype)


class DeepseekV41DSparkLoader(BaseModelLoader):
    """Load a separate packed DSpark checkpoint for the GGUF target."""

    def download_model(self, model_config):
        pass

    def load_model(self, vllm_config, model_config, prefix=""):
        return super().load_model(
            replace(vllm_config, quant_config=DeepseekV41Quantization(marlin=True)),
            model_config,
            prefix,
        )

    def load_weights(self, model, model_config):
        import json
        from pathlib import Path

        folder = Path(model_config.model)
        binary = np.memmap(folder / "dspark.bin", dtype=np.uint8, mode="r")
        entries = json.loads((folder / "dspark.json").read_text())["tensors"]
        metadata = {name: (kind, offset, size, shape) for name, kind, offset, size, shape in entries}

        def read(name):
            kind, offset, size, shape = metadata[name]
            raw = binary[offset:offset + size]
            if kind == "F32":
                return torch.from_numpy(raw.copy()).view(torch.float32).reshape(shape)
            if kind == "BF16":
                return torch.from_numpy(raw.copy()).view(torch.bfloat16).reshape(shape)
            if kind == "Q8_0":
                return torch.from_numpy(
                    gguf.dequantize(raw.reshape(shape[0], -1), gguf.GGMLQuantizationType.Q8_0)
                )
            raise ValueError(f"Unexpected DSpark tensor type {kind} for {name}")

        loaded = model.load_weights(
            (name, read(name)) for name in metadata if ".experts." not in name
        )
        for layer_id, layer in enumerate(model.model.layers):
            experts = layer.ffn.experts.routed_experts
            count = layer.ffn.n_local_experts
            first = layer.ffn.experts_start_idx

            def pack(shard, expert):
                key = f"mtp.{layer_id}.ffn.experts.{expert}.w{shard}.weight"
                kind, offset, size, shape = metadata[key]
                if kind != "IQ2_XXS":
                    raise ValueError(f"Unexpected DSpark expert type {kind} for {key}")
                return binary[offset:offset + size].reshape(shape[0], -1)

            gate = np.stack([pack(1, expert) for expert in range(first, first + count)])
            up = np.stack([pack(3, expert) for expert in range(first, first + count)])
            down = np.stack([pack(2, expert) for expert in range(first, first + count)])
            device = layer.ffn.gate.weight.device
            experts.w13_weight = torch.nn.Parameter(
                torch.from_numpy(np.concatenate((gate, up), axis=1)).to(device),
                requires_grad=False,
            )
            experts.w2_weight = torch.nn.Parameter(
                torch.from_numpy(down).to(device), requires_grad=False,
            )
            kind = int(gguf.GGMLQuantizationType.IQ2_XXS)
            experts.gguf_types = (kind, kind)

        missing = {
            name for name, _ in model.named_parameters() if name not in loaded
            and not name.endswith((".w13_weight", ".w2_weight"))
            and name not in ("model.embed_tokens.weight", "lm_head.weight")
        }
        if missing:
            raise ValueError(f"Missing DSpark parameters: {sorted(missing)}")
