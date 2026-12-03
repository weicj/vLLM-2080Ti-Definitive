# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flash Next GGUF loader for vLLM v0.34.0 and vllm-gguf-plugin."""

import json
import math
import os
import re
from dataclasses import replace
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors import safe_open
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.model_loader.utils import initialize_model, process_weights_after_loading
from vllm.utils.torch_utils import set_default_torch_dtype

from .gguf_flash_next import (
    PLE_TENSOR,
    Q2_0,
    TQ2_T,
    FlashNextGGUFReader,
    read_gyro_signs,
    read_ple_config,
    repack_q2_0_to_q4_1,
)
from .loader import GGUFLoadPlan, GGUFModelLoader
from .quantization.config import GGUFConfig
from .quantization.gguf_expert_cache import attach_cache
from .quantization.gguf_q2_compact import repack_q2_0_for_tp
from .weights_adapter.qwen3_5 import (
    Qwen35GGUFAdapter,
    _gdn_value_head_layout,
    build_qwen35_vision_mapper,
    qwen35_layer_substr,
)

logger = init_logger("vllm.gguf.flash_next")

# Names and inverse converter transforms follow 1Cat-vLLM v1.5.4's
# Qwen4Exp adapter, with GDN transforms from the upstream GGUF plugin.
_LAYER_NAMES = qwen35_layer_substr(is_moe=True) | {
    "indexer.q_norm.": "self_attn.indexer.q_layernorm.",
    "indexer.k_norm.": "self_attn.indexer.k_layernorm.",
    "indexer.q_proj.": "self_attn.indexer.q_proj.",
    "indexer.k_proj.": "self_attn.indexer.k_proj.",
    "ple_key.": "ple.key_proj.",
    "ple_value.": "ple.value_proj.",
    "ple_norm_key.": "ple.norm_key.",
    "ple_norm_query.": "ple.norm_query.",
    "ple_norm_conv.": "ple.norm_conv.",
    "ple_conv1d.": "ple.conv1d.",
}
_HC_NAMES = {
    "norm": "hc_norm",
    "down": "input_mix_weight_down",
    "up": "input_mix_weight_up",
    "inject": "block_inject_weight",
}
_FLOAT_TYPES = {
    gguf.GGMLQuantizationType.F32,
    gguf.GGMLQuantizationType.F16,
    gguf.GGMLQuantizationType.BF16,
}


def _uses_dense_hyper_connection(name: str) -> bool:
    return any(
        f".{module}." in name
        for module in ("attn_hyper_connection", "mlp_hyper_connection", "hyper_connection_mixer")
    )


def _tensor_weight(tensor):
    if tensor.tensor_type == gguf.GGMLQuantizationType.BF16:
        return torch.from_numpy(tensor.data.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(tensor.data)


def _vision_tensors(path):
    mapper = build_qwen35_vision_mapper()
    for tensor in gguf.GGUFReader(path, mode="c").tensors:
        name = mapper.apply_list([tensor.name])[0]
        if name == tensor.name or tensor.tensor_type not in _FLOAT_TYPES:
            raise ValueError(f"Unsupported Flash Next vision tensor {tensor.name}")
        yield name, tensor


def _vision_weights(path, model_config):
    patch_key = "model.visual.patch_embed.proj.weight"
    patch_parts = {}
    for name, tensor in _vision_tensors(path):
        weight = _tensor_weight(tensor)
        if name == patch_key or name.startswith(patch_key + "."):
            index = 0 if name == patch_key else int(name.rsplit(".", 1)[1])
            patch_parts[index] = weight
        else:
            yield name, weight
    temporal_size = model_config.hf_config.vision_config.temporal_patch_size
    if set(patch_parts) != set(range(temporal_size)):
        raise ValueError("Incomplete Flash Next vision patch embedding")
    yield patch_key, torch.stack([patch_parts[i] for i in range(temporal_size)], dim=2)


def _mapped_name(raw: str) -> str:
    if raw == "token_embd.weight":
        return "model.embed_tokens.weight"
    if raw == "output.weight":
        return "lm_head.weight"
    if raw.startswith("output_hc_"):
        mode, _, rest = raw.removeprefix("output_hc_").partition(".")
        return f"model.hyper_connection_mixer.{_HC_NAMES[mode]}.{rest}"
    match = re.fullmatch(r"blk\.(\d+)\.(.+)", raw)
    if not match:
        raise ValueError(f"Unknown Flash Next GGUF tensor {raw}")
    block, leaf = match.groups()
    prefix = f"model.layers.{block}."
    hc = re.fullmatch(r"hc_(attn|ffn)_(\w+)\.weight", leaf)
    if hc:
        side, mode = hc.groups()
        path = "attn_hyper_connection" if side == "attn" else "mlp_hyper_connection"
        return f"{prefix}{path}.{_HC_NAMES[mode]}.weight"
    if leaf == "ssm_a":
        return prefix + "linear_attn.A_log"
    for source, target in _LAYER_NAMES.items():
        if leaf.startswith(source):
            return prefix + target + leaf[len(source):]
    raise ValueError(f"Unknown Flash Next GGUF layer tensor {raw}")


class Qwen4ExpFlashNextWeights(Qwen35GGUFAdapter):
    def __init__(self, backbone: str):
        self.reader = FlashNextGGUFReader(backbone, mode="c")
        self.tensors = {tensor.name: tensor for tensor in self.reader.tensors}

    def iter_weights(self, mapping, config, dtype):
        indexer_pairs = {}
        layout = _gdn_value_head_layout(config)
        compact_q2 = os.environ.get("VLLM_QWEN_AUDIT_COMPACT_Q2") == "1"
        for raw, name in mapping.items():
            tensor = self.tensors[raw]
            kind = int(tensor.tensor_type)
            if ".mlp.experts." in name:
                for expert, packed in enumerate(tensor.data):
                    local_name = name.replace(".experts.0.", f".experts.{expert}.")
                    storage_kind = kind
                    if kind == Q2_0:
                        if compact_q2:
                            packed = repack_q2_0_for_tp(packed)
                        else:
                            packed = repack_q2_0_to_q4_1(packed)
                            storage_kind = int(gguf.GGMLQuantizationType.Q4_1)
                    yield local_name.removesuffix("weight") + "weight_type", torch.tensor(
                        storage_kind
                    )
                    yield local_name, torch.from_numpy(packed)
                continue
            quantized = kind not in _FLOAT_TYPES
            if quantized and _uses_dense_hyper_connection(name):
                # GatedResidual creates dense projections and merges down/inject.
                dense = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
                weight = torch.from_numpy(dense).to(dtype)
                quantized = False
            else:
                weight = _tensor_weight(tensor)
            if name.endswith(("indexer.q_proj.weight", "indexer.k_proj.weight")):
                prefix, proj, _ = name.rsplit(".", 2)
                indexer_pairs.setdefault(prefix, {})[proj] = weight.to(dtype)
                continue
            if quantized:
                yield name.removesuffix("weight") + "weight_type", torch.tensor(kind)
            transformed = (
                self._restore_gdn_weight(
                    name, weight, config, layout,
                    {name.removesuffix(".weight")} if quantized else set(),
                )
                if layout is not None
                else None
            )
            if transformed is not None:
                weight = transformed
            elif name.endswith(".A_log"):
                weight = torch.log(-weight.float())
            elif (
                name.endswith("norm.weight")
                and not name.endswith("linear_attn.norm.weight")
            ) or name.endswith((
                ".ple.norm_key.weight", ".ple.norm_query.weight", ".ple.norm_conv.weight",
            )):
                weight = weight - 1
            elif name.endswith("conv1d.weight") and weight.ndim == 2:
                weight = weight.unsqueeze(1)
            elif name.endswith(".mlp.shared_expert_gate.weight") and weight.ndim == 1:
                weight = weight.unsqueeze(0)
            yield name, weight
        for prefix, pair in indexer_pairs.items():
            if set(pair) != {"q_proj", "k_proj"}:
                raise ValueError(f"Incomplete Flash Next indexer Q/K at {prefix}")
            yield prefix + ".index_qk_proj.weight", torch.cat((pair["q_proj"], pair["k_proj"]))


class Qwen4ExpDraftExpertQuantization(GGUFConfig):
    """Apply GGUF methods only to the draft's routed expert bank."""

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, RoutedExperts):
            return super().get_quant_method(layer, prefix)
        if isinstance(layer, LinearBase):
            return UnquantizedLinearMethod()
        return None


class Qwen4ExpGGUFLoader(GGUFModelLoader):
    """Load Flash Next GGUF weights, PLE table, and optional vision tower."""

    def __init__(self, load_config):
        options = dict(load_config.model_loader_extra_config or {})
        self._ple_file = options.pop("ple", None)
        super().__init__(replace(load_config, model_loader_extra_config=options))

    def load_model(self, vllm_config, model_config, prefix=""):
        if model_config.runner_type == "draft":
            return self._load_draft(vllm_config, model_config, prefix)
        config = model_config.hf_config.get_text_config()
        cpu_gib = float(getattr(config, "gguf_expert_cpu_gib", 0))
        if not math.isfinite(cpu_gib) or cpu_gib < 0:
            raise ValueError("GGUF expert CPU budget must be a finite nonnegative GiB value")
        quant_config = vllm_config.quant_config
        cpu_bytes = int(cpu_gib * 1024**3)
        quant_config.flash_next_uva_bytes_remaining = cpu_bytes
        quant_config.flash_next_staged_expert_decode = bool(
            getattr(config, "gguf_staged_expert_decode", False)
        )
        self._parallel_config = vllm_config.parallel_config
        model = super().load_model(vllm_config, model_config, prefix)
        slots = int(getattr(config, "gguf_expert_cache_slots", 0))
        if slots:
            cache_bytes = 0
            for layer in model.modules():
                if isinstance(layer, RoutedExperts):
                    for name in ("w13_weight", "w2_weight"):
                        cache_bytes += attach_cache(layer, name, slots)
            if not cache_bytes:
                raise ValueError("GGUF expert cache requires at least one RAM-backed expert bank")
            logger.info("GGUF hot expert cache uses %.3f GiB of GPU memory", cache_bytes / 1024**3)
        signs = getattr(config, "gguf_gyro_signs", {})
        if signs:
            from .quantization.gguf_gyro import expert_tables

            tables = {}
            for layer in model.modules():
                if not isinstance(layer, RoutedExperts):
                    continue
                if (layer.w13_weight_type.weight_type != TQ2_T
                        or layer.w2_weight_type.weight_type != TQ2_T
                        or layer.expert_map is None):
                    raise ValueError("Gyro requires complete, expert-parallel trellis banks")
                w13, w2 = layer.w13_weight, layer.w2_weight
                hidden, inner = w2.shape[1], w13.shape[1] // 2
                if (w13.shape != (w2.shape[0], 2 * inner, hidden // 128 * 34)
                        or w2.shape[2] != inner // 128 * 34
                        or hidden % 128 or inner % 128 or not w13.is_contiguous()
                        or not w2.is_contiguous()):
                    raise ValueError("Gyro packed expert shapes do not match the rotations")
                key = (hidden, inner, w13.device)
                if key not in tables:
                    tables[key] = expert_tables(signs, *key)
                layer.gguf_gyro_tables = tables[key]
        if cpu_bytes:
            used = cpu_bytes - quant_config.flash_next_uva_bytes_remaining
            logger.info("GGUF expert banks use %.3f GiB of pinned CPU memory", used / 1024**3)
        return model

    def _load_draft(self, vllm_config, model_config, prefix):
        directory = Path(model_config.model)
        config = model_config.hf_config.get_text_config()
        if vllm_config.parallel_config.pipeline_parallel_size != 1 or config.mtp_num_hidden_layers != 1:
            raise ValueError("The Flash Next GGUF draft expects one MTP layer and PP1")
        draft_config = replace(vllm_config, model_config=model_config)
        draft_config.quant_config = Qwen4ExpDraftExpertQuantization()
        device = torch.device(vllm_config.device_config.device)
        with set_default_torch_dtype(model_config.dtype):
            with device:
                model = initialize_model(
                    vllm_config=draft_config, model_config=model_config, prefix=prefix
                )
            model.load_weights(self._draft_weights(directory))
            process_weights_after_loading(model, model_config, device)
        return model

    def _draft_weights(self, directory):
        index = json.loads((directory / "model.safetensors.index.json").read_text())
        by_shard = {}
        for name, shard in index["weight_map"].items():
            if name.startswith("mtp.") and ".mlp.experts." not in name:
                by_shard.setdefault(shard, []).append(name)
        for shard, names in by_shard.items():
            with safe_open(directory / shard, framework="pt") as checkpoint:
                for name in names:
                    yield name, checkpoint.get_tensor(name)
        reader = gguf.GGUFReader(directory / "experts-q4_0.gguf", mode="c")
        expert_weights = {
            "ffn_gate_exps.weight": "gate_proj.",
            "ffn_up_exps.weight": "up_proj.",
            "ffn_down_exps.weight": "down_proj.",
        }
        if {tensor.name for tensor in reader.tensors} != expert_weights.keys():
            raise ValueError("Incomplete Flash Next draft GGUF expert bank")
        for tensor in reader.tensors:
            if tensor.tensor_type != gguf.GGMLQuantizationType.Q4_0:
                raise ValueError(f"Unexpected Flash Next draft expert type: {tensor.tensor_type}")
            projection = expert_weights[tensor.name]
            for expert, packed in enumerate(tensor.data):
                prefix = f"mtp.layers.0.mlp.experts.{expert}.{projection}"
                yield prefix + "weight_type", torch.tensor(int(tensor.tensor_type))
                yield prefix + "weight", torch.from_numpy(packed)

    def _prepare_adapter(self, model_config):
        files = self._prepare_model_files(model_config)
        metadata = None
        if self._ple_file is None and len(files.backbone) == 2:
            backbone, ple_file = files.backbone
        elif self._ple_file is None and len(files.backbone) == 3:
            metadata, backbone, ple_file = files.backbone
            if gguf.GGUFReader(metadata).tensors:
                raise ValueError("The first Flash Next GGUF shard must contain only metadata")
        elif self._ple_file is not None and len(files.backbone) == 1:
            (backbone,) = files.backbone
            ple_file = self._ple_file
        else:
            raise ValueError(
                "Flash Next expects backbone and PLE shards, optionally preceded by a "
                "metadata shard, or a standalone backbone with the 'ple' model loader option"
            )
        if bool(files.mm_proj) != (model_config.multimodal_config is not None):
            raise ValueError("Flash Next multimodal configuration requires a vision GGUF")
        adapter = Qwen4ExpFlashNextWeights(backbone)
        config = model_config.hf_config.get_text_config()
        config.gguf_gyro_signs = read_gyro_signs(adapter.reader)
        if config.gguf_gyro_signs:
            parallel = getattr(self, "_parallel_config", None)
            if (
                parallel is None
                or not parallel.enable_expert_parallel
                or parallel.tensor_parallel_size < 2
                or parallel.data_parallel_size != 1
                or parallel.enable_eplb
                or getattr(config, "gguf_expert_cpu_gib", 0)
            ):
                raise ValueError(
                    "Gyro requires GPU-resident experts with expert parallelism, "
                    "tensor parallel size >= 2, and data parallel size 1"
                )
        config.gguf_ple_table = read_ple_config(Path(metadata or backbone), Path(ple_file))
        config.tie_word_embeddings = False
        mapping = {}
        unquantized = set()
        for raw, tensor in adapter.tensors.items():
            if raw == PLE_TENSOR:
                continue
            name = _mapped_name(raw)
            if name.startswith("model.layers.") and int(name.split(".")[2]) >= config.num_hidden_layers:
                continue
            if files.mm_proj is not None and name.startswith("model."):
                name = "model.language_model." + name.removeprefix("model.")
            mapping[raw] = name
            if tensor.tensor_type in _FLOAT_TYPES and ".mlp.experts." not in name:
                if ".indexer." in name and name.endswith((".q_proj.weight", ".k_proj.weight")):
                    unquantized.add(name.rsplit(".", 2)[0] + ".index_qk_proj")
                elif name.endswith(".weight"):
                    unquantized.add(name.removesuffix(".weight"))
        if files.mm_proj is not None:
            unquantized.update(
                name.removesuffix(".weight")
                for name, _ in _vision_tensors(files.mm_proj)
                if name.endswith(".weight")
            )
        layouts = adapter.get_linear_layouts(files, model_config, mapping)
        return adapter, GGUFLoadPlan(files, mapping, tuple(sorted(unquantized)), layouts)

    def _iter_weights(self, adapter, plan, model_config):
        yield from adapter.iter_weights(
            plan.name_map, model_config.hf_config.get_text_config(), model_config.dtype
        )
        if plan.files.mm_proj is not None:
            yield from _vision_weights(plan.files.mm_proj, model_config)
