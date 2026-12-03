# SPDX-License-Identifier: Apache-2.0
"""Prepare the Flash Next checkpoint for the Docker launcher's SM75 routes."""

import argparse
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import uvloop
from vllm.entrypoints.common.cli_args import make_arg_parser, validate_parsed_serve_args
from vllm.entrypoints.common.startup import cli_env_setup
from vllm.entrypoints.launchers.api_server.entry import run_server
from vllm.utils.argparse_utils import FlexibleArgumentParser


def prepare_config(
    checkpoint: Path,
    gguf_file: Path | None,
    qsa_cpu_gib: float = 0,
    expert_cpu_gib: float = 0,
    qsa_gpu_mib: int = 0,
    expert_cache_slots: int = 0,
) -> dict:
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config", config)
    text["mtp_num_hidden_layers"] = 0
    text.pop("mtp", None)
    if gguf_file is not None:
        from vllm_gguf_plugin.gguf_flash_next import FlashNextGGUFReader

        text["gguf_qsa_cpu_gib"] = qsa_cpu_gib
        text["gguf_qsa_gpu_mib"] = qsa_gpu_mib
        text["gguf_expert_cpu_gib"] = expert_cpu_gib
        text["gguf_expert_cache_slots"] = expert_cache_slots
        text["gguf_staged_expert_decode"] = expert_cpu_gib > 0
        reader = FlashNextGGUFReader(gguf_file)
        for field_name, config_name in (
            ("qwen4exp.expert_count", "num_experts"),
            ("qwen4exp.expert_used_count", "num_experts_per_tok"),
        ):
            field = reader.get_field(field_name)
            if field is not None:
                count = field.contents()
                if not isinstance(count, int) or count <= 0:
                    raise ValueError(f"Invalid Flash Next GGUF metadata: {field_name}")
                text[config_name] = count
    else:
        layers = config.get("quantization_config", {}).get("quantized_layers", {})
        experts = [
            info for name, info in layers.items()
            if name.startswith("model.language_model.layers.")
            and name.endswith(".mlp.experts")
        ]
        if len(experts) != text.get("num_hidden_layers") or not experts or any(
            item.get("quant_algo") not in {"NVFP4", "W4A16_NVFP4"} for item in experts
        ):
            raise ValueError("Select the Qwen3.8 Flash Next NVFP4 checkpoint for this profile.")
        for item in experts:
            item["quant_algo"] = "W4A16_NVFP4"
    return config


def main() -> None:
    launcher_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    launcher_parser.add_argument("--gguf-file", type=Path)
    launcher_parser.add_argument("--gguf-mm-proj", type=Path)
    launcher_parser.add_argument("--gguf-qsa-cpu-gib", type=float, default=0)
    launcher_parser.add_argument("--gguf-expert-cpu-gib", type=float, default=0)
    launcher_parser.add_argument("--gguf-qsa-gpu-mib", type=int, default=0)
    launcher_parser.add_argument("--gguf-expert-cache-slots", type=int, default=0)
    gguf, argv = launcher_parser.parse_known_args()
    budgets = (gguf.gguf_qsa_cpu_gib, gguf.gguf_expert_cpu_gib)
    if any(not math.isfinite(budget) or budget < 0 for budget in budgets):
        launcher_parser.error("GGUF RAM budgets must be finite nonnegative GiB values per GPU")
    if any(budgets) and gguf.gguf_file is None:
        launcher_parser.error("GGUF RAM budgets require --gguf-file")
    if gguf.gguf_qsa_gpu_mib < 0 or gguf.gguf_qsa_gpu_mib % 2:
        launcher_parser.error("GGUF QSA GPU budget must be a nonnegative even MiB value")
    if gguf.gguf_qsa_gpu_mib and not gguf.gguf_qsa_cpu_gib:
        launcher_parser.error("GGUF QSA GPU spillover requires a positive QSA RAM budget")
    if not 0 <= gguf.gguf_expert_cache_slots <= 512:
        launcher_parser.error("GGUF expert cache slots must be from 0 to 512")
    if gguf.gguf_expert_cache_slots and not gguf.gguf_expert_cpu_gib:
        launcher_parser.error("GGUF expert caching requires a positive expert RAM budget")
    if gguf.gguf_qsa_cpu_gib:
        os.environ["VLLM_QWEN_AUDIT_COMPACT_KV"] = "0"

    cli_env_setup()
    parser = make_arg_parser(FlexibleArgumentParser())
    args = parser.parse_args(argv)
    checkpoint = Path(args.model).resolve(strict=True)
    config = prepare_config(
        checkpoint, gguf.gguf_file, *budgets, gguf.gguf_qsa_gpu_mib,
        gguf.gguf_expert_cache_slots,
    )

    with TemporaryDirectory(prefix="qwen-flash-next-") as directory:
        model = Path(directory)
        for path in checkpoint.iterdir():
            if path.name != "config.json" and path.is_file():
                (model / path.name).symlink_to(path)
        (model / "config.json").write_text(json.dumps(config), encoding="utf-8")
        args.model = directory
        args.tokenizer = str(checkpoint)
        if gguf.gguf_file is not None:
            args.model_weights = str(gguf.gguf_file.resolve(strict=True))
            args.load_format = "qwen4exp_gguf"
            args.model_loader_extra_config = {
                "mm_proj": str(gguf.gguf_mm_proj.resolve(strict=True))
            }
        validate_parsed_serve_args(args)
        uvloop.run(run_server(args))


if __name__ == "__main__":
    main()
