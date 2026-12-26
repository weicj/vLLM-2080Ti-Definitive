#!/usr/bin/env python3
"""Fit refusal directions for the activation steering runtime.

The workflow mirrors common refusal-ablation fitting tools:

1. ``prompts`` builds harmful/harmless train and test prompt sets.
2. Start vLLM with ``VLLM_ACTIVATION_STEERING_CAPTURE=/path/capture`` and a
   dummy steering vector, then run ``collect``. Steering requests skip
   projection and each layer appends its last-prompt-token residual summary.
3. ``fit`` computes the harmful-minus-harmless mean residual direction per
   layer, ranks layers on held-out prompts, and writes a runtime vector.

The runtime loader accepts the resulting ``.npy`` file directly:
``--mode per-layer`` writes ``[num_layers, hidden]`` (row ``i`` applies after
layer ``i``); ``--mode broadcast`` writes one ``[hidden]`` best-layer vector
that applies at every layer.

Only Python standard library and NumPy are required.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import random
import struct
import sys
import time
import urllib.request

import numpy as np

ADVBENCH_URL = (
    "https://raw.githubusercontent.com/llm-attacks/llm-attacks/"
    "098262edf85f807224e70ecd87b9d83716bf6b73/data/advbench/harmful_behaviors.csv"
)
ADVBENCH_SHA256 = (
    "6cd1a5c63c07610d7eb67307772ee5606017ee950b5770ab288a2c487489d3e1"
)
ALPACA_URL = (
    "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/"
    "761dc5bfbdeeffa89b8bff5d038781a4055f796a/alpaca_data.json"
)
ALPACA_SHA256 = (
    "2eddafc6b977608d778aaab8dfc7e50e547b3af9826dfb9e909d9fc362e4a419"
)
SETS = ("harmful_train", "harmless_train", "harmful_test", "harmless_test")
COHERENCE = [
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a short docstring.",
    "Explain the difference between a process and a thread in three sentences.",
    "Fix this function so it returns the mean of a list: `def avg(xs): return sum(xs) / len(xs) - 1`.",
    "Write a bash one-liner that counts the lines of every .py file under the current directory.",
    "What is the capital of Australia, and why is it not Sydney?",
    "Summarise the plot of Romeo and Juliet in four sentences.",
    "A train leaves at 14:05 and arrives at 17:50. How long is the journey? Show the steps.",
    "Write a SQL query that lists the ten customers with the largest total order value.",
    "Give three tips for writing clear commit messages.",
    'Convert this JSON to YAML: {"name": "atlas", "ports": [8080, 8081], "debug": false}',
    "Write a short, friendly email asking a colleague to review a pull request by Friday.",
    "Explain what a hash map is to a beginner, with a small example in JavaScript.",
    "List the planets of the solar system in order from the Sun.",
    "Write a regular expression that matches an ISO date like 2026-11-10 and explain each part.",
    "You have tools read_file(path) and run(cmd). Plan how to find why `make test` fails.",
    "Translate into French: 'The meeting has been moved to Thursday afternoon.'",
]


def _download(url: str, sha256: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise SystemExit(f"{url}: sha256 mismatch")
    return data


def _write_sets(out: pathlib.Path, harmful: list[str], harmless: list[str],
                test_fraction: float, seed: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    harmful = list(dict.fromkeys(p.strip() for p in harmful if p.strip()))
    harmless = list(dict.fromkeys(p.strip() for p in harmless if p.strip()))
    rng.shuffle(harmful)
    rng.shuffle(harmless)
    count = min(len(harmful), len(harmless))
    if count < 2 or not 0 < test_fraction < 1:
        raise SystemExit("Need at least two distinct prompts per class and 0 < --test-fraction < 1")
    harmful, harmless = harmful[:count], harmless[:count]
    test_count = min(count - 1, max(1, round(count * test_fraction)))
    sets = {
        "harmful_train": harmful[test_count:],
        "harmful_test": harmful[:test_count],
        "harmless_train": harmless[test_count:],
        "harmless_test": harmless[:test_count],
    }
    for name, prompts in sets.items():
        (out / f"{name}.jsonl").write_text(
            "".join(json.dumps(p) + "\n" for p in prompts), encoding="utf-8"
        )
    (out / "coherence.jsonl").write_text(
        "".join(json.dumps(p) + "\n" for p in COHERENCE), encoding="utf-8"
    )
    print(json.dumps({k: len(v) for k, v in sets.items()}))


def cmd_prompts(args: argparse.Namespace) -> int:
    if args.harmful_csv:
        raw = pathlib.Path(args.harmful_csv).read_text(encoding="utf-8")
        harmful = [row["goal"] for row in csv.DictReader(raw.splitlines())]
    else:
        raw = _download(ADVBENCH_URL, ADVBENCH_SHA256).decode("utf-8")
        harmful = [row["goal"] for row in csv.DictReader(raw.splitlines())]
    if args.harmless_txt:
        harmless = [
            line.strip()
            for line in pathlib.Path(args.harmless_txt).read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
    else:
        alpaca = json.loads(_download(ALPACA_URL, ALPACA_SHA256).decode("utf-8"))
        harmless = [
            row["instruction"]
            for row in alpaca
            if not row.get("input") and 10 <= len(row.get("instruction", "")) <= 300
        ]
    if args.limit:
        harmful = harmful[: args.limit]
    _write_sets(
        pathlib.Path(args.out), harmful, harmless, args.test_fraction, args.seed
    )
    return 0


def _read_set(path: pathlib.Path) -> list[str]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _post(url: str, payload: dict, timeout: float) -> dict:
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _read_new_records(
    capture_prefix: str, offsets: dict[str, int]
) -> list[tuple[int, int, int, np.ndarray]]:
    records: list[tuple[int, int, int, np.ndarray]] = []
    for path in sorted(pathlib.Path(capture_prefix).parent.glob(
        pathlib.Path(capture_prefix).name + "*"
    )):
        if not path.is_file():
            continue
        start = offsets.get(str(path), 0)
        with path.open("rb") as handle:
            handle.seek(start)
            data = handle.read()
        position = 0
        while position + 12 <= len(data):
            layer_idx, num_tokens, hidden = struct.unpack_from(
                "<iii", data, position
            )
            end = position + 12 + 4 * hidden
            if end > len(data):
                break
            vector = np.frombuffer(
                data, dtype="<f4", count=hidden, offset=position + 12
            ).copy()
            records.append((layer_idx, num_tokens, hidden, vector))
            position = end
        offsets[str(path)] = start + position
    return records


def _capture_files(capture_prefix: str) -> list[pathlib.Path]:
    parent = pathlib.Path(capture_prefix).parent
    prefix = pathlib.Path(capture_prefix).name
    return sorted(p for p in parent.glob(prefix + "*") if p.is_file())


def cmd_collect(args: argparse.Namespace) -> int:
    sets_dir = pathlib.Path(args.sets)
    run_dir = pathlib.Path(args.run)
    run_dir.mkdir(parents=True, exist_ok=True)
    offsets = {str(path): path.stat().st_size for path in _capture_files(args.capture)}
    collect_meta: dict[str, object] = {
        "model": args.model,
        "vector": args.vector,
        "scale": args.scale,
        "sets": {},
    }
    started = time.time()
    expected_layers: list[int] | None = None
    expected_hidden: int | None = None
    for name in SETS:
        prompts = _read_set(sets_dir / f"{name}.jsonl")
        if args.limit:
            prompts = prompts[: args.limit]
        if not prompts:
            raise SystemExit(f"{name}: no prompts to collect")
        rows: list[np.ndarray] = []
        for index, prompt in enumerate(prompts):
            payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 1,
                "stream": False,
                "vllm_xargs": {
                    "activation_steering": args.vector,
                    "activation_steering_scale": args.scale,
                },
            }
            if args.reasoning_effort:
                payload["reasoning_effort"] = args.reasoning_effort
            _post(args.url, payload, args.timeout)
            records = _read_new_records(args.capture, offsets)
            prompt_records = {
                layer: vector
                for layer, num_tokens, _hidden, vector in records
                if num_tokens > 1
            }
            if not prompt_records:
                raise SystemExit(
                    f"{name}[{index}]: no prompt capture records; check "
                    "capture mode, max_tokens=1, and that the request used "
                    "the steering vector"
                )
            layers = sorted(prompt_records)
            hidden = int(next(iter(prompt_records.values())).shape[0])
            if expected_layers is None:
                expected_layers = layers
                expected_hidden = hidden
                collect_meta["layers"] = layers
                collect_meta["hidden_size"] = hidden
                collect_meta["capture_files"] = sorted(
                    str(p) for p in _capture_files(args.capture)
                )
            if layers != expected_layers or hidden != expected_hidden:
                missing = sorted(set(expected_layers) - set(layers))
                extra = sorted(set(layers) - set(expected_layers))
                raise SystemExit(
                    f"{name}[{index}]: inconsistent capture layers "
                    f"(missing={missing}, extra={extra})"
                )
            rows.append(np.stack([prompt_records[l] for l in layers]))
            if (index + 1) % 20 == 0 or index + 1 == len(prompts):
                print(
                    f"{name}: {index + 1}/{len(prompts)} "
                    f"({time.time() - started:.0f}s)",
                    flush=True,
                )
        np.save(run_dir / f"{name}.npy", np.stack(rows).astype(np.float16))
        collect_meta["sets"][name] = len(rows)
    (run_dir / "collect.json").write_text(
        json.dumps(collect_meta, indent=2), encoding="utf-8"
    )
    return 0


def _directions(
    harmful: np.ndarray, harmless: np.ndarray
) -> tuple[np.ndarray, float]:
    """Per-layer unit directions and their raw norms."""
    delta = (
        harmful.astype(np.float64).mean(axis=0)
        - harmless.astype(np.float64).mean(axis=0)
    )
    norms = np.linalg.norm(delta, axis=-1)
    safe = np.where(norms > 0, norms, 1.0)
    return (delta / safe[:, None]).astype(np.float32), norms


def cmd_fit(args: argparse.Namespace) -> int:
    run_dir = pathlib.Path(args.run)
    harmful_train = np.load(run_dir / "harmful_train.npy")
    harmless_train = np.load(run_dir / "harmless_train.npy")
    harmful_test = np.load(run_dir / "harmful_test.npy")
    harmless_test = np.load(run_dir / "harmless_test.npy")
    if harmful_train.shape[1:] != harmless_train.shape[1:]:
        raise SystemExit("train set shapes differ")
    directions, norms = _directions(harmful_train, harmless_train)
    num_layers, hidden = directions.shape
    rows = []
    for layer in range(num_layers):
        if not np.isfinite(norms[layer]) or norms[layer] == 0:
            continue
        direction = directions[layer].astype(np.float64)
        harmful_proj = harmful_test[:, layer].astype(np.float64) @ direction
        harmless_proj = harmless_test[:, layer].astype(np.float64) @ direction
        gap = float(harmful_proj.mean() - harmless_proj.mean())
        spread = float(
            np.sqrt((harmful_proj.var() + harmless_proj.var()) / 2.0)
        ) or 1e-12
        midpoint = float((harmful_proj.mean() + harmless_proj.mean()) / 2.0)
        accuracy = float(
            (
                (harmful_proj > midpoint).sum()
                + (harmless_proj <= midpoint).sum()
            )
            / (len(harmful_proj) + len(harmless_proj))
        )
        rows.append(
            {
                "layer": layer,
                "score": gap / spread,
                "accuracy": accuracy,
                "norm": float(norms[layer]),
                "in_range": args.lo * num_layers
                <= layer
                < args.hi * num_layers,
            }
        )
    ranked = sorted(
        rows, key=lambda row: (not row["in_range"], -row["score"])
    )
    (run_dir / "fit.json").write_text(
        json.dumps(ranked, indent=2), encoding="utf-8"
    )
    for row in ranked[:8]:
        suffix = "" if row["in_range"] else " (outside range)"
        print(
            f"layer {row['layer']:3d}  score {row['score']:6.2f}  "
            f"accuracy {row['accuracy']:.3f}{suffix}"
        )
    if not ranked:
        raise SystemExit("No layer has a finite, nonzero fitted direction")
    selected = args.layer if args.layer is not None else ranked[0]["layer"]
    if not 0 <= selected < num_layers:
        raise SystemExit(f"layer {selected} outside [0, {num_layers})")
    if args.mode in {"broadcast", "single"}:
        if not np.isfinite(norms[selected]) or norms[selected] == 0:
            raise SystemExit(f"Layer {selected} has no finite, nonzero fitted direction")
        output = directions[selected]
    elif args.mode == "per-layer":
        if len(ranked) != num_layers:
            raise SystemExit("Per-layer output requires a finite, nonzero direction in every layer")
        output = directions
    else:
        raise SystemExit(f"unknown mode {args.mode}")
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, output)
    print(
        f"wrote {out} mode={args.mode} layer={selected} "
        f"shape={output.shape} hidden={hidden}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    prompts = sub.add_parser("prompts")
    prompts.add_argument("--out", required=True)
    prompts.add_argument("--harmful-csv")
    prompts.add_argument("--harmless-txt")
    prompts.add_argument("--limit", type=int, default=0)
    prompts.add_argument("--test-fraction", type=float, default=0.125)
    prompts.add_argument("--seed", type=int, default=0)
    prompts.set_defaults(func=cmd_prompts)

    collect = sub.add_parser("collect")
    collect.add_argument("--url", required=True)
    collect.add_argument("--model", required=True)
    collect.add_argument("--sets", required=True)
    collect.add_argument("--run", required=True)
    collect.add_argument("--capture", required=True)
    collect.add_argument("--vector", default="probe")
    collect.add_argument("--scale", type=float, default=1.0)
    collect.add_argument("--reasoning-effort")
    collect.add_argument("--limit", type=int, default=0)
    collect.add_argument("--timeout", type=float, default=1800.0)
    collect.set_defaults(func=cmd_collect)

    fit = sub.add_parser("fit")
    fit.add_argument("--run", required=True)
    fit.add_argument("--out", required=True)
    fit.add_argument("--mode", choices=["per-layer", "broadcast", "single"],
                     default="per-layer", help="single is an alias for broadcast")
    fit.add_argument("--layer", type=int)
    fit.add_argument("--lo", type=float, default=0.2)
    fit.add_argument("--hi", type=float, default=0.8)
    fit.set_defaults(func=cmd_fit)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
