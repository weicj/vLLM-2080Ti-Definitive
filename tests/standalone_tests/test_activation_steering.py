# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone checks for general per-request activation steering.

Run from the repository root in the built vLLM environment:

    python3 tests/standalone_tests/test_activation_steering.py

The checks cover vector loading (NPY/GGUF), per-request `vllm_xargs` parsing,
the residual projection formula, multi-stream (Qwen4 HyperConnection) steering,
per-token buffer expansion, and prefix-cache key isolation. They run on CPU
torch and do not require a GPU.
"""

from __future__ import annotations

import json
import importlib.util
import os
import struct
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from vllm import envs
from vllm.activation_steering import (
    ActivationSteeringRegistry,
    activation_steering_capture_enabled,
    activation_steering_enabled,
    capture_activation_steering_residual,
    get_activation_steering,
    parse_activation_steering_xargs,
    prepare_activation_steering_buffers,
    reset_activation_steering,
    shard_activation_steering_state,
    validate_activation_steering_model,
)


def _write_vectors(tmpdir: Path) -> Path:
    # Layer 0 and 1 unit directions, plus a 1-D broadcast vector.
    np.save(tmpdir / "layered.npy", np.array([[3.0, 4.0], [0.0, 2.0]]))
    np.save(tmpdir / "all.npy", np.array([1.0, 0.0]))
    config = {
        "refusal": "layered.npy",
        "broadcast": "all.npy",
    }
    path = tmpdir / "vectors.json"
    path.write_text(json.dumps(config))
    return path


def _check_registry_and_parsing(tmpdir: Path) -> None:
    config_path = _write_vectors(tmpdir)
    envs.VLLM_ACTIVATION_STEERING_VECTORS = str(config_path)
    reset_activation_steering()

    assert activation_steering_enabled()
    registry = get_activation_steering()
    assert registry is not None
    assert registry.names == ["refusal", "broadcast"]
    assert registry.hidden_size == 2
    assert registry.vector_id("refusal") == 1

    req = parse_activation_steering_xargs(
        {"activation_steering": "refusal", "activation_steering_scale": 1.5}
    )
    assert req is not None
    assert req.vector == "refusal" and req.scale == 1.5
    assert req.fingerprint == "refusal:1.5"

    from vllm.v1.core.kv_cache_utils import generate_block_hash_extra_keys

    request = SimpleNamespace(
        lora_request=None, mm_features=[], cache_salt=None, prompt_embeds=None
    )
    keys = []
    for args in (
        {},
        {"activation_steering": "refusal", "activation_steering_scale": 0},
        {"activation_steering": "refusal"},
        {"activation_steering": "refusal", "activation_steering_scale": 1.5},
        {"activation_steering": "broadcast"},
    ):
        request.activation_steering = parse_activation_steering_xargs(args)
        extra, _ = generate_block_hash_extra_keys(request, 0, 16, 0)
        keys.append(extra)
    assert keys[0] == keys[1]
    assert len(set(keys[1:])) == 4

    # Default scale is 1.0; scale 0 and absent name are disabled.
    assert parse_activation_steering_xargs(
        {"activation_steering": "refusal"}
    ).scale == 1.0
    assert parse_activation_steering_xargs(
        {"activation_steering": "refusal", "activation_steering_scale": 0}
    ) is None
    assert parse_activation_steering_xargs(
        {"activation_steering_scale": 0}
    ) is None
    assert parse_activation_steering_xargs(None) is None
    assert parse_activation_steering_xargs({"other": "value"}) is None

    for bad in (
        {"activation_steering": "missing"},
        {"activation_steering_scale": 1.0},
        {"activation_steering": 123},
        {"activation_steering": ""},
        {"activation_steering": "refusal", "activation_steering_scale": True},
        {"activation_steering": "refusal", "activation_steering_scale": float("nan")},
    ):
        try:
            parse_activation_steering_xargs(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected validation error for {bad!r}")

    # A 1-D .npy vector broadcasts to every decoder layer.
    all_data = registry.vectors["broadcast"]
    assert all_data.vector_for_layer(0) is not None
    assert all_data.vector_for_layer(17) is not None

    # GGUF control-vector directions load when the gguf package is present.
    try:
        import gguf
    except ImportError:
        print("gguf package unavailable; skipping GGUF loader check")
    else:
        gguf_path = tmpdir / "control.gguf"
        writer = gguf.GGUFWriter(str(gguf_path), "control-vector")
        writer.add_tensor(
            "direction.1", np.array([3.0, 4.0], dtype=np.float32)
        )
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        gguf_registry = ActivationSteeringRegistry(
            {"gguf": str(gguf_path)}
        )
        vector = gguf_registry.vectors["gguf"].vector_for_layer(1)
        assert vector is not None and np.allclose(vector, [0.6, 0.8])
        assert gguf_registry.vectors["gguf"].vector_for_layer(0) is None

    # The JSON-file path is resolved relative to the JSON file.
    (tmpdir / "inline.json").write_text(json.dumps({"one": "layered.npy"}))
    envs.VLLM_ACTIVATION_STEERING_VECTORS = str(tmpdir / "inline.json")
    reset_activation_steering()
    assert get_activation_steering() is not None

    # Single-file shorthand registers as "default".
    envs.VLLM_ACTIVATION_STEERING_VECTORS = str(tmpdir / "layered.npy")
    reset_activation_steering()
    shorthand = get_activation_steering()
    assert shorthand is not None and shorthand.names == ["default"]

    envs.VLLM_ACTIVATION_STEERING_VECTORS = ""
    reset_activation_steering()
    assert not activation_steering_enabled()


def _check_projection_math(tmpdir: Path) -> None:
    config_path = tmpdir / "math.json"
    np.save(tmpdir / "math.npy", np.array([[1.0, 0.0, 0.0, 0.0]]))
    config_path.write_text(json.dumps({"x": "math.npy"}))
    envs.VLLM_ACTIVATION_STEERING_VECTORS = str(config_path)
    reset_activation_steering()
    registry = get_activation_steering()
    assert registry is not None

    hidden = torch.tensor(
        [[2.0, 1.0, 0.5, -1.0], [3.0, -2.0, 0.0, 4.0]], dtype=torch.float32
    )
    scale = torch.tensor([1.0, 0.0], dtype=torch.float32)
    ids = torch.tensor([1, 1], dtype=torch.int32)
    out = registry.apply(hidden, 0, scale, ids)
    # First token ablates the x component (scale 1); second is left untouched.
    expected = torch.tensor(
        [[0.0, 1.0, 0.5, -1.0], [3.0, -2.0, 0.0, 4.0]], dtype=torch.float32
    )
    assert torch.allclose(out, expected)

    # layer_idx without a configured direction is a no-op.
    assert torch.equal(registry.apply(hidden, 1, scale, ids), hidden)

    # Qwen4 HyperConnection: every stream is projected independently.
    multi = torch.tensor(
        [[2.0, 1.0, 0.5, -1.0, 3.0, 2.0, 0.0, 1.0]], dtype=torch.float32
    )
    multi_scale = torch.tensor([1.0], dtype=torch.float32)
    multi_ids = torch.tensor([1], dtype=torch.int32)
    out_multi = registry.apply(
        multi, 0, multi_scale, multi_ids, num_streams=2
    )
    expected_multi = torch.tensor(
        [[0.0, 1.0, 0.5, -1.0, 0.0, 2.0, 0.0, 1.0]], dtype=torch.float32
    )
    assert torch.allclose(out_multi, expected_multi)

    # NemoChonk wide residual: prefill shape [tokens, 3 * hidden].
    wide = torch.tensor(
        [
            [2.0, 1.0, 0.5, -1.0, 3.0, 2.0, 0.0, 1.0, -4.0, 0.5, 1.0, 2.0]
        ],
        dtype=torch.float32,
    )
    out_wide = registry.apply(
        wide, 0, multi_scale, multi_ids, num_streams=3
    )
    expected_wide = torch.tensor(
        [[0.0, 1.0, 0.5, -1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 0.5, 1.0, 2.0]],
        dtype=torch.float32,
    )
    assert torch.allclose(out_wide, expected_wide)

    envs.VLLM_ACTIVATION_STEERING_VECTORS = ""
    reset_activation_steering()


def _check_validation_and_sharding() -> None:
    class MistralLarge5Model(torch.nn.Module):
        pass

    class UnsupportedModel(torch.nn.Module):
        pass

    envs.VLLM_ACTIVATION_STEERING_VECTORS = "placeholder.npy"
    try:
        try:
            nemo_build = (
                importlib.util.find_spec(
                    "vllm.models.mistral.mistral_large5.nvidia.model"
                )
                is not None
            )
        except ModuleNotFoundError:
            nemo_build = False
        if nemo_build:
            validate_activation_steering_model(MistralLarge5Model())
        try:
            validate_activation_steering_model(UnsupportedModel())
        except ValueError:
            pass
        else:
            raise AssertionError("Expected unsupported model to be rejected")
    finally:
        envs.VLLM_ACTIVATION_STEERING_VECTORS = ""
        reset_activation_steering()

    scale = torch.tensor([1.0, 2.0, 3.0, 4.0])
    ids = torch.tensor([1, 1, 2, 1], dtype=torch.int32)
    # 3 tokens with TP=2 pads to 4 tokens, then rank 1 takes [3, pad].
    sharded = shard_activation_steering_state((scale, ids), 3, 2, 1)
    assert torch.equal(sharded[0], torch.tensor([3.0, 0.0]))
    assert torch.equal(sharded[1], torch.tensor([2, 0], dtype=torch.int32))


def _check_token_expansion(tmpdir: Path) -> None:
    config_path = tmpdir / "expand.json"
    np.save(tmpdir / "expand.npy", np.array([[1.0, 0.0]]))
    config_path.write_text(json.dumps({"x": "expand.npy"}))
    envs.VLLM_ACTIVATION_STEERING_VECTORS = str(config_path)
    reset_activation_steering()

    req_states = SimpleNamespace(
        activation_steering_scale_np=np.array(
            [0.0, 2.0, 0.5, 0.0, 1.0, 3.0, 0.0, 0.0], dtype=np.float32
        ),
        activation_steering_vector_id_np=np.array(
            [0, 1, 1, 0, 1, 1, 0, 0], dtype=np.int32
        ),
        activation_steering_scale=torch.zeros(8, dtype=torch.float32),
        activation_steering_vector_id=torch.zeros(8, dtype=torch.int32),
    )
    input_buffers = SimpleNamespace(
        activation_steering_scale=torch.zeros(6, dtype=torch.float32),
        activation_steering_vector_ids=torch.zeros(6, dtype=torch.int32),
    )
    input_batch = SimpleNamespace(
        is_dummy=False,
        num_tokens_after_padding=6,
        num_reqs=3,
        # Request 0: tokens [0,2), request 1: [2,3), request 2: [3,4);
        # tokens 4 and 5 are CUDA-graph padding.
        query_start_loc=torch.tensor([0, 2, 3, 4], dtype=torch.int32),
        idx_mapping=torch.tensor([5, 2, 0], dtype=torch.int64),
    )
    prepare_activation_steering_buffers(input_batch, req_states, input_buffers)
    assert torch.allclose(
        input_buffers.activation_steering_scale,
        torch.tensor([3.0, 3.0, 0.5, 0.0, 0.0, 0.0]),
    )
    assert torch.equal(
        input_buffers.activation_steering_vector_ids,
        torch.tensor([1, 1, 1, 0, 0, 0], dtype=torch.int32),
    )

    # Dummy/capture batches always clear steering even if request slots are hot.
    input_batch.is_dummy = True
    input_buffers.activation_steering_scale.fill_(7.0)
    input_buffers.activation_steering_vector_ids.fill_(3)
    prepare_activation_steering_buffers(input_batch, req_states, input_buffers)
    assert torch.count_nonzero(input_buffers.activation_steering_scale) == 0
    assert torch.count_nonzero(input_buffers.activation_steering_vector_ids) == 0

    envs.VLLM_ACTIVATION_STEERING_VECTORS = ""
    reset_activation_steering()


def _check_capture_records(tmpdir: Path) -> None:
    import vllm.distributed as vllm_distributed

    old_env = os.environ.get("VLLM_ACTIVATION_STEERING_CAPTURE")
    old_tp = vllm_distributed.get_tensor_model_parallel_rank
    old_pp = vllm_distributed.get_pipeline_model_parallel_rank
    prefix = tmpdir / "capture"
    try:
        os.environ["VLLM_ACTIVATION_STEERING_CAPTURE"] = str(prefix)
        assert activation_steering_capture_enabled()
        vllm_distributed.get_tensor_model_parallel_rank = lambda: 0
        vllm_distributed.get_pipeline_model_parallel_rank = lambda: 1
        hidden_states = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                [9.0, 9.0, 9.0, 9.0, 9.0, 9.0],
                [9.0, 9.0, 9.0, 9.0, 9.0, 9.0],
            ]
        )
        pending = torch.tensor(
            [[0.0, 0.0, 0.0], [10.0, 20.0, 30.0], [9.0, 9.0, 9.0], [9.0, 9.0, 9.0]]
        )
        # The engine's per-token buffers cover max_num_tokens, longer than the
        # current batch; trailing active slots belong to other tokens/requests.
        state = (
            torch.tensor([0.0, 1.0, 0.0, 0.0, 1.0, 1.0]),
            torch.tensor([0, 1, 0, 0, 1, 1], dtype=torch.int32),
        )
        capture_activation_steering_residual(
            7,
            state,
            hidden_states,
            num_streams=2,
            extra=pending,
        )
        disabled = (
            torch.tensor([0.0, 0.0, 0.0, 0.0]),
            torch.tensor([0, 1, 0, 0], dtype=torch.int32),
        )
        capture_activation_steering_residual(
            7, disabled, hidden_states, num_streams=2, extra=pending
        )
        payload = (tmpdir / "capture.pp1").read_bytes()
        assert len(payload) == 12 + 3 * 4
        layer, num_tokens, hidden = struct.unpack_from("<iii", payload)
        assert (layer, num_tokens, hidden) == (7, 4, 3)
        row = np.frombuffer(payload, dtype="<f4", offset=12)
        assert np.allclose(row, [12.5, 23.5, 34.5])
    finally:
        if old_env is None:
            os.environ.pop("VLLM_ACTIVATION_STEERING_CAPTURE", None)
        else:
            os.environ["VLLM_ACTIVATION_STEERING_CAPTURE"] = old_env
        vllm_distributed.get_tensor_model_parallel_rank = old_tp
        vllm_distributed.get_pipeline_model_parallel_rank = old_pp


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="vllm-activation-steering-") as tmp:
        tmpdir = Path(tmp)
        vectors_dir = tmpdir / "vectors"
        vectors_dir.mkdir()
        os.chdir(tmpdir)
        _check_registry_and_parsing(vectors_dir)
        _check_projection_math(tmpdir)
        _check_validation_and_sharding()
        _check_token_expansion(tmpdir)
        _check_capture_records(tmpdir)
    print("activation steering standalone checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
