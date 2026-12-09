#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression test for the SM75 Marlin FP8 per-channel load crash.

KFp8StaticTensor.create_weights() sets ``layer.orig_dtype``; KFp8StaticChannel
did not, so the downstream Marlin FP8 path raised AttributeError while loading
any FP8 per-channel layer: prepare_fp8_layer_for_marlin() casts the
per-channel scales with ``layer.weight_scale.to(layer.orig_dtype)``. On SM75
(Turing) Marlin is the only usable FP8 kernel path, so the model failed to
start with no configuration workaround.

The test is CPU-only and needs no model download:
  1. run KFp8StaticChannel.create_weights against a minimal layer and assert
     orig_dtype plus the registered weight/weight_scale parameters;
  2. re-run the same scenario against the installed source with the
     orig_dtype line removed and assert the AttributeError reproduces, so the
     test cannot pass vacuously.

Usage:  python tests/standalone_tests/test_modelopt_fp8_channel_orig_dtype.py
"""
import inspect
import sys
import textwrap

import torch
import torch.nn as nn

OUT = 64
IN = 128
PARAMS_DTYPE = torch.float16


def _dummy_weight_loader(param, *args, **kwargs):
    pass


class _FakeTPGroup:
    """Minimal stand-in for a TP=1 GroupCoordinator (rank 0, world size 1)."""

    rank_in_group = 0
    world_size = 1


def _install_fake_tp():
    """Install a TP=1 stand-in for the process group.

    create_weights -> register_params -> Parameter.__init__ reads the TP rank
    and world size from the tensor-parallel group, which a bare CPU-only
    script never initializes (AssertionError: tensor model parallel group is
    not initialized). The stand-in lets the real code path run end to end;
    the orig_dtype logic under test is untouched. Returns the previous value
    so the caller can restore it.
    """
    from vllm.distributed import parallel_state as ps

    saved = ps._TP
    ps._TP = _FakeTPGroup()
    return saved


def _create_weights(scheme, layer):
    from vllm.model_executor.layers.quantization import modelopt as mo
    from vllm.model_executor.layers.quantization.modelopt import Shapes

    shapes = Shapes(
        output_partition_sizes=[OUT],
        input_size_per_partition=IN,
        params_dtype=PARAMS_DTYPE,
    )
    scheme.create_weights(layer, mo.WEIGHT, None, shapes, _dummy_weight_loader)


class _Layer(nn.Module):
    """Minimal stand-in for a MergedColumnParallelLinear-style layer."""


def _check_fixed_layer(layer):
    assert hasattr(layer, "orig_dtype"), (
        "KFp8StaticChannel.create_weights must set layer.orig_dtype"
    )
    assert layer.orig_dtype == PARAMS_DTYPE
    weight = layer.get_parameter("weight")
    weight_scale = layer.get_parameter("weight_scale")
    assert weight.shape == (OUT, IN)
    assert weight.dtype == torch.float8_e4m3fn
    assert weight_scale.shape == (OUT,)
    assert weight_scale.dtype == torch.float32


def _unfixed_create_weights(mo):
    """Return create_weights with the orig_dtype line removed from the source."""
    source = textwrap.dedent(inspect.getsource(mo.KFp8StaticChannel.create_weights))
    fix_line = "    layer.orig_dtype = shapes.params_dtype\n"
    assert source.count(fix_line) == 1, "expected exactly one orig_dtype line"
    namespace = dict(vars(mo))
    exec(compile(source.replace(fix_line, ""), "<unfixed>", "exec"), namespace)
    return namespace["create_weights"]


def main() -> int:
    from vllm.model_executor.layers.quantization import modelopt as mo

    saved_tp = _install_fake_tp()
    try:
        # 1. The installed scheme must set orig_dtype and register both parameters.
        layer = _Layer()
        _create_weights(mo.KFp8StaticChannel(), layer)
        _check_fixed_layer(layer)
        print("fixed:   orig_dtype set, weight/weight_scale registered  [PASS]")

        # 2. Without the fix the layer has no orig_dtype, and the Marlin-style
        #    scale cast below raises AttributeError exactly like the load crash.
        unfixed = type(
            "UnfixedKFp8StaticChannel",
            (mo.QuantKeyScheme,),
            {"create_weights": _unfixed_create_weights(mo)},
        )
        broken = _Layer()
        _create_weights(unfixed(), broken)
        try:
            broken.weight_scale.to(broken.orig_dtype)  # what Marlin does
        except AttributeError:
            print("unfixed: AttributeError on orig_dtype reproduced  [PASS]")
            return 0
        print("unfixed: expected AttributeError did not reproduce  [FAIL]")
        return 1
    finally:
        from vllm.distributed import parallel_state as ps

        ps._TP = saved_tp


def test_modelopt_fp8_channel_orig_dtype():
    """pytest entry point; the file also runs as a standalone script."""
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
