#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression test for the SM75 Marlin FP8 channel/block load crash.

Marlin reads ``layer.orig_dtype`` when preparing FP8 weights. Check that
both ModelOpt schemes register it along with the weights and scales, and
that removing the assignment reproduces the missing attribute on CPU.

Usage:  python tests/standalone_tests/test_modelopt_fp8_orig_dtype.py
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


def _check_fixed_layer(layer, scale_shape):
    assert hasattr(layer, "orig_dtype"), (
        "FP8 weight creation must set layer.orig_dtype"
    )
    assert layer.orig_dtype == PARAMS_DTYPE
    weight = layer.get_parameter("weight")
    weight_scale = layer.get_parameter("weight_scale")
    assert weight.shape == (OUT, IN)
    assert weight.dtype == torch.float8_e4m3fn
    assert weight_scale.shape == scale_shape
    assert weight_scale.dtype == torch.float32


def _unfixed_create_weights(mo, scheme):
    """Return create_weights with the orig_dtype line removed from the source."""
    source = textwrap.dedent(inspect.getsource(scheme.create_weights))
    fix_line = "    layer.orig_dtype = shapes.params_dtype\n"
    assert source.count(fix_line) == 1, "expected exactly one orig_dtype line"
    namespace = dict(vars(mo))
    exec(compile(source.replace(fix_line, ""), "<unfixed>", "exec"), namespace)
    return namespace["create_weights"]


def main() -> int:
    from vllm.model_executor.layers.quantization import modelopt as mo

    saved_tp = _install_fake_tp()
    try:
        for scheme, scale_shape in (
            (mo.KFp8StaticChannel, (OUT,)),
            (mo.KFp8Block128, ((OUT + 127) // 128, 1, IN // 128, 1)),
        ):
            layer = _Layer()
            _create_weights(scheme(), layer)
            _check_fixed_layer(layer, scale_shape)
            print(f"{scheme.__name__}: orig_dtype and parameter checks passed")

            unfixed = type(
                "UnfixedScheme",
                (mo.QuantKeyScheme,),
                {"create_weights": _unfixed_create_weights(mo, scheme)},
            )
            broken = _Layer()
            _create_weights(unfixed(), broken)
            try:
                broken.weight_scale.to(broken.orig_dtype)
            except AttributeError:
                print(f"{scheme.__name__}: missing orig_dtype reproduced")
            else:
                raise AssertionError(f"{scheme.__name__}: expected AttributeError")
        return 0
    finally:
        from vllm.distributed import parallel_state as ps

        ps._TP = saved_tp


def test_modelopt_fp8_orig_dtype():
    """pytest entry point; the file also runs as a standalone script."""
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
