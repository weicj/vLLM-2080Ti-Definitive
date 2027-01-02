#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone checks for the opt-in DFlash prep seq_lens prefetch.

Run from the repository root in the built vLLM environment:

    python3 tests/standalone_tests/test_dflash_prep_seq_lens.py

The checks cover the default-off fallback, mode 1 prefetched reuse, mode 2
verification (matching and mismatching values), pointer/shape fallback, cache
clearing, lazily resolved values and invalid environment values. They run on CPU torch and do not
require a GPU.
"""

from __future__ import annotations

import os
import subprocess
import sys

ENV_VAR = "VLLM_DFLASH_PREP_SEQ_LENS"


def _run_child(
    mode: str | None, *, expect_error: str | None = None
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    if mode is None:
        env.pop(ENV_VAR, None)
    else:
        env[ENV_VAR] = mode
    proc = subprocess.run(
        [sys.executable, __file__, "--child", mode or "default"],
        env=env,
        text=True,
        capture_output=True,
    )
    if expect_error is not None:
        assert proc.returncode != 0, (
            f"expected failure for {ENV_VAR}={mode!r}, got rc=0: {proc.stdout}"
        )
        assert expect_error in proc.stderr, (proc.stderr, proc.stdout)
    else:
        assert proc.returncode == 0, (
            f"child failed for {ENV_VAR}={mode!r}:\n{proc.stdout}\n{proc.stderr}"
        )
    return proc


def _check_child(expected_mode: int) -> None:
    import torch

    from vllm import envs
    from vllm.v1.attention.backends import flashinfer as fi

    assert envs.VLLM_DFLASH_PREP_SEQ_LENS == expected_mode
    assert fi.DFLASH_PREP_SEQ_LENS == expected_mode

    seq_lens = torch.tensor([5, 7, 11], dtype=torch.int32)
    prefetched = torch.tensor([5, 7, 11], dtype=torch.int32)

    fi.clear_dflash_seq_lens()
    assert torch.equal(fi._dflash_seq_lens(seq_lens), seq_lens)

    fi.set_dflash_seq_lens(seq_lens.data_ptr(), prefetched)
    if expected_mode == 0:
        assert torch.equal(fi._dflash_seq_lens(seq_lens), seq_lens)
        return

    assert torch.equal(fi._dflash_seq_lens(seq_lens), prefetched)

    # Wrong values are returned in mode 1 (reuse) but rejected in mode 2.
    bad = torch.tensor([5, 7, 12], dtype=torch.int32)
    fi.set_dflash_seq_lens(seq_lens.data_ptr(), bad)
    if expected_mode == 1:
        assert torch.equal(fi._dflash_seq_lens(seq_lens), bad)
    else:
        try:
            fi._dflash_seq_lens(seq_lens)
        except RuntimeError as exc:
            message = str(exc)
            assert "verify failed" in message
            assert "prefetched=[5, 7, 12]" in message
            assert "actual=[5, 7, 11]" in message
        else:
            raise AssertionError("mode 2 did not reject mismatched prefetched values")

        # A different pointer or a shorter cached shape falls back to the GPU read.
        other = torch.tensor([1, 2, 3], dtype=torch.int32)
        assert torch.equal(fi._dflash_seq_lens(other), other)
        short = torch.tensor([5, 7], dtype=torch.int32)
        fi.set_dflash_seq_lens(seq_lens.data_ptr(), short)
        assert torch.equal(fi._dflash_seq_lens(seq_lens), seq_lens)

    # A callable is resolved on first use only, and only once.
    calls = []
    fi.set_dflash_seq_lens(
        seq_lens.data_ptr(), lambda: calls.append(1) or prefetched
    )
    assert not calls
    assert torch.equal(fi._dflash_seq_lens(seq_lens), prefetched)
    assert torch.equal(fi._dflash_seq_lens(seq_lens), prefetched)
    assert len(calls) == 1

    fi.clear_dflash_seq_lens()
    assert torch.equal(fi._dflash_seq_lens(seq_lens), seq_lens)


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "--child":
        mode_arg = sys.argv[2]
        expected = 0 if mode_arg == "default" else int(mode_arg)
        _check_child(expected)
        return

    _run_child(None)
    _run_child("1")
    _run_child("2")
    _run_child("3", expect_error="VLLM_DFLASH_PREP_SEQ_LENS must be 0, 1, or 2")
    print("DFlash prep seq_lens standalone checks passed (modes default/0, 1, 2)")


if __name__ == "__main__":
    main()
