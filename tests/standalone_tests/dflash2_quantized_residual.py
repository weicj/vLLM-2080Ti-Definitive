# SPDX-License-Identifier: Apache-2.0
"""Check that a quantized DFlash2 draft survives residuals beyond the FP16 range."""

import torch
from vllm.model_executor.models.qwen3_dflash2 import (
    WideResidualNorm,
    dflash2_grouped_conv,
)

HIDDEN_SIZE = 6656
GROUP_SIZE = 16
BLOCK_SIZE = 8
TAPS = 2


def reference(state, weight, eps):
    scale = torch.rsqrt(state.square().mean(dim=-1, keepdim=True) + eps)
    return state * scale * weight.float()


def check_norm(norm, peak):
    """`peak` is the largest value of the sum of the hidden state and the residual."""
    torch.manual_seed(0)
    hidden = torch.randn(BLOCK_SIZE, HIDDEN_SIZE, device="cuda") * 100
    residual = torch.randn_like(hidden) * 100
    hidden[:, 7], residual[:, 7] = peak * 0.75, peak * 0.25
    output, state = norm(hidden, residual)
    expected = hidden + residual
    assert output.dtype == torch.float16 and state.dtype == torch.float32
    assert output.isfinite().all() and state.isfinite().all()
    # The state is rounded to BF16, as in training.
    torch.testing.assert_close(state, expected, rtol=2**-8, atol=1e-3)
    torch.testing.assert_close(
        output.float(),
        reference(expected, norm.weight, norm.variance_epsilon),
        rtol=2**-6,
        atol=1e-2,
    )


def check_convolution(norm):
    """A convolution that overflows FP16 stays finite through the final norm."""
    hidden = torch.full(
        (BLOCK_SIZE, HIDDEN_SIZE), 1500.0, device="cuda", dtype=torch.float16
    )
    base = torch.full(
        (TAPS, HIDDEN_SIZE), 32.0, device="cuda", dtype=torch.float16
    )
    delta = torch.zeros(
        BLOCK_SIZE, TAPS, HIDDEN_SIZE // GROUP_SIZE, device="cuda", dtype=torch.float16
    )
    residual = torch.ones(BLOCK_SIZE, HIDDEN_SIZE, device="cuda")
    narrow = dflash2_grouped_conv(hidden, delta, base, BLOCK_SIZE, GROUP_SIZE, False)
    wide = dflash2_grouped_conv(hidden, delta, base, BLOCK_SIZE, GROUP_SIZE, True)
    assert narrow.isinf().any(), "the input no longer reproduces the overflow"
    assert wide.max().item() == 96000.0
    output, _ = norm(wide, residual)
    assert output.isfinite().all()


if __name__ == "__main__":
    assert torch.cuda.get_device_capability() == (7, 5)
    norm = WideResidualNorm(HIDDEN_SIZE, 1e-5, torch.float16).cuda()
    for peak in (100.0, 60000.0, 93586.0, 1e6):
        check_norm(norm, peak)
    check_convolution(norm)
    print("Quantized DFlash2 residual: OK")
