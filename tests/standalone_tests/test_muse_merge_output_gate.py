#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bit-exactness of the merged q/k/v + output gate W4A8 call. Needs one GPU.

Run in the built vLLM environment:

    python3 tests/standalone_tests/test_muse_merge_output_gate.py
"""

from types import SimpleNamespace

import torch
from vllm_sm75_muse import w4a8

import vllm.model_executor.models.muse_glimmer as muse_glimmer
from vllm.model_executor.models.muse_glimmer import MuseGlimmerAttention

DEV = torch.device("cuda")
K, Q, KV = 6656, 2048, 128


def make_layer(rows: int) -> SimpleNamespace:
    packed = torch.randint(0, 256, (rows, K // 2), dtype=torch.uint8, device=DEV)
    scales = (torch.rand(rows, K // 256, device=DEV) * 0.01 + 0.001).half()
    offsets = (-torch.rand(rows, K // 256, device=DEV) * 15).half()
    npad = w4a8.padded_n(rows)
    codes = torch.empty(K // 64 * npad * 32, dtype=torch.uint8, device=DEV)
    params = torch.empty(K // 256 * npad, dtype=torch.int32, device=DEV)
    stream = torch.cuda.current_stream(DEV).cuda_stream
    w4a8.repack_weights(packed, scales, offsets, codes, params, rows, npad, K, stream)
    return SimpleNamespace(
        quant_method=SimpleNamespace(uses_custom_w4a8=True),
        _w4a8_codes=codes,
        _w4a8_params=params,
        _w4a8_n=rows,
        _w4a8_npad=npad,
        _w4a8_k=K,
    )


def run(layer, act, m: int) -> torch.Tensor:
    out = torch.empty((m, layer._w4a8_n), dtype=torch.float16, device=DEV)
    stream = torch.cuda.current_stream(DEV).cuda_stream
    w4a8.gemm(
        layer._w4a8_codes, layer._w4a8_params, *act, out,
        m, layer._w4a8_n, K, layer._w4a8_npad, stream,
    )
    return out


def main() -> None:
    torch.manual_seed(0)
    attn = SimpleNamespace(q_size=Q, kv_size=KV)
    merge = MuseGlimmerAttention._merge_output_gate
    attn.qkv_proj, attn.output_gate_proj = make_layer(Q + 2 * KV), make_layer(Q)
    muse_glimmer._MUSE_W4A8_MERGE_OUTPUT_GATE = False
    assert not merge(attn) and attn.qkv_proj._w4a8_n == Q + 2 * KV
    muse_glimmer._MUSE_W4A8_MERGE_OUTPUT_GATE = True
    for _ in range(2):  # the second pass stands for reloaded weights
        attn.qkv_proj, attn.output_gate_proj = make_layer(Q + 2 * KV), make_layer(Q)
        before = SimpleNamespace(**vars(attn.qkv_proj)), SimpleNamespace(
            **vars(attn.output_gate_proj)
        )
        assert merge(attn) and merge(attn)
        assert attn.qkv_proj._w4a8_n == 2 * (Q + KV)
        assert attn.output_gate_proj._w4a8_n == 0
        assert attn.output_gate_proj._w4a8_npad == 0
        assert attn.output_gate_proj._w4a8_codes.numel() == 0
        stream = torch.cuda.current_stream(DEV).cuda_stream
        for m in (1, 2, 7, 8, 9, 16, 24, 32, 33, 64, 65, 128, 129, 500, 1024, 2048):
            x = torch.randn(m, K, device=DEV).half()
            act = w4a8.get_workspace(x, m, K)
            w4a8.quantize_activations(x, *act, m, K, stream)
            want = torch.cat([run(layer, act, m) for layer in before], dim=1)
            got = run(attn.qkv_proj, act, m)
            assert torch.equal(got.view(torch.int16), want.view(torch.int16)), m

    attn.qkv_proj, attn.output_gate_proj = make_layer(Q + 2 * KV), make_layer(Q)
    attn.output_gate_proj.quant_method.uses_custom_w4a8 = False
    assert not merge(attn) and attn.qkv_proj._w4a8_n == Q + 2 * KV
    print("Muse merged output gate checks passed")


if __name__ == "__main__":
    main()
