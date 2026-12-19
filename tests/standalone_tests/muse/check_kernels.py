# SPDX-License-Identifier: Apache-2.0
# Run in the dedicated runtime with a free Turing GPU.
from types import SimpleNamespace

import torch
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    prepare_fp4_layer_for_marlin,
)
from vllm_sm75_muse import mqa
from vllm_sm75_muse.muse_embed import PackedMuseEmbedding
from vllm_sm75_muse.muse_fast import dense, norm

torch.manual_seed(2026)
torch.cuda.set_device(0)
torch.set_num_threads(1)
n, k = 256, 6656
b = torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8)
s = torch.randint(1, 64, (n, k // 16), device="cuda").to(torch.float8_e4m3fn)
g = torch.tensor([0.0002], device="cuda")
lut = torch.tensor(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device="cuda"
)
ref = (
    (
        lut[torch.stack([b & 15, b >> 4], -1).long()].reshape(n, -1, 16)
        * s.float().unsqueeze(-1)
        * g
    )
    .flatten(1)
    .half()
)
table = SimpleNamespace(weight=b, weight_scale=s, weight_scale_2=g)
ids = torch.randperm(n, device="cuda")
torch.testing.assert_close(
    PackedMuseEmbedding().embedding(table, ids), ref[ids], atol=0, rtol=0
)
layer = torch.nn.Module()
layer.params_dtype = torch.float16
layer.output_size_per_partition = n
layer.input_size_per_partition = k
for name, value in zip(["weight", "weight_scale", "weight_global_scale"], [b, s, g]):
    setattr(layer, name, torch.nn.Parameter(value, False))
prepare_fp4_layer_for_marlin(layer)
torch.testing.assert_close(dense(layer), ref, atol=0, rtol=0)
print("PASS: packed embedding and Marlin unpack")
for m in (1, 1536, 2049):
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    w = torch.randn_like(x[0])
    r = torch.randn_like(x)
    for eps, add in [(1e-8, True), (1e-5, False)]:
        ref = (
            x.float()
            * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps)
            * (w.float() + 1)
        ).half()
        if add:
            ref = ref + r
        y = norm(SimpleNamespace(weight=w, variance_epsilon=eps), x, r if add else None)
        assert (y.float() - ref.float()).square().mean().sqrt() < 1e-4
print("PASS: FP32 RMSNorm with and without residual")
# Non-monotone page table, partial last block and nonzero causal offset.
m, n = 35, 1027
blocks = (n + 63) // 64
q = torch.randn(m, 16, 128, device="cuda", dtype=torch.half) * 3.87
kv = torch.randn(blocks, 64, 1, 256, device="cuda", dtype=torch.half)
pages = torch.randperm(blocks, device="cuda", dtype=torch.int32)
keys, values = kv.split(128, dim=-1)
a, b = kv[pages].reshape(-1, 256)[:n].float().split(128, dim=-1)
scores = q.float() @ a.T / 128**0.5
mask = (
    torch.arange(n, device="cuda")[None, :]
    > torch.arange(n - m, n, device="cuda")[:, None]
)
ref = scores.masked_fill(mask[:, None], -torch.inf).softmax(-1) @ b
for mode, limit in ((6, 0.002), (7, 0.005)):
    y = mqa.run(q, keys, values, pages, torch.empty_like(q), n, mode)
    rms = (y.float() - ref).square().mean().sqrt().item()
    assert rms < limit, (mode, rms)
    print("PASS: MQA", mode, "RMSE", rms)
