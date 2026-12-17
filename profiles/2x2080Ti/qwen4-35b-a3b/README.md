# Qwen4 35B-A3B · 2x2080Ti

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

[NVFP4 weights](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [DFlash2 draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

| Profile | Context | KV | Speculative decoding | Messages |
|---|---:|---|---|---|
| [dflash2-fp8kv-1x1M-text-image.env](nvfp4/dflash2-fp8kv-1x1M-text-image.env) | 1 x 1M | FP8 | DFlash2/7 | text+image |
| [dflash2-fp8kv-2x524K-text-image.env](nvfp4/dflash2-fp8kv-2x524K-text-image.env) | 2 x 524K | FP8 | DFlash2/7 | text+image |
| [dflash2-fp8kv-3x300K-text-image.env](nvfp4/dflash2-fp8kv-3x300K-text-image.env) | 3 x 300K | FP8 | DFlash2/7 | text+image |
| [dflash2-fp8kv-4x262K-text-image.env](nvfp4/dflash2-fp8kv-4x262K-text-image.env) | 4 x 262K | FP8 | DFlash2/7 | text+image |
| [dflash2-nvfp4kv-1x1M-text-image.env](nvfp4/dflash2-nvfp4kv-1x1M-text-image.env) | **1 x 1M** | NVFP4 | DFlash2/7 | text+image |
| [dflash2-nvfp4kv-2x524K-text-image.env](nvfp4/dflash2-nvfp4kv-2x524K-text-image.env) | **2 x 524K** | NVFP4 | DFlash2/7 | text+image |

The shipped FP8-KV `1x1M` profile stays the default for headless pairs. On our
v0.3.5-post8 container pair (`0,3`, PLE on SSD, SM clocks locked at 1500 MHz),
it started with 1,132,630 KV tokens and benchmarked 6,362 / 388.0 at 4K/128,
5,816 / 387.5 at 10K/400 and 5,657 / 376.0 at 32K/512. The planted vault code
was retrieved correctly at 101,982, 256,982, 515,982 and 937,982 prompt tokens,
with prefill rates of 5,315 / 4,599 / 3,327 / 1,789 tok/s. A follow-up request
after a 3,000-token answer hit 11,520 cached tokens and returned the correct
final word; a repeated 6,005-token prompt hit 4,608 cached tokens.

The NVFP4-KV profiles use the demand-sized 1,048,576-token pool. `1x1M`
(1.00× the 1M context) benchmarked 6,199 / 374.0 at 4K/128, 6,526 / 371.0 at
10K/400 and 6,350 / 360.0 at 32K/512. `2x524K` (2.00× for 524,288-token
requests) benchmarked 6,509 / 626.5 at 4K/128, 6,207 / 622.0 at 10K/400 and
6,148 / 614.5 at 32K/512. The planted vault code was retrieved correctly at
101,982, 256,982, 515,982 and 937,982 prompt tokens, with prefill rates of
5,715 / 4,915 / 3,506 / 1,842 tok/s. Both set `DISABLE_PREFIX_CACHING=0` in
their `.env` because the launcher otherwise disables prefix caching by default
on Qwen4 NVFP4-KV routes; with it enabled, a repeated 6,005-token prompt hit
4,608 cached tokens on the second request, and a follow-up after a 3,000-token
answer hit 11,520 cached tokens with the correct final word. These routes also default to
`--limit-mm-per-prompt {"image":4,...}` instead of 64: four images were accepted
and five were rejected with `At most 4 image(s) may be provided in one prompt`.
Override the bound with `MM_IMAGE_LIMIT` or `MM_LIMIT_JSON`.
