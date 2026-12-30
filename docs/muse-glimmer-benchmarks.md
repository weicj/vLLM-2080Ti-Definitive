# Muse-Glimmer 1.5 30B benchmark reference

[简体中文](muse-glimmer-benchmarks.zh-CN.md) · [Muse-Glimmer profiles](../profiles/muse15-30b/README.md)

The model guides list the current presets and throughput. This reference documents the test method and the v0.3.8 automatic-KV measurements, and preserves the v0.3.7 and early post1 results.

See [Muse-Glimmer DFlash2 speculative width: n=7 vs n=15](muse-glimmer-dflash2-width.md) for the supplementary launcher real-task, GSM8K/HumanEval E2E and 100%-acceptance comparison.

## v0.3.8 automatic-KV profiles

v0.3.8 removes the fixed `KV_CACHE_MIB` budgets from Muse-Glimmer NVFP4, FP8-KV, INT4 and INT8 profiles and lets vLLM allocate each GPU KV cache from available memory. All shipped NVFP4, FP8-KV, INT4 and INT8 profiles accept text and images; the Muse vision MLP is tensor-parallel sharded across TP ranks, and low-memory 2 × T10 and FP8 TP4 profiles set `SKIP_MM_PROFILING=1` to avoid the multimodal profiling peak while keeping the vision tower active at inference. The table rows use the final v0.3.8 image (`vllm-2080ti:0.3.8-vllm0.34.0`, vLLM 0.34.0, CUDA 13.0, FlashInfer 0.7.3) on Tesla T10s, including `docker/sm75/patches/humming/humming-int8-epilogue-scale.patch` for INT8. The shipped INT4 1 × 1M, INT4 FP8-KV 2 × 400K and NVFP4 FP8-KV 1 × 900K routes were independently revalidated on the final image (see below); the 4 × 262K row was revalidated on a derived image matching the updated 4-way staged prefill patch (see below). 2 × T10 TP2 used a same-PCIe-switch pair (the revalidated INT4 rows used another same-switch pair), except the 8 × 170K run which also used a same-switch pair; 4 × T10 TP2 × PP2 used a same-PCIe-switch 4 × T10 set, and 4 × T10 TP4 used a same-PCIe-switch 4 × T10 set. Runs used fast mode, the matching DFlash2/7 assistant with FP16 draft KV, decode CUDA Graphs, the target KV precision listed, prefix caching disabled, and synthetic continuation of ` 1 2 3 4`. The launcher-standard benchmark ran one warm-up 4K/128 request, three sequential 4K/128 requests (median reported), one 32K/512 request, and, when the profile allows more than one stream, one 128/8096 request at the profile concurrency (N-way concurrent decode reported). Concurrent decode trims 10% from each end of the overlapping interval, up to 250 ms per end. Every recorded request passed the token-count and repeated-continuation checks. Scheduler settings are the 512-token prefill cap and one-step interval (`512 / 1`) unless noted; the TP2 × PP2 NVFP4 4 × 1M benchmark used `256 / 1`, and the 8 × 512K benchmark used the launcher defaults `128 / 4`.

On 2 × T10, tensor-parallel sharding of the vision MLP reduces model loading from 12.09 GiB to 10.68 GiB per GPU; with `SKIP_MM_PROFILING=1`, automatic KV allocation exposes 3.1–3.4 GiB of KV cache on the NVFP4 profiles (exact startup capacity per row in the table). The model's native `max_position_embeddings` is 1,048,576, so the single-stream profile is 1 × 1M; NVFP4 multi-stream profiles share the KV pool as 2 × 750K, 4 × 375K and 8 × 170K, the FP8 KV profile uses 1 × 900K, and the INT4 profiles use 1 × 1M, 2 × 650K, 4 × 262K and FP8 KV 2 × 400K. The 1 × 1M INT4 profile allocates 3.2 GiB (1,561,356 tokens), the 2 × 650K profile allocates 2.8 GiB (1,308,349 tokens, 2.01× 650,000), the 4 × 262K profile allocates 2.6 GiB (1,077,111 tokens, 4.11× 262,144), and the FP8-KV 2 × 400K profile allocates 908,714 tokens (2.27× 400,000). The earlier 2 × 1M/4 × 512K/8 × 256K presets required about 2M tokens and could only run text-only on 16 GiB cards, so they were replaced by these multimodal profiles. On 4 × T10 FP8 TP4, vision-MLP sharding reduces loading from 12.68 GiB to 10.58 GiB per GPU; with `SKIP_MM_PROFILING=1` and `GPU_UTIL=0.92`, it admits 1,067,528 KV tokens (1.02×) for 1 × 1M with images enabled. All other 4 × T10 NVFP4, FP8 and INT8 TP2 × PP2 routes also use text-and-image inputs. Images use the checkpoint's default tokenization (`max_image_tokens` 4096 in `processor_config.json`); v0.3.8 removed the earlier 512-token profile override to preserve image detail. A 1280×960 image-card check produced 1,532 image tokens in both the 2 × T10 INT4 FP8-KV 2 × 400K route (908,714 tokens) and the final-image NVFP4 FP8-KV 1 × 900K route (1,011,828 tokens); it read both text strings and all colors and identified the triangle and rectangle, but described the blue circle as "oval" (the earlier 2 × 262K run used the same wording, so a strict "circle" word match fails). The small image-card OCR/color/shape smoke check passes on 2 × T10 NVFP4/INT4, 4 × T10 FP8 TP4 and both INT8 routes. Automatic KV allocation can overshoot its reported fit on the TP2 × PP2 pipeline (0.15–0.49 GiB per stage), and 8-stream profiles need extra CUDA-graph headroom. All TP2 × PP2 automatic-KV profiles therefore use `GPU_UTIL=0.92`, except the 8 × 512K profile at `0.90` and the INT8 2 × 750K profile at `0.91`; the 2 × T10 8 × 170K profile uses `0.925` for 8-stream CUDA-graph and prefill headroom, the FP8 TP4 1 × 1M profile uses `0.92`, the 4 × T10 TP4 NVFP4 profiles use `0.90` for DFlash2 graph-capture headroom, and the remaining automatic-KV NVFP4/FP8 profiles use `0.94`. The INT4 profiles use `GPU_UTIL=0.92` for 1 × 1M, `0.90` for 2 × 650K, `0.89` for 4 × 262K and `0.91` for the FP8-KV 2 × 400K profile; `0.94` over-allocated 1,007,175 KV tokens and OOM'd on the first 4K prefill, so the FP8-KV route keeps the dual-stream headroom.

INT4 profiles now use automatic KV sizing as well. Eligible prefill batches stage KV pages in FP16 for FlashInfer within the per-GPU `MUSE_INT4_FLASHINFER_STAGING_MIB` chunk budget (32 MiB default at TP2, holding 4,096 FP16 pages or 65,536 tokens per chunk; the four-stream 4 × 262K profile was validated with a 16 MiB Launcher staging budget (2,048 pages or 32,768 tokens) to keep runtime headroom at `GPU_UTIL=0.89`; the setting lives in Launcher state, not in route profiles (default 32 MiB)). The staged path supports concurrent prefill batches admitted by the scheduler, growing plan slots on demand, and sizes the FlashInfer float and int workspaces from the active plans' `workspace_size()` results instead of fixed allocations (falling back to the 64 MiB float / 8 MiB int defaults if unavailable). KV prefixes longer than the budget are split into page chunks within that budget, run through FlashInfer and merged with float32 base-2 LSE online softmax using non-causal prefix chunks and one causal final chunk per request; decode and ineligible batches use Triton. The 1 × 1M profile passed the 4K/128, 32K/512, 70,000-token fallback, image-card OCR/color/shape and text checks; the 2 × 650K profile passed the 4K/128, 32K/512, 2-way 128/8096 concurrency and image-card OCR/color/shape checks, and a full-context 2 × 650K stress check at `GPU_UTIL=0.90` (the 0.91 setting OOM'd during a 64K/256 request in DFlash2 hidden-state staging); 0.90 allocates 1,308,349 startup KV tokens (2.01× 650,000). The four-stream 4 × 262K profile at `GPU_UTIL=0.89` (1,077,111 tokens, 4.11× 262,144) now enables staged INT4 FlashInfer FA2 prefill (measured with a 16 MiB Launcher staging budget); on the updated patch it measured 4K/128 2,438.13 / 180.23 prefill/decode (three-run median), 32K/512 2,441.45 / 182.30 and 4-way 128/8096 aggregate decode 469.02 tok/s, all with matching continuations, versus 1,584.94 / 178.08, 468.91 / 182.48 and 466.43 on the earlier Triton fallback, and passed the full-context four-way stress check with 4 active streams, zero waiting and no OOM. The table records the revalidated v0.3.8 INT4 results and validates the merged INT4 MMA decode path. INT8 Coder393 profiles now select vLLM's Humming W8A8 engine via `QUANTIZATION=humming` and were retested with `docker/sm75/patches/humming/humming-int8-epilogue-scale.patch` applied; the repository Dockerfile includes this patch in the v0.3.8 image. On SM75 the patch applies per-channel weight scales to INT32 accumulators in FP32 before narrowing to FP16, whereas an unpatched image collapses INT8 TP2 × PP2 output. TP2 × PP2 moves from the fixed 29/23 layer split and 2,200 MiB KV budget to a 31/21 split with automatic KV sizing at `GPU_UTIL=0.91` and 2 × 750K context; its PP0/PP1 loading is 10.57/10.65 GiB per GPU and the KV pool is 3.18 GiB (1,512,735 tokens, 2.02× 750K). TP4 now uses automatic KV sizing at `GPU_UTIL=0.93` (948,782 tokens, 3.62× 262,144), after `GPU_UTIL=0.94` passed at 995,328 tokens and 0.93 retained one-step headroom. Both profiles passed image-card OCR/color/shape, semantic and 65,158-token natural-filler chat retrieval checks; retrieval ran at the configured concurrency (one TP4 stream, two TP2 × PP2 streams) with `reasoning_effort=low` and `include_reasoning=false`, and every final answer field contained the requested key.

The INT4 FP8-KV 2 × 400K preset follows [lepoulet1/VLLM-SM75-lepoulet](https://github.com/lepoulet1/VLLM-SM75-lepoulet) commit `7851c990` (Apache-2.0), adapted to the repository route schema and automatic KV sizing; the fork's fixed 2,176 MiB KV budget was not adopted. Runs in the final image used a same-PCIe-switch 2 × T10 pair, launcher fast mode, DFlash2/7, FP16 draft KV, prefix caching disabled, `--long-prefill-token-threshold 512 --prefill-schedule-interval 1`, and `tools/profile_request.py` with synthetic ` 1 2 3 4` continuation measured:

| Profile | KV | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | 2-way concurrent decode |
| --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-int4kv-2x650K-text-image.env](../profiles/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x650K-text-image.env) | INT4 group32 | 1,308,349 | 2,400.60 / 178.97 | 2,489.34 / 176.73 | 304.23 |
| [dflash2-fp8kv-2x400K-text-image.env](../profiles/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env) | FP8 | 908,714 | 2,301.11 / 198.61 | 2,439.45 / 197.23 | 348.23 |

The FP8-KV route trades total KV capacity and per-stream context (908,714 tokens / 2 × 400,000 vs 1,308,349 tokens / 2 × 650,000) for 11.0% higher single-stream decode at 4K/128, 11.6% at 32K/512 and 14.5% higher 2-way concurrent decode, with single-stream prefill 2.0–4.1% lower. The matched INT4 group32 2 × 650K baseline was measured with the long-context prefill headroom update (`GPU_UTIL=0.90`, 1,308,349 startup KV tokens, 2.01× 650,000); the earlier `GPU_UTIL=0.91` setting OOM'd during a 64K/256 request in DFlash2 hidden-state staging. The FP8-KV route uses the native FlashInfer FP8 prefill path; the earlier 2 × 262K preset (`MAX_MODEL_LEN=262144`, `GPU_UTIL=0.91`) passed a 128K/16 cold prefill at 1,696.20 tok/s (TTFT 77.27 s, all 16 tokens matched), while the matched INT4 group32 2 × 650K baseline activates paged staged FlashInfer FA2 prefill at 4K/32K and its earlier `GPU_UTIL=0.91` configuration OOM'd on 128K/16. The 2 × 262K route name resolves to this 2 × 400K profile through the launcher's legacy profile mapping. Both routes passed text (17 × 23 = 391) and image-card (red square, blue circle, `HELLO 42`) smoke checks; all measured continuations matched and FP8-KV had no KV preemption records. Startup admission on the FP8-KV profile accepted 2 × 400,000 (908,714 tokens, 2.27×); a two-stream full-context stress run with 399,900-token prompts and 16 output tokens each returned HTTP 200 for both streams with no OOM or preemption.

| Route | Profile | Weights / target KV | Input | Context × concurrency | Startup KV tokens | Sched | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 · TP2 | [dflash2-nvfp4kv-1x1M-text-image.env](../profiles/muse15-30b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env) | NVFP4 / NVFP4 | text+image | 1 × 1,048,576 | 1,659,521 | 512 / 1 | 1,108.74 / 190.59 | 1,080.08 / 191.52 | — |
| 2 × T10 · TP2 | [dflash2-nvfp4kv-2x750K-text-image.env](../profiles/muse15-30b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-2x750K-text-image.env) | NVFP4 / NVFP4 | text+image | 2 × 750,000 | 1,694,699 | 512 / 1 | 1,037.30 / 193.34 | 1,002.05 / 192.44 | 362.81 |
| 2 × T10 · TP2 | [dflash2-nvfp4kv-4x375K-text-image.env](../profiles/muse15-30b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-4x375K-text-image.env) | NVFP4 / NVFP4 | text+image | 4 × 375,000 | 1,620,501 | 512 / 1 | 1,024.18 / 192.50 | 1,012.54 / 193.61 | 582.07 |
| 2 × T10 · TP2 | [dflash2-nvfp4kv-8x170K-text-image.env](../profiles/muse15-30b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-8x170K-text-image.env) | NVFP4 / NVFP4 | text+image | 8 × 170,000 | 1,392,617 | 512 / 1 | 1,058.25 / 190.53 | 1,011.04 / 191.32 | 792.59 |
| 2 × T10 · TP2 | [dflash2-fp8kv-1x900K-text-image.env](../profiles/muse15-30b/nvfp4_w4a16/2x16G/tp2/dflash2-fp8kv-1x900K-text-image.env) | NVFP4 / FP8 | text+image | 1 × 900,000 | 1,016,025 | 512 / 1 | 1,092.49 / 191.69 | 1,104.28 / 192.35 | — |
| 2 × T10 · TP2 | [dflash2-int4kv-1x1M-text-image.env](../profiles/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-1x1M-text-image.env) | INT4 (W4A8) / INT4 group32 | text+image | 1 × 1,048,576 | 1,561,356 | 512 / 1 | 2,290.12 / 181.97 | 2,472.57 / 182.78 | — |
| 2 × T10 · TP2 | [dflash2-int4kv-2x650K-text-image.env](../profiles/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x650K-text-image.env) | INT4 (W4A8) / INT4 group32 | text+image | 2 × 650,000 | 1,308,349 | 512 / 1 | 2,337.94 / 177.87 | 2,474.87 / 180.01 | 314.56 |
| 2 × T10 · TP2 | [dflash2-int4kv-4x262K-text-image.env](../profiles/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x262K-text-image.env) | INT4 (W4A8) / INT4 group32 | text+image | 4 × 262,144 | 1,077,111 | 512 / 1 | 2,438.13 / 180.23 | 2,441.45 / 182.30 | 469.02 |
| 2 × T10 · TP2 | [dflash2-fp8kv-2x400K-text-image.env](../profiles/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env) | INT4 (W4A8) / FP8 | text+image | 2 × 400,000 | 908,714 | 512 / 1 | 2,301.11 / 198.61 | 2,439.45 / 197.23 | 348.23 |
| 2 × 2080Ti 22G · TP2 | [dflash2-int4kv-3x1M-text-image.env](../profiles/muse15-30b/int4_w4a8/2x22G/tp2/dflash2-int4kv-3x1M-text-image.env) | INT4 (W4A8) / INT4 group32 | text+image | 3 × 1,000,000 | 3,105,272 | 2048 / — | 3,599.73 / 258.30 | 3,121.66 / 261.99 | 516.57 |
| 4 × T10 · TP2 × PP2 | [dflash2-fp8kv-1x1M-text-image.env](../profiles/muse15-30b/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env) | FP8 (W8A16) / FP8 | text+image | 1 × 1,048,576 | 1,351,229 | 512 / 1 | 1,279.98 / 108.77 | 1,700.39 / 110.16 | — |
| 4 × T10 · TP2 × PP2 | [dflash2-fp8kv-2x560K-text-image.env](../profiles/muse15-30b/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-2x560K-text-image.env) | FP8 (W8A16) / FP8 | text+image | 2 × 560,000 | 1,283,030 | 512 / 1 | 1,337.19 / 109.86 | 1,672.24 / 110.07 | 201.17 |
| 4 × T10 · TP4 | [dflash2-fp8kv-1x1M-text-image.env](../profiles/muse15-30b/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x1M-text-image.env) | FP8 (W8A16) / FP8 | text+image | 1 × 1,048,576 | 1,067,528 | 512 / 1 | 1,153.82 / 150.18 | 1,244.45 / 154.59 | — |
| 4 × T10 · TP4 | [dflash2-nvfp4kv-2x1M-text-image.env](../profiles/muse15-30b/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-2x1M-text-image.env) | NVFP4 / NVFP4 | text+image | 2 × 1,048,576 | 4,099,284 | 512 / 1 | 1,229.40 / 196.58 | 1,366.50 / 196.77 | 347.41 |
| 4 × T10 · TP4 | [dflash2-nvfp4kv-4x512K-text-image.env](../profiles/muse15-30b/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-4x512K-text-image.env) | NVFP4 / NVFP4 | text+image | 4 × 512,000 | 3,885,972 | 512 / 1 | 1,281.62 / 197.99 | 1,353.96 / 201.43 | 571.83 |
| 4 × T10 · TP4 | [dflash2-nvfp4kv-8x256K-text-image.env](../profiles/muse15-30b/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-8x256K-text-image.env) | NVFP4 / NVFP4 | text+image | 8 × 256,000 | 3,530,452 | 512 / 1 | 1,270.79 / 194.34 | 1,352.81 / 202.29 | 825.87 |
| 4 × T10 · TP2 × PP2 | [dflash2-nvfp4kv-4x1M-text-image.env](../profiles/muse15-30b/nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-4x1M-text-image.env) | NVFP4 / NVFP4 | text+image | 4 × 1,048,576 | 4,541,838 | 256 / 1 | 1,438.55 / 162.58 | 1,715.63 / 166.04 | 502.62 |
| 4 × T10 · TP2 × PP2 | [dflash2-nvfp4kv-8x512K-text-image.env](../profiles/muse15-30b/nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-8x512K-text-image.env) | NVFP4 / NVFP4 | text+image | 8 × 512,000 | 4,131,877 | 128 / 4 | 1,530.48 / 164.42 | 1,766.00 / 166.14 | 721.07 |
| 4 × T10 · TP4 | [dflash2-fp8kv-1x262K-text-image.env](../profiles/muse15-30b/int8_w8a8/4x16G/tp4/dflash2-fp8kv-1x262K-text-image.env) | INT8 (W8A8) / FP8 | text+image | 1 × 262,144 | 948,782 | 512 / 1 | 1,287.13 / 152.03 | 1,427.61 / 154.44 | — |
| 4 × T10 · TP2 × PP2 | [dflash2-fp8kv-2x750K-text-image.env](../profiles/muse15-30b/int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x750K-text-image.env) | INT8 (W8A8) / FP8 | text+image | 2 × 750,000 | 1,512,735 | 512 / 1 | 1,576.15 / 110.42 | 2,187.74 / 110.49 | 187.56 |

Final-image revalidation (independent reruns; table rows above retain the matched comparison / establishing run sets; `vllm-2080ti:0.3.8-vllm0.34.0`, fast mode, DFlash2/7, prefix caching disabled, synthetic ` 1 2 3 4` continuation): INT4 1 × 1M 4K/128 **2,400.6 / 180.0**, 32K/512 **2,484.5 / 178.6**, 131072/16 1,736.0 tok/s (1,561,356 KV tokens, zero preemptions, token parity); INT4 FP8-KV 2 × 400K 4K/128 **2,301.11 / 198.61**, 32K/512 **2,439.45 / 197.23**, 2-way aggregate decode **348.23** tok/s (908,714 KV tokens, 2.27× 400,000, zero preemptions, token parity; two concurrent 399,900-token prompts with 16 output tokens each returned HTTP 200 with no OOM or preemption); NVFP4 FP8-KV 1 × 900K 4K/128 1,311.2 / 191.6, 32K/512 1,310.8 / 195.5 (1,011,828 KV tokens, token parity), plus small and 1280×960 image cards (1,532 image tokens); INT8 TP4 4K/128 1,287.1 / 152.0, 32K/512 1,427.6 / 154.4 (948,782 KV tokens, 65,158-token retrieval matched, zero preemptions). The 4 × 262K row was revalidated on a derived image built from the development tree (updated `int4_fi_prefill.py` on top of `vllm-2080ti:0.3.8-vllm0.34.0`): 4K/128 2,438.13 / 180.23, 32K/512 2,441.45 / 182.30, 4-way aggregate decode 469.02 tok/s, 1,077,111 startup KV tokens, token parity. This 4 × 262K staged-path row and its full-context check are not claims about the previously published final image until it is rebuilt from this branch.

Full-context concurrency stress on the published final image (`vllm-2080ti:0.3.8-vllm0.34.0`, fast mode, DFlash2/7, prefix caching enabled, stress harness scheduler `128 / 4`, full-context prompts minus 256 output tokens, 22 s hold with 2 s health checks) passed with no OOM and a live server for INT4 2 × 650K, INT4 FP8-KV 2 × 400K, NVFP4 2 × 750K, 4 × 375K, 8 × 512K, 4 × 1M (TP2 × PP2), 2 × 1M (TP4), 4 × 512K (TP4), 8 × 256K (TP4) and FP8 2 × 560K; the 4 × 262K staged-path full-context check is scoped to the derived image noted above. The NVFP4 8 × 170K route uses `GPU_UTIL=0.925` (1,392,617 startup tokens, 8.19× 170K); at the former `0.93` it OOM'd during the first full-context batch. At `0.925` all 8 full-context requests ran concurrently with no OOM when the harness used a 64-token long-prefill cap (`512 / 64` = 8 active streams, zero waiting, 10.4% KV usage); the default `512 / 128` harness cap admits 4 long prefills at once and queues 4 (a scheduler cap, not a KV-capacity failure).

The 2 × 2080Ti 22G 3 × 1M row is a contributor report from a 2 × RTX 2080 Ti 22 GiB system with `MAX_BATCHED_TOKENS=2048` and `GPU_UTIL=0.92`; prefix caching was enabled with unique benchmark prefixes, and the startup KV pool was 3,105,272 tokens (3.11× 1,000,000). The 4K/128 and 32K/512 values are single-stream prefill / decode; the final column is 3-way 128/8096 aggregate shared-interval decode. Image smoke passed. The prefill interval was not reported for that run, and it was not rerun on a same-PCIe-switch T10 pair; the profile passes the repository schema, launcher configuration and 3 × 1,000,000 admission sizing.

### SM75 generic W8A8/W4A8 backend comparison

The default SM75 image also installs the model-agnostic `vllm_sm75_wint8` operator (`docker/sm75/runtime/w_int8/`) and the `sm75-wint8.patch` Humming dispatch patch. An earlier branch comparison on a same-PCIe-switch 4 × T10 TP4 set measured the generic W8 path at 1,236.95 / 143.65 tok/s at 4K/128 and 1,438.42 / 147.90 at 32K/512 versus 1,262.16 / 149.08 and 1,471.29 / 153.33 for Humming. A follow-up optimization pass added per-channel fast paths, chunk prefetch, and direct code stores to the activation quantizer, but the generic W8 path still trailed Humming, so the default dispatch policy now promotes only eligible W4 (`pack-quantized`) layers; W8 (`int-quantized`) layers stay on Humming unless `VLLM_SM75_WINT8_LINEAR=force` or explicit `--quantization sm75_wint8` is used.

The matched follow-up comparison below used two pre-release images built from the same v0.3.8 `Dockerfile`: a baseline image without the new runtime and a test image with the runtime and patch. Both ran on the same four T10 cards (a same-PCIe-switch 4 × T10 TP4 set) with Launcher-equivalent direct launch, fast mode, DFlash2/7, FP16 draft KV, decode CUDA Graphs, prefix caching disabled, `--long-prefill-token-threshold 512 --prefill-schedule-interval 1`, and the same 4K/128 (warm-up plus three-run median) and 32K/512 (one run) synthetic continuation method. Every measured request generated the expected `1 2 3 4` tokens; both images passed the image-card OCR/color/shape probe and the startup KV capacity check.

Muse-Glimmer-1.5-30B-Coder393-EfficientThink INT8, TP4, FP8 target KV, same-PCIe-switch 4 × T10 (same four cards for both images), `dflash2-fp8kv-1x262K-text-image.env`:

| Backend | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: |
| Humming W8A8 baseline (matched control) | 410,974 | 1,320.28 / 143.56 | 1,477.88 / 145.34 |
| Generic `vllm_sm75_wint8` (W8 forced; `VLLM_SM75_WINT8_LINEAR=force` or explicit config) | 410,974 | 1,285.13 / 137.91 | 1,435.75 / 140.48 |

The optimized forced generic W8 path remained 2.7–2.9% slower in prefill and 3.3–3.9% slower in decode than matched Humming; therefore default `auto` leaves W8 on Humming and shipped Muse INT8 profiles keep the existing Humming route. With that final W8-on-Humming default on a same-PCIe-switch 4 × T10 TP4 set, the test image measured 1,317.77 / 151.39 tok/s at 4K/128 and 1,452.18 / 153.06 at 32K/512 (410,974 startup KV tokens), logged no `SM75 generic` W8 dispatch line, and passed the image-card and continuation probes. `VLLM_SM75_WINT8_LINEAR=off` forces upstream Humming on the Humming config, and explicit `--quantization sm75_wint8` forces the generic path for eligible layers. Muse-Glimmer-1.5-30B-INT4 uses the unchanged fractional-Q4 `libw4a8.so` fast path: on a same-PCIe-switch 2 × T10 TP2 pair with `dflash2-int4kv-1x1M-text-image.env`, the test image measured 2,508.28 / 180.03 at 4K/128 and 2,487.50 / 179.86 at 32K/512 versus baseline 2,439.53 / 178.05 and 2,457.83 / 180.47, with identical 1,561,356 startup KV tokens and passing image-card and continuation checks (within run-to-run variation).

### SM75 generic W8A8 per-warp kernel comparison

The generic `vllm_sm75_wint8` W8A8 kernel now has a 4 × 2 warp-tiled CTA path
(CTA 128 × 128, 64 × 32 per warp, warp-private 16-token shared-memory epilogue)
used for W8 with `group_size=0` and `m >= 256`. It keeps the existing boundary
fixes: row-tile and tail-token clamps, zero-operand tail tokens, a single
epilogue shared-memory stride and size, and a >64 KiB shared-memory guard.
Eligible W8 per-channel shapes dispatch to the per-warp kernel; the previous
unreachable direct kernel and its launcher were removed in this change.
`VLLM_SM75_WINT8_LINEAR=auto` is unchanged: W8 stays on Humming unless
`VLLM_SM75_WINT8_LINEAR=force` or `--quantization sm75_wint8` is set.

Matched end-to-end runs on 4 × T10 (TP4) on one PCIe switch, one server at a
time, used Muse-Glimmer-1.5-30B-Coder393-EfficientThink INT8, TP4, FP8 target
KV, DFlash2/7 with FP16 draft KV, decode CUDA Graphs, prefix caching disabled,
`--long-prefill-token-threshold 512 --prefill-schedule-interval 1`, and the
Repository Launcher standard method (`/v1/completions` token-ID prompts with
repeated ` 1 2 3 4`, warm-up plus three 4K/128 runs taking the median, one
32K/512 run, `GPU_UTIL=0.90`). Every measured request matched its expected
token IDs. A topology recheck kept both arms on the same PCIe switch and ran
ABBA order (generic → new → new → generic); the table reports the same-switch
round-1 values with round-2 values in parentheses:

| Arm | 4K/128 prefill / decode | 32K/512 prefill / decode | Startup KV tokens |
| --- | ---: | ---: | ---: |
| Shipped generic W8 (`VLLM_SM75_WINT8_LINEAR=force`) | 1,521.37 / 130.42 (round 2: 1,521.73 / 131.61) | 1,458.83 / 131.54 (round 2: 1,456.51 / 133.62) | 800,768 |
| New per-warp W8 (`VLLM_SM75_WINT8_LINEAR=force` + rebuilt `.so`) | 1,655.02 / 131.86 (round 2: 1,654.94 / 132.62) | 1,577.29 / 132.02 (round 2: 1,582.97 / 133.55) | 800,768 |
| Humming default (`VLLM_SM75_WINT8_LINEAR=auto`, provisional: previous cross-switch measurement, not re-measured in the same-switch recheck) | 1,547.03 / 128.12 | 1,485.69 / 125.06 | 807,496 |

New vs shipped generic on the same PCIe switch: 4K/128 prefill +8.8%, decode
+0.9%; 32K/512 prefill +8.4%, decode +0.2% (flat; round-2 pairs give +1.1% /
+0.8% at 4K and +0.4% / −0.1% at 32K). The per-warp kernel improves forced
generic prefill by about 8–9% but does not reach the 80% utilization target;
default `auto` (W8 stays on Humming) is unchanged. The Humming row and the
earlier relative-to-Humming figures (+7.5% at 4K and +8.0% at 32K prefill) are
retained only as provisional context from the previous cross-switch run. Under
load both same-switch arms ran at P0 1,590 MHz.

Quality gate from the earlier matched runs (`reasoning_effort=low`,
`include_reasoning=true`, `muse_glimmer` reasoning/tool parsers,
`return_token_ids` and `logprobs`): English, Chinese, SQL, JSON, Python,
tool-call, long-context and receipt image prompts all passed on both generic
arms and Humming. The shipped generic arm and the new per-warp arm produced
identical generated token IDs and identical logprobs on every gate prompt and
all 4 GSM8K tasks, and three repeats were bit-identical for
text/reasoning/token IDs/logprobs. Humming scored the same 4/4 GSM8K and
produced semantically correct answers but was not deterministic under decode
CUDA Graphs (e.g. 3 repeats of one prompt gave 57/52/52 tokens). The gate itself
uses plain `greedy` sampling at temperature 0. In the same-switch recheck, a
spot check (`chat_en` and `json_format`, two repeats each) again produced
identical token IDs, prompt token IDs, logprobs and text/reasoning between the
shipped generic and new per-warp arms, with both repeats deterministic.

The per-warp kernel was also checked by `test_sm75_wint8_realpath.py` (288
unaligned-N/K/offset/bias/tail cases, max difference 0.0 vs the reference
packing path), `test_sm75_wint8_stress.py` (independent int32 reference, tail
N, canary, CUDA graph capture; 6 cases, bad=0), `test_sm75_wint8_tail_guard.py`
(CPU index-safety simulation) and compute-sanitizer memcheck/racecheck/synccheck
(0 errors / 0 hazards on the forced path).

### SM75 Muse W4A8 decode kernel tuning

The SM75 fractional-Q4 `w4a8.cu`/`libw4a8.so` kernel keeps the existing
prefill main kernel (`M >= 65`) unchanged and adds a non-volatile decode kernel
for small batches: `M 1–8` uses MSTEPS 1, `M 9–16` uses MSTEPS 2, and
`M 33–64` uses MSTEPS 8 with 64-row narrow-N CTAs; `M 17–32` keeps the shipped
MSTEPS 4 small kernel. The full-token-tile `token_scales` load is also guarded
by `lane < 16`, fixing a 128-byte tail over-read when an exact-size workspace is
used (`rows = 2048`, aligned `rows > 2048`, or private graph-capture storage).

Kernel-only decode latency (µs, shipped → tuned): qkv at M16/64
72.9/91.4 → 52.0/72.8; gate 72.4/92.0 → 51.4/72.9; o 27.2/42.0 → 23.0/32.7;
gate_up 183.4/382.3 → 180.8/330.2; down 117.5/195.6 → 96.5/146.4. M 17–32 is
within run noise of the shipped path. Prefill weighted five-shape throughput at
M512 is 84.67 TOPS (wide `gate_up`/`down` shapes are 90–95 TOPS; small-N
qkv/gate remain the limiting shapes), and the prefill kernel was not changed.

End-to-end 2 × T10 runs (Muse-Glimmer-1.5-30B-INT4, TP2, DFlash2/7, GPU P0
1590 MHz) were within run-to-run variation: 4K/128 prefill 2,753–2,840 →
2,868 tok/s, decode 162–165 → 165.3–165.8 tok/s; 32K/512 prefill 2,461–2,485 →
2,484–2,507 tok/s, decode 99.5–99.8 → 100.0–100.1 tok/s. The quality gate
(chat, JSON, tool, 27K long-context, image placeholder, GSM8K 4 tasks, three
repeats) produced identical token IDs, `max|Δlogprob| = 0` and `ΔNLL = 0`
against the shipped library; exact-shape checks, canary/CUDA graph checks and
compute-sanitizer memcheck/racecheck/synccheck all report zero errors.

### SM75 FlashInfer FP8 verify tile-Q comparison

The default SM75 image applies `docker/sm75/patches/muse/flashinfer-fp8-verify-tile-q.patch`, adapted from `lepoulet1/VLLM-SM75-lepoulet` commit `7851c990bcb4c087ba85b056b4084b5dc32e12e7` (`07-attn-glimmer.patch`, Apache-2.0; upstream FlashInfer and vLLM notices are preserved). On SM75 the patch changes the FlashInfer FA2 planner through `MuseTileQ`: packed query lengths 65–128 with 128-dim `head_dim`/`head_dim_qk` and 1-byte (FP8/FP4) KV return `cta_tile_q=64` instead of the upstream 128-row tile; every other shape keeps the upstream `FA2DetermineCtaTileQ` result. The Muse-Glimmer DFlash2/7 verification step packs 8 query tokens × GQA group 16 = 128 rows on FP8 KV, so its plan moves from 128 to 64. The Dockerfile also points the FA2 `batch_prefill.cu` and `batch_prefill_paged.cu` includes at a versioned copy of the patched header (`scheduler_muse_tileq_v1.cuh`), so an existing host FlashInfer JIT cache rewrites the generated host source and rebuilds the affected batch-prefill object instead of reusing baseline objects.

Matched comparison on 2 × T10 (TP2, PP1) on one PCIe switch: Muse-Glimmer-1.5-30B-NVFP4 with its DFlash2/7 assistant, `muse15-30b/nvfp4_w4a16/2x16G/tp2/dflash2-fp8kv-1x900K-text-image.env`, fast mode, FP8 target KV and FP16 draft KV, decode CUDA Graphs, prefix caching disabled (`DISABLE_PREFIX_CACHING=1`), greedy sampling, and explicit token-ID prompts (4K/32K synthetic repeats of ` 1 2 3 4` plus four natural prompts). The baseline and patched images were built from the same v0.3.8 Dockerfile (56-layer baseline; patched adds the final FlashInfer layer, shared prefix verified). Each image ran in two independent server sessions after one 4K/128 warm-up; the table reports decode mean ± sample standard deviation, median and sample count `n`, and mean prefill. Switching images reused JIT-compiled FP8 modules from the saved host cache; the final versioned-include image was separately verified against a baseline cache whose objects had newer mtimes than the image header (generated source changed, object rebuilt, probe plan changed 128→64).

| Measurement (prompt / completion) | Baseline decode tok/s | Patched decode tok/s | Decode change (mean / median) | Baseline → patched prefill tok/s |
| --- | --- | --- | ---: | ---: |
| 4K / 128 | 186.21 ± 3.21 (med 185.89, n=10) | 189.24 ± 1.77 (med 189.25, n=10) | +1.63% / +1.81% | 1,427.5 → 1,421.2 (-0.44%) |
| 4K / 512 | 189.00 ± 1.96 (med 189.21, n=6) | 193.24 ± 2.07 (med 192.77, n=6) | +2.24% / +1.88% | 1,406.2 → 1,398.8 (-0.52%) |
| 4K / 1,024 | 187.88 ± 0.97 (med 188.39, n=3) | 193.35 ± 2.18 (med 192.18, n=3) | +2.91% / +2.01% | 1,381.1 → 1,375.8 (-0.39%) |
| 32K / 512 | 189.02 ± 3.09 (med 189.95, n=6) | 193.74 ± 2.11 (med 193.23, n=6) | +2.49% / +1.73% | 1,278.0 → 1,274.4 (-0.28%) |

All recorded requests matched the requested prompt/completion token counts, reported zero cached tokens, and finished without errors; the synthetic 4K/32K requests accepted all draft tokens (1.0 acceptance, mean acceptance length 8.0) on both images. Direct FlashInfer probes confirmed the planner gate: packed 128 rows with 128-dim heads and FP8 KV planned `cta_tile_q` 128→64 for full, sliding-window and batch-2 shapes, with finite outputs and maximum absolute differences of 7.6e-6–1.1e-5; non-target packed 64, 144 and 16 rows and a 16-query-head/GQA-8 packed-64 shape kept the upstream plan and bit-identical outputs. End-to-end greedy parity matched token-for-token across all five sessions (two baseline, two patched, one extra patched replication) for 4K/128 (128 tokens), 32K/512 (512 tokens) and four 64-token natural prompts. One natural prompt had a repeatable speculative acceptance count change from 24/273 drafts over 39 steps to 25/266 over 38 steps while emitting the same 64 token IDs; the other three natural prompts had identical speculative metrics. Single-kernel probe timings varied within microbenchmark noise across repeated runs and are not used as the speed claim; the end-to-end table above is the measured benefit. Risk notes: the planner change is global for SM75 FlashInfer FA2 calls with 1-byte KV, 128-dim heads and packed query lengths 65–128 (not only Muse), numerical perturbation is about 1e-5, and the patch context must be revisited on FlashInfer upgrades. The first run after upgrading compiles the affected FP8 batch-prefill modules on the GPU host; observed JIT builds took about 1–2 minutes.

The historical tables below retain their original profile revisions and measurements; superseded profile files are linked from the v0.3.7-post3 tag.

## Post1 benchmark method

The original post1 measurements use the unified default image built on 2026-12-21 with `./build.sh`, vLLM 0.34.0, CUDA 13.0 and FlashInfer 0.7.3. The launcher used same-PCIe-switch T10 sets for TP2 and TP4. GPU UUIDs were checked in the container and against the worker processes. Runs used the official checkpoint and assistant, DFlash2/7, a fixed GPU KV pool, decode CUDA Graphs, and disabled prefix caching.

To reproduce the post1 scheduler settings with the current launcher, pass `--long-prefill-token-threshold 512 --prefill-schedule-interval 1`.

The 4K/128 result is the median of three runs after warm-up. Sample counts for 32K/512 are given with the results below. Each request uses a distinct prefix and checks the emitted continuation tokens. Prefill divides total input tokens by time from first dispatch to the last first-token response. Single-stream decode starts after the first output batch. Concurrent decode uses the overlapping interval and trims 10% up to 250 ms at each end. Image checks submit different colors at the profile's full concurrency.

The four-card context limits are backed by startup allocation and the concurrency admission check. Throughput and output checks cover the input lengths in the tables. For INT4 global attention, the FlashInfer prefill path stages up to the per-chunk token budget after page rounding; longer prefixes are split into page chunks within the same budget, merged with float32 base-2 LSE online softmax, and finish with a causal page-aligned chunk covering the query window. Decode and ineligible batches use Triton over the packed cache. The four-stream 4 × 262K measurements used a 16 MiB Launcher staging budget and size FlashInfer workspaces from each plan's `workspace_size()` result. Historically, the INT4 profiles reserved 2,048 MiB and 1,792 MiB of KV per GPU for one and two streams respectively, leaving room for staging alongside the default FlashInfer workspace used by the sliding layers. The v0.3.8 profiles instead use automatic KV sizing with the `MUSE_INT4_FLASHINFER_STAGING_MIB` chunk budget described above.

> The historical comparisons retain their original profiles and test settings. The INT4 section includes the W4A8 retest.

## 2xT10 · NVFP4

The official NVFP4 checkpoint runs with TP2 on two 16 GiB Tesla T10s using the v0.3.7 build based on vLLM 0.34.0. All three presets enable text and image inputs, DFlash2 with up to seven proposals, and decode CUDA Graphs. The draft uses FP16 KV. Muse NVFP4 linear layers use Humming in post1. NVFP4 target KV uses packed E2M1 values and one E4M3 scale per 16 values in the SM75 FlashInfer FA2 attention backend. [Model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [DFlash2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)

The KV budget is 1,408 MiB per GPU. The context limit includes input and generated tokens. Startup capacity measures the allocated KV pool. Throughput tests exercise the input lengths shown in the table.

| Profile | Prefill token budget | Startup KV tokens | Benchmark concurrency | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-1x600K-text-image.env](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.7-post3/profiles/2xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-1x600K-text-image.env) | 2,048 | 665,786 | 1 | 754 / 160.6 | 447 / 127.2 |
| [dflash2-nvfp4kv-2x260K-text-image.env](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.7-post3/profiles/2xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-2x260K-text-image.env) | 2,048 | 605,215 | 2 | 1,197 / 366.0 | 1,077 / 347.8 |
| [dflash2-fp8kv-1x320K-text-image.env](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.7-post3/profiles/2xT10/muse15-30b/nvfp4/dflash2-fp8kv-1x320K-text-image.env) | 2,048 | 383,988 | 1 | 1,031 / 160.6 | 972 / 161.7 |

Throughput is in tok/s with prefix caching disabled and distinct synthetic continuation prompts. Single-stream 4K/128 is the median of three measurements and 32K/512 uses one measured run. Concurrent results use a three-run median. Concurrent prefill measures total input tokens through the last first-token response. Concurrent decode measures output in the shared decode window, trimmed by 10% on either side up to 250 ms per side. All measured requests produced the expected token sequence and accepted every draft token on this workload.

### Earlier controlled comparison

The single-stream comparison used the same v0.3.7 image, FP8 KV, a 131,072-token context, a 2,048-token prefill budget, and DFlash2/7 with each checkpoint's official assistant.

| Weights | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: |
| NVFP4 | 1,040 / 160.3 | 983 / 163.6 |
| Fractional INT4 | 1,211 / 167.0 | 1,133 / 168.7 |

Both FP8 KV configurations and both NVFP4 KV presets passed arithmetic, Python, and image checks with the Muse Glimmer reasoning parser. The dual-stream preset identified two different images concurrently. The 320K and 600K presets each retrieved a marked value from a 62,838-token prompt. The 600K preset also passed a streaming answer check. The packed embedding loader is based on finty1k0's contribution to vLLM 2080 Ti Definitive Edition. [PR #318](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/318)

### v0.3.7-post1 TP2 comparison

The original Muse validation image (`0.3.7-muse-nvfp4-final`) and the early
post1 Muse image ran on the same two 16 GiB T10s with the profiles above.
Both used the official NVFP4 checkpoint, its DFlash2/7 assistant with
FP16 draft KV, Launcher fast mode, decode CUDA Graphs, and prefix caching
disabled. The three shipped profile files provide the target KV type, batch
limit and context settings for both images. Post1 selects Humming for the
Muse NVFP4 W4A16 and W4A4 linear layers through `kernel-config`. Muse NVFP4 KV
uses FlashInfer FA2 on SM75. The dual-stream route uses a 2,048-token prefill
batch and a 64 MiB FlashInfer workspace to fit the two-T10 memory budget.

| Profile | Startup KV tokens old → post1 | 4K/128 old → post1 | 32K/512 old → post1 |
| --- | ---: | ---: | ---: |
| FP8 KV · 1 × 320,000 | 383,988 | 1,031.07 / 163.16 → 1,217.89 / 188.84 | 981.31 / 166.60 → 1,139.12 / 190.25 |
| NVFP4 KV · 1 × 600,000 | 665,786 | 745.34 / 161.50 → 1,220.39 / 188.70 | 445.38 / 128.32 → 1,127.49 / 191.98 |
| NVFP4 KV · 2 × 260,000 | 547,307 → 605,215 | 737.63 / 287.62 → 1,196.84 / 366.02 | 436.80 / 198.79 → 1,076.86 / 347.76 |

Each cell reports prefill / decode in tok/s. Prefill divides total input
tokens by the time from the first request submission until every request
receives its first token. Single-stream decode counts tokens after the
first emitted batch. Dual-stream decode counts both streams between the
later first batch and the earlier last batch, trimming 10% of that interval
up to 250 ms from each end. The 4K/128 results are three-run medians after
warm-up. At 32K/512, the old image used one run for single-stream profiles
and three for dual-stream. Post1 used three runs for FP8 KV and one for each
NVFP4 KV profile. All measured synthetic requests generated the expected
`1 2 3 4` continuation. Startup KV tokens are the allocated capacity.

Post1 correctly identified the color in an image on both single-stream
profiles and red and green in two concurrent requests on the dual-stream
profile. Those requests used `reasoning_effort=low` and a 256-token cap.

The post1 Humming and FlashInfer runs also measured one Python source-review request at a
time on each profile. Each request used 10,240 input tokens and a 128-token
completion cap. Throughput is the median of three runs, and the draft counts
are summed across those runs.

| Target KV profile | Prefill tok/s | Decode tok/s | Accepted / drafted |
| --- | ---: | ---: | ---: |
| FP8 KV · 1 × 320,000 | 1,169.44 | 56.53 | 164 / 1,547 |
| NVFP4 KV · 1 × 600,000 | 1,172.78 | 60.57 | 189 / 1,358 |
| NVFP4 KV · 2 × 260,000 | 1,165.40 | 26.63 | 77 / 2,128 |

### Real tasks on post1 before Humming

This comparison used a Python LRU implementation with tests and
Chinese autumn-city prose. The model chat template produced 201 and 187
prompt tokens respectively. Both tasks used greedy sampling, the template's
default `reasoning_effort=xhigh`, and a 512-token cap. Decode includes
reasoning tokens. Some requests reached the cap while still generating
reasoning. Each row gives three-run medians after warm-up and counts
accepted drafts across those three runs.

| Target KV profile | Task | Prefill tok/s old → post1 | Decode tok/s old → post1 | Accepted / drafted old → post1 |
| --- | --- | ---: | ---: | ---: |
| FP8 KV · 1 × 320,000 | Python LRU | 811.99 → 963.66 | 75.02 → 86.25 | 1,083 / 3,150 → 1,083 / 3,150 |
| FP8 KV · 1 × 320,000 | Chinese prose | 834.75 → 983.39 | 39.74 → 60.75 | 684 / 5,964 → 903 / 4,536 |
| NVFP4 KV · 1 × 600,000 | Python LRU | 817.64 → 949.91 | 74.16 → 95.47 | 1,047 / 3,549 → 1,089 / 3,213 |
| NVFP4 KV · 1 × 600,000 | Chinese prose | 833.64 → 973.41 | 49.40 → 56.65 | 774 / 5,313 → 762 / 5,397 |

The Chat Completions retest used the same prompts, explicit
`reasoning_effort=low`, and a 1,024-token cap. Each KV type used one fixed
pair of 16 GiB T10s across the two images. The Python requests reached the
cap while generating code. The prose requests stopped normally. Each row
gives three-run medians after warm-up, with reasoning tokens included in
decode and draft counts summed across all three runs.

| Target KV profile | Task | Prefill tok/s old → post1 | Decode tok/s old → post1 | Accepted / drafted old → post1 |
| --- | --- | ---: | ---: | ---: |
| FP8 KV · 1 × 320,000 | Python LRU | 805.25 → 962.81 | 117.79 → 135.09 | 2,517 / 3,990 → 2,499 / 4,032 |
| FP8 KV · 1 × 320,000 | Chinese prose | 805.49 → 960.65 | 32.05 → 35.14 | 903 / 13,692 → 837 / 14,910 |
| NVFP4 KV · 1 × 600,000 | Python LRU | 796.16 → 951.07 | 117.91 → 137.15 | 2,445 / 4,368 → 2,451 / 4,368 |
| NVFP4 KV · 1 × 600,000 | Chinese prose | 741.48 → 914.65 | 34.42 → 39.88 | 825 / 13,356 → 912 / 14,490 |

### Unified default-image retest · 2026-12-21

The unified image was built with `./build.sh` and tagged
`vllm-2080ti:0.3.7-post1-unified-default`. TP2 used a same-PCIe-switch T10 pair. The launcher
automatically selected the default image, Humming and the Muse FlashInfer route.
The original Python LRU and Chinese prose prompts used `reasoning_effort=low`,
an output cap of 1,024 tokens, and three measured runs after warm-up. Prefill
and decode include reasoning tokens. Python reached the output cap in all three
runs. Prose stopped normally.

| Profile | Task | Prompt tokens | Prefill tok/s | Decode tok/s | Accepted / drafted |
| --- | --- | ---: | ---: | ---: | ---: |
| FP8 KV · 1 × 320,000 | Python LRU | 201 | 1,060.39 | 135.43 | 2,499 / 4,074 |
| FP8 KV · 1 × 320,000 | Chinese prose | 187 | 1,059.13 | 36.38 | 828 / 13,797 |

The same image passed capacity, token, and image checks for TP2 FP8 KV 320K,
TP2 NVFP4 KV 600K and 2 × 260K, and TP4 NVFP4 KV 2 × 1,048K and 4 × 500K.

### Launch example

Run `./build.sh` at the repository root to build the post1 Muse decode kernels. The launch example uses the current multimodal NVFP4 KV profile and disables prefix caching and enables stats logging to match the benchmark. The 320K profile used for the post1 table is linked from the v0.3.7-post3 tag. Set the profile, local paths and GPU indices, then remove `--print-config` to start the service.

```bash
./launcher.sh --profile muse15-30b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1 --tp-size 2 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 --set DISABLE_LOG_STATS=0 --print-config
```

## 2xT10 · INT4

The profile table uses the post2 image and three-run medians after warm-up. The dual-stream benchmark uses the same 512-token chunk and one-step interval as post1. Under the default 128-token chunk and four-step interval, dual-stream 32K prefill was 1,074 tok/s and the two decode windows ran separately in all three trials.

INT4 uses Humming W4A8 for quantized language projections in prefill and decode. Activations use a dynamic INT8 scale per token. The GEMM uses the packed 4-bit codes with an integer midpoint and a group correction preserves the checkpoint's fractional offsets. INT4 weights retain the group32 INT4 KV global-attention path and FP16 KV sliding-window path. Eligible prefill batches stage the referenced pages in FP16 for FlashInfer. Prefixes longer than the staging budget are split into bounded chunks and merged with float32 base-2 LSE online softmax; decode and ineligible batches use Triton.

| Profile | Context | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: |
| [dflash2-int4kv-1x900K-text-image.env](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.7-post3/profiles/2xT10/muse15-30b/int4/dflash2-int4kv-1x900K-text-image.env) | 1 × 900,000 | 965,414 | 1,349 / 158 | 1,267 / 98 |
| [dflash2-int4kv-2x360K-text-image.env](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.7-post3/profiles/2xT10/muse15-30b/int4/dflash2-int4kv-2x360K-text-image.env) | 2 × 360,000 | 769,909 | 1,163 / 267 | 1,101 / 148 |

With the v0.3.8 segmented path on the 2 × T10 TP2 1 × 1M INT4 profile (DFlash2/7, 32 MiB staging, prefix caching disabled, synthetic ` 1 2 3 4` continuation), 4K/128 prefill measured 2,358 → 2,398 tok/s (+1.7%, within run-to-run noise) and 32K/512 measured 2,456 → 2,441 tok/s (-0.6%, within noise). At 128K/16, prefill rose from 175.3 tok/s (single baseline run) to 1,712.1 tok/s (median of three, 9.77×); at 256K/16 the new path measured 1,225.2 tok/s. Baseline 256K was not measured because the quadratic Triton fallback was already limited to 175.3 tok/s at 128K.

Each W4A16 → W4A8 pair used the same two T10s and the same `meta-models/Muse-Glimmer-1.5-30B-INT4` checkpoint and `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` with DFlash2/7, mixed INT4/FP16 target KV, 1,024-token batch budget, 512-token concurrent prefill cap, and one-step prefill interval. The 900K runs used GPUs 8 and 9. The 2 × 360K runs used GPUs 12 and 13. Both profiles passed the original image checks and all throughput runs matched the expected continuation tokens. The context limits come from startup admission and the allocated KV pool. The throughput tests use the input lengths in the table.

The 2 × 360K retest ran the images one at a time on the same GPUs. Each sample dispatched two independent requests together. The table gives three-run medians after warm-up for both input lengths on 2 × 360K. The earlier 32K/512 test used one warmed run per image and measured 1,077.45 / 137.92 → 1,259.09 / 136.53 tok/s. The 1 × 900K comparison uses the original three-run 4K/128 median and one measured 32K/512 run.

| Profile | 4K/128 W4A16 → W4A8 | 32K/512 W4A16 → W4A8 |
| --- | ---: | ---: |
| 1 × 900K | 1,156.87 / 146.98 → 1,342.50 / 141.79 | 1,096.49 / 94.25 → 1,274.84 / 91.56 |
| 2 × 360K | 989.69 / 241.87 → 1,166.51 / 237.53 | 947.94 / 138.23 → 1,103.17 / 137.87 |

<a id="dflash-prep-seq-lens"></a>

### DFlash exact seq_lens prefetch (opt-in)

The v0.3.8 image includes an opt-in FlashInfer metadata prefetch adapted from [lepoulet1/VLLM-SM75-lepoulet](https://github.com/lepoulet1/VLLM-SM75-lepoulet) commit `7851c990bcb4c087ba85b056b4084b5dc32e12e7` (`docker/sm75/lepoulet/02-preparation-avancee.patch`, Apache-2.0). `VLLM_DFLASH_PREP_SEQ_LENS=0|1|2` defaults to `0` (off). Mode `1` reuses exact `seq_lens` copied to the host on a side stream after the previous decode step; mode `2` also verifies every reused value against the original synchronous read and raises on a mismatch. New, finished or preempted requests, prefill batches, pipeline/data parallelism, PCP and adaptive verification keep the original synchronous path. Enable it with `--set VLLM_DFLASH_PREP_SEQ_LENS=1` (use `2` for verification); the variable is registered in `vllm.envs`.

Controlled A/B on 2 × T10 GPUs 8–9 with the 2 × 16G TP2 `dflash2-int4kv-1x1M-text-image.env` profile (`Muse-Glimmer-1.5-30B-INT4` and `-assistant`, DFlash2/7, FP16 draft KV, decode CUDA Graphs, prefix caching disabled). The baseline is the clean v0.3.8 image at `339292ec1e`; the candidate is the same image plus the patch. Requests use `/v1/completions` with greedy decoding, `ignore_eos`, a fixed prompt from repeated pangram text tokenized through `/tokenize`, one 512-token warm-up request, and medians of three runs at 4K/128 and two runs at 32K/512. Absolute decode here is lower than in the profile table above because prompt content changes draft acceptance; all paths were measured in the same session on the same GPU pair.

| Path | 4K/128 prefill / decode tok/s | Decode | 32K/512 prefill / decode tok/s | Decode | Token parity |
| --- | ---: | ---: | ---: | ---: | --- |
| Baseline (`VLLM_DFLASH_PREP_SEQ_LENS=0`) | 2,847.5 / 175.47 | — | 2,505.4 / 169.83 | — | reference |
| Exact prefetch (`=1`) | 2,861.1 / 211.45 | +20.5% | 2,524.7 / 212.43 | +25.1% | 12/12 exact |
| 3D split-KV attention, 32 segments (evaluated, not integrated) | 2,836.5 / 183.85 | +4.8% | 2,503.2 / 181.53 | +6.9% | 2/12 mismatches |
| Exact prefetch (`=1`) + 3D split-KV, 32 segments | 2,833.1 / 211.58 | +20.6% | 2,501.1 / 212.05 | +24.9% | 2/12 mismatches |

The token-level parity run covered 12 completion cases plus abort handling: a 5,861-token cold prompt, three cached repeats plus a 7,200-token cached prompt, 797-token cold and cached story prompts, a two-turn 5,467-token chat, short and streaming replies, and a post-abort request. Both modes 1 and 2 matched baseline prompt and completion token IDs in all 12 cases; mode 2 logged `DFlash exact seq_lens prefetch verified` with identical output. The fork's `03-attn-dflash-segments.patch` replaces non-causal Triton attention with a 3D split-KV kernel whose FP16 maximum difference from the 2D kernel is 4.88e-4. It changes greedy output: on multi-turn chats the first difference is token 36 of turn 1 and token 28 of turn 2, and 16 segments also changes token 129 of the 5,861-token cold prompt and fails abort handling. Because it adds no throughput over exact prefetch and fails token parity, it is not included in the image.

Mode 2 also verified requests with activation steering enabled (`vllm_xargs`) and a two-stream concurrency run on the validated 2 × 650K profile; sequential, concurrent and sequential-after responses matched the clean baseline token-for-token, and repeated steering requests with the same vector were deterministic across cache states. The helper's standalone CPU check is [`tests/standalone_tests/test_dflash_prep_seq_lens.py`](../tests/standalone_tests/test_dflash_prep_seq_lens.py); it covers mode 1 reuse, mode 2 mismatch rejection, pointer/shape fallback and invalid environment values.

With prefix caching enabled, the clean baseline image itself returned different greedy continuations for the same prompt when cold versus cached (5,861-token prompt first difference at token 33; 797-token story prompt at token 4; repeated cache hits were deterministic). Patch 02 preserved the baseline result for each cache state; it neither introduces nor removes this pre-existing sensitivity. Cached-prompt medians with prefix caching enabled (2 cached runs each, 4,032/4,096 and 32,704/32,768 tokens reused) were:

| Path | 4K/128 cached TTFT / decode tok/s | 32K/512 cached TTFT / decode tok/s |
| --- | ---: | ---: |
| Baseline (`=0`) | 0.157 s / 181.93 | 0.464 s / 181.09 |
| Exact prefetch (`=1`) | 0.156 s / 213.66 | 0.457 s / 212.18 |
| 3D split-KV, 32 segments | 0.154 s / 190.64 | 0.461 s / 190.30 |
| Exact prefetch (`=1`) + 3D split-KV, 32 segments | 0.148 s / 216.18 | 0.450 s / 215.62 |

The rejected 3D-attention patch is kept only as an external evidence artifact, not in the tree.

## 4xT10 · NVFP4

The TP4 profiles support text and image inputs, NVFP4 KV, DFlash2/7, FP16 draft KV and decode CUDA Graphs.

| Profile | Context | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-2x1048K-text-image.env](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.7-post3/profiles/4xT10/muse15-30b/nvfp4/tp4/dflash2-nvfp4kv-2x1048K-text-image.env) | 2 × 1,048,576 | 2,327,459 | 1,394 / 349 | 1,313 / 338 |
| [dflash2-nvfp4kv-4x500K-text-image.env](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.7-post3/profiles/4xT10/muse15-30b/nvfp4/tp4/dflash2-nvfp4kv-4x500K-text-image.env) | 4 × 500,000 | 2,217,312 | 1,465 / 570 | 1,388 / 550 |

### TP2 × PP2

The pipeline used Meta's NVFP4 target and NVFP4 DFlash2/7 assistant, Humming linear layers and FlashInfer FA2 for NVFP4 target KV. The vision encoder runs on the first stage and the draft on the final stage. The 26/26 runs used a same-PCIe-switch 4 × T10 set, and model loading used 7.26 and 5.43 GiB per GPU on the two stages. The 30/22 run used another same-PCIe-switch 4 × T10 set and loaded 7.78 and 4.92 GiB per GPU. The configured per-request limit stays within the checkpoint's native 1,048,576 tokens.

| Context setting | Measured requests | Layer split | KV MiB/GPU | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 × 1,048,576 | 1 | 26/26 | 5,120 | 2,466,104 | 1,552.18 / 161.51 | 1,995.81 / 165.18 |
| 2 × 1,048,576 | 2 | 26/26 | 5,120 | 2,466,104 | 1,607.90 / 247.79 | 1,943.97 / 298.18 |
| 4 × 800,000 | 4 | 26/26 | 7,168 | 3,390,127 | 1,761.84 / 441.89 | 2,031.40 / 480.39 |
| 4 × 900,000 | 4 | 30/22 | 7,936 | 3,785,306 | 1,636.10 / 463.74 | 1,859.51 / 476.58 |

The post2-based image used vLLM 0.34.0, CUDA 13.0, fast mode, `FULL_DECODE_ONLY` CUDA Graphs and FP16 draft KV. Prefix caching was off. The batch budget was 2,048 tokens, with a 512-token concurrent prefill cap every scheduler step. Throughput is the median of three warmed synthetic continuation runs in tok/s. Concurrent throughput is aggregate, with decode measured during the shared decode window.

The shipped [4 × 1,048,576](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.7-post3/profiles/4xT10/muse15-30b/nvfp4/tp2pp2/dflash2-nvfp4kv-4x1048K-text-image.env) and [8 × 500,000](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.7-post3/profiles/4xT10/muse15-30b/nvfp4/tp2pp2/dflash2-nvfp4kv-8x500K-text-image.env) profiles used a same-PCIe-switch 4 × T10 TP4 set, a 1,024-token batch budget and the same post2-based image. The four-stream benchmark used a 256-token cap every scheduler step. All three runs per workload had a shared decode window and matching continuation tokens. The eight-stream profile used the launcher defaults of 128 tokens every four steps. One concurrent run had a shared decode window of 90.859 s and end-to-end completion throughput of 697.42 tok/s. Its prefill rate is estimated from 8 × 128 input tokens divided by the last request’s first-token offset. Both profiles passed image checks at their configured concurrency with zero KV preemptions. Context capacity comes from the allocated KV pool and startup admission check.

| Layer split | KV MiB/GPU | Schedule (tokens / steps) | KV tokens | Input / output | Prefill / shared decode (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32/20 | 8,960 | 256 / 1 | 4,412,983 | 4K/128 | 1,703.57 / 473.59 |
| 32/20 | 8,960 | 256 / 1 | 4,412,983 | 32K/512 | 1,710.20 / 480.44 |
| 31/21 | 8,544 | 128 / 4 | 4,039,238 | 128/8,096 | ≈610 / 710.11 |

## 4xT10 · FP8

The retest used 4 × T10 (TP4 × PP1, same PCIe switch), fast mode, the same patched post2 image, DFlash2/7, FP16 draft KV, and FULL decode CUDA Graphs. Prefix caching was disabled. The batch budget was 1,024 tokens, and timing used `--long-prefill-token-threshold 512 --prefill-schedule-interval 1`. FP8 used the Firworks weights, Marlin W8A16, FP8 KV, and Meta's BF16 assistant. Target and draft loading used 12.68 GiB per GPU. The control used Meta's NVFP4 checkpoint, NVFP4 KV, and the matching NVFP4 assistant, using 7.94 GiB per GPU. [FP8 checkpoint](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8) · [BF16 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)

| Route | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: |
| FP8 1 × 180K | 1,321.38 / 152.25 | 1,266.10 / 154.33 |
| FP8 2 × 90K | 1,287.11 / 257.44 | 1,265.47 / 271.02 |
| NVFP4 2 × 90K | 1,360.85 / 326.91 | 1,304.05 / 339.12 |

We measured three synthetic continuation runs per length after warm-up and checked the emitted tokens. Dual-stream rates are aggregate tok/s, with decode measured during the shared decode window. Both FP8 benchmark configurations passed their image color checks. The TP4 2 × 90K row records a historical test.

The single-request task checks used the Python LRU cache and Chinese autumn prose prompts, low reasoning effort, greedy sampling, and a 1,024-token output budget. Throughput is the median of three warmed runs and decode includes reasoning tokens. Acceptance uses pooled draft counters. All Python runs and all but one NVFP4 prose run reached the output limit.

| Route | Python prefill / decode | Python acceptance | Prose prefill / decode | Prose acceptance |
| --- | ---: | ---: | ---: | ---: |
| FP8 | 975.68 / 95.29 | 53.6% | 957.86 / 28.05 | 5.7% |
| NVFP4 | 1,082.19 / 133.62 | 56.5% | 1,007.96 / 37.54 | 5.6% |

### TP2 × PP2

These runs use the same Firworks FP8 weights and Meta BF16 DFlash2/7 assistant. The vision encoder runs on the first stage and the draft on the final stage. A 29/23 layer split allowed 2,400 MiB of FP8 KV per GPU for single-stream and 2,272 MiB for dual-stream. The table measurements used same-PCIe-switch 4 × T10 sets.

| Context setting | Layer split | KV MiB/GPU | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 720K | 26/26 | 1,536 | 743,600 | 1,589.38 / 111.29 | 1,819.12 / 111.27 |
| 2 × 350K | 26/26 | 1,536 | 703,089 | 1,743.42 / 205.88 | 1,805.14 / 197.92 |
| 1 × 900K | 28/24 | 2,048 | 1,002,351 | 1,551.43 / 110.48 | 1,764.41 / 110.64 |
| 2 × 450K | 28/24 | 2,048 | 960,000 | 1,693.49 / 205.01 | 1,753.60 / 197.18 |
| 1 × 1,048,576 | 29/23 | 2,400 | 1,182,049 | 1,514.40 / 109.63 | 1,703.42 / 110.77 |
| 2 × 525K | 29/23 | 2,272 | 1,077,993 | 1,654.80 / 204.71 | 1,708.87 / 194.79 |

The routes used a 512-token concurrent prefill cap every scheduler step, a 1,024-token batch budget, `FULL_DECODE_ONLY` CUDA Graphs, FP16 draft KV, and prefix caching off. Each throughput figure is the median of three warmed runs in tok/s. Dual-stream prefill is aggregate, and dual-stream decode is measured while both requests are decoding.

The configured context limits passed startup KV admission. The image color checks passed at the configured concurrency. Every benchmark continuation matched its expected token IDs, with zero KV preemptions.
