# Qwen4 35B-A3B 4 × T10 Experimental Routes

Language: English | [简体中文](qwen4-35b-a3b-4xt10-experiments.zh-CN.md)

[Back to Qwen4 profiles](../profiles/qwen4-35b-a3b/README.md) · [Profile guide](../profiles/README.md)

## DSpine2 comparison (FP8, 4x16G)

- Draft math follows Tencent's Apache-2.0 reference at `63d70e56a381c0e11c648a1a57746f9bbdb273a7`. The profile requires 4 × T10 16 GiB, TP4, DCP1, PCIe P2P under one switch, `MODE=fast`, single-sequence text-only serving, FP8 target KV, FP16 draft KV, seven greedy proposals, disabled prefix caching and FULL decode CUDA Graph. The target is `Qwen4-35B-A3B-FP8`; select `Qwen4-35B-A3B-DSpine2-b8` (revision `e7ec19cd8be5e94168ba24c5403c9edcafe2aff4`) as the draft, or supply it with `SPECULATIVE_MODEL`/`--speculative-model`. The route accepts up to 131,072 tokens and rejects unsupported configurations before launch.
- Same v0.3.7-post3 runtime, 4 × T10 16 GiB, one PCIe P2P switch, 4,096-token chunks, FP8 target KV, FULL decode CUDA Graph, text-only single sequence, prefix caching disabled and seven greedy proposals. Synthetic continuation uses the full prompt length; 4K/128 is the median of three runs, 32K/512 and 100K/512 are one run, warm-up excluded. Synthetic outputs match the autoregressive and DFlash2 controls byte for byte.

| Workload | DSpine2 decode tok/s | DSpine2 acceptance | DFlash2 decode tok/s | DFlash2 acceptance | Autoregressive decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Synthetic 4K/128 | 285.10 | 8.00 | 378.99 | 8.00 | 76.41 |
| Synthetic 32K/512 | 283.08 | 8.00 | 382.84 | 8.00 | 75.47 |
| Synthetic 100K/512 | 289.76 | 8.00 | 390.52 | 8.00 | 75.19 |
| Python LRU | 180.17 | 4.76 | 237.87 | 4.69 | 58.05 |
| Python CSV | 168.14 | 4.40 | 205.31 | 4.03 | 78.64 |
| Python schedule | 181.04 | 4.78 | 236.05 | 4.65 | 78.65 |
| Chinese prose ferry | 73.65 | 1.87 | 82.43 | 1.56 | 77.92 |
| Chinese prose library | 72.22 | 1.85 | 85.18 | 1.62 | 77.93 |
| Chinese prose repair | 70.38 | 1.80 | 79.84 | 1.51 | 77.97 |

- Python tasks returned 1,024 tokens each. Prose tasks returned 712, 744 and 725 tokens for DSpine2, and 709, 809 and 684 tokens for DFlash2. Python and prose outputs are not byte-identical across routes because target numerics differ; acceptance is reported separately from throughput. DSpine2 acceptance remains higher than DFlash2 on every Python and prose task, but its draft overhead still makes decode slower than DFlash2 on every measured workload. DFlash2 remains the faster route; DSpine2 is experimental and not promoted over it.
- The draft path was optimized relative to the route's initial measurement (277.13 tok/s at 4K/128): staging and GDN history updates were fused, QSA dequantization uses a 256-entry FP8-to-FP16 lookup table, Split-K uses tuned block sizes, and the QSP core projection is shared locally. Per-cycle verification cost fell by about 0.66–0.87 ms (2.49–3.28%) across the measured workloads. Synthetic throughput rose 2.9% at 4K/128; Python LRU rose 0.9% and Chinese prose library rose 4.0%. Python CSV, prose ferry and prose repair measured lower throughput than the initial route run because their acceptance differs from that run, even though cycle time is lower; acceptance still stays above DFlash2 on each task.
- Prefill on the optimized DSpine2 synthetic workloads was 6316.7 tok/s at 4K/128, 3301.5 tok/s at 32K/512 and 2977.2 tok/s at 100K/512. The DFlash2 control measured 6368.27, 3308.35 and 2983.99 tok/s; the autoregressive control did not enable HC sequence parallel, so its prefill is not directly comparable.
- Capacity validation: one request with 130,560 input tokens and 512 output tokens filled the 131,072-token window. It reached first token after 44.92 s, with 2906.8 tok/s prefill, 269.55 tok/s decode, acceptance 7.98 and zero preemptions. Startup allocated 206,861 KV tokens; target and draft CUDA Graphs captured successfully in about two seconds.

## DCP1 QSA optimization experiment

- An early four-GPU FP8 DCP1 experiment used a single 245,760-token window. One 32K/512 run per setting measured 2,848 tok/s prefill with both QSA optimizations disabled and 5,322 tok/s with both enabled. At that time the 220K profile defaulted to both optimizations off; this changed with the default injection described below. [#279](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/279)

## SM75 QSA prefill defaults and off/on evidence

- The launcher now injects `VLLM_SM75_QSA_INDEXER_CUBLAS=1` and `VLLM_SM75_QSA_ATTN_CUDA=1` for QSA model families (the runtime kernels keep their SM75/FP16/shape guards): `MODEL_FAMILY=qwen4` routes (`Qwen4ExpForConditionalGeneration` / `qwen4_exp`, including Qwen3.8-Flash-Next) receive both flags even though the launcher never sets `QWEN4_SM75_TUNING` for that family, and `MODEL_FAMILY=qwen4_moe` routes receive them where the launcher sets `QWEN4_SM75_TUNING=1` (fast-mode tuned TP4 FP8/NVFP4 DCP1/DCP2 and DSpine2 routes, plus the tuned TP2 and TP2 × PP2 routes). Non-QSA families such as `qwen35` are not injected. Previously the flags were injected only for tuned TP2 routes or FP8 T10 DCP2 static-KV profiles, so tuned TP4 DCP1/DSpine2 routes and Qwen4Exp routes fell back to the Triton FP32 FMA prefill kernels.
- **Qwen3.8-Flash-Next runtime scope:** for `qwen4` (`Qwen4Exp`), the effective injected kernel is the QSA attention WMMA path (`VLLM_SM75_QSA_ATTN_CUDA`). `VLLM_SM75_QSA_INDEXER_CUBLAS` is currently a no-op for that architecture because the runtime `tune_sm75` gate in `models/qwen4_exp/nvidia/qsa_indexer.py` accepts only `Qwen4MoeForConditionalGeneration`; both flags are injected to keep one policy for all QSA routes. Promoting indexer cuBLAS to `Qwen4Exp` requires a separate runtime/vLLM source change and new measurements. This PR does not modify runtime/vLLM model code and did not run a new Qwen3.8-Flash-Next runtime A/B; its existing profile measurements used the manual attention-flag export.
- **DCP2 scope:** FP8 DCP2 static-KV routes (TP4 `1x850K`/`2x360K`/`3x200K`) already received both flags before this change through `QUANTIZATION=fp8 && is_qwen4_t10_dcp2_static_kv_profile`; their default behavior is unchanged. The NVFP4 TP4 DCP2 profile (`4x262K`) was not covered by that FP8-only condition and now receives the default injection like other `QWEN4_SM75_TUNING=1` routes; the launcher schema tests cover FP8 DCP2 `1x850K` and NVFP4 DCP2 injection. The off/on measurements below cover FP8 DCP1 220K + DFlash2 and FP8 DCP1 131K + DSpine2, and the dedicated **FP8 DCP2 3 × 200K stability A/B** subsection at the end covers prefill, fixed-prompt output, 32K quality suite and 3 × 200K concurrency (PASS, no functional divergence). NVFP4 DCP2 `4x262K` and Qwen3.8-Flash-Next remain schema/injection-tested only; DCP2 `1x850K`/`2x360K` were not part of the fresh GPU A/B.
- Explicit user settings are preserved. To fall back to the Triton prefill kernels for a run, disable both flags, either with exported environment variables or with `--set`:

```bash
./launcher.sh --profile qwen4-35b-a3b/experimental/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x220K-text-image-dcp1.env \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --speculative-model /path/to/Qwen4-35B-A3B-DFlash2 \
  --gpu-devices 10,11,12,13 --tp-size 4 --mode fast \
  --set VLLM_SM75_QSA_INDEXER_CUBLAS=0 --set VLLM_SM75_QSA_ATTN_CUDA=0
```

  Non-QSA families do not receive the default injection, and Qwen4Moe non-tuned routes keep their existing behavior. Launcher schema tests in `tests/standalone_tests/launcher_profile_schema.sh` cover FP8/NVFP4 DCP1/DCP2, DSpine2, Qwen3.8-Flash-Next (`MODEL_FAMILY=qwen4` without `QWEN4_SM75_TUNING`), explicit `=0` overrides, non-QSA families, and non-fast Qwen4Moe routes.
- **Measured DCP1/DSpine2 route and method (2026-12-29):** `Qwen4-35B-A3B-FP8` on 4 × T10 16 GiB (GPU 10–13), TP4 × DP1 × PP1, DCP1, FP8 target KV, 4,096-token chunks, single sequence, RAM Engram, `--mode fast`, runtime image `vllm-2080ti:0.3.8-vllm0.34.0`. Drafts were `Qwen4-35B-A3B-DFlash2` for the 220K profile (`dflash2-fp8kv-1x220K-text-image-dcp1.env`) and `Qwen4-35B-A3B-DSpine2-b8` for the 131K text-only profile (`dspine2-fp8kv-1x131K-text-only.env`). The prefill gate used chat completions with `enable_thinking=false`, temperature 0, `max_tokens=24`, one warm-up and two measured runs per length (4K/32K/130560 target tokens; 4,119/32,791/130,583 actual prompt tokens), TTFT from request start to first token, and prefill throughput = prompt tokens / TTFT. Values are medians of the two measured runs; off runs passed explicit `=0` for both flags, and on runs used the default `=1`.
- **Prefill throughput and TTFT:**

| Route | Length | OFF tok/s | ON tok/s | Change | OFF TTFT | ON TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 DCP1 220K + DFlash2 | 4K | 3,327.6* | 5,238.0 | +57.4% | 2.003 s* | 0.795 s |
| FP8 DCP1 220K + DFlash2 | 32K | 3,093.9 | 4,827.0 | +56.0% | 10.626 s | 6.794 s |
| FP8 DCP1 220K + DFlash2 | 130K | 2,825.9 | 4,547.7 | +60.9% | 46.237 s | 28.716 s |
| FP8 DSpine2 131K + DSpine2-b8 | 4K | 4,601.4 | 4,814.6 | +4.6% | 0.899 s | 0.858 s |
| FP8 DSpine2 131K + DSpine2-b8 | 32K | 3,101.1 | 4,866.4 | +56.9% | 10.605 s | 6.738 s |
| FP8 DSpine2 131K + DSpine2-b8 | 130K | 2,848.0 | 4,681.1 | +64.4% | 45.851 s | 27.896 s |

  `*` FP8 4K off had one cold/contended run at 1,270.5 tok/s (3.242 s TTFT) and one at 5,384.6 tok/s; on measured 4,677.3 and 5,798.7 tok/s. The earlier pre-reboot 4K off/on comparison was 5,290.7 → 5,640.9 tok/s. Re-run FP8 ON medians and 130K OFF median matched the pre-reboot values within about 1–2%; the 32K OFF median was 4.9% lower because one of its two runs was slower. The host had concurrent CPU load and unrelated services on GPUs 0/1/4/5 during samples; GPUs 6–9 were idle in the measurement snapshots, so treat the 4K numbers and small percentage differences as indicative.
- **Quality and limitations:** With a fixed midpoint needle prompt (`LONGCTX7`), both routes returned token-identical `LONGCTX7` at 4K/32K/130K between off and on (3/3 fixed-prompt checks passed on each side). The 32K quality suite (7 task categories × 2 greedy runs, `max_tokens=64`) matched exactly off vs on for open continuation, factual QA, Chinese QA, needle, and instruction format (FP8 open continuation 64/64 tokens; DSpine2 64/64). Remaining differences were formatting or near-ties, not factual/needle errors: code generation diverged only in docstring blank-line whitespace (FP8 token 33/64, DSpine2 token 31 on run 2); `tool_json` returned equivalent JSON with different whitespace/fencing (DSpine2 on wrapped it in a `json` fence; first-token top-2 logprobs were a triple-backtick fence at −0.751 vs `{"` at −0.876, while off was `{"` at −0.118 vs `{` at −2.493); and a separate 32K open-ended continuation prompt flipped a near-tie (FP8 shared `#` then `# Reversing a List...` vs `# Python Function: reverse_list...`; DSpine2 off opened with a Python code fence, on with `# Reversing a List...`; both answers were semantically equivalent). The FP8 prefill-gate needle check was 6/6 on and 5/6 off (one 130K nonce miss in the tool; fixed-prompt checks were 3/3 plus 2/2 quality-suite needle checks), and 6/6 on both sides for DSpine2. Greedy sampling is not bitwise deterministic across repeated runs, and these kernels can expose near-tie formatting flips; do not rely on token-identical open-ended output as a regression criterion.
- **Evidence:** Persistent host path `/home/max/results/vllm-longctx-20261229/` (`summary.md`, raw `*-chat-prefill.json`, `*-quality*.json`, compare JSON, launch logs, `system-during-*.txt`); local copy `/tmp/vllm-longctx-evidence/20261229-persistent/`. PR [#371](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/371).

### FP8 DCP2 3 × 200K stability A/B (2026-12-29)

- **Route and method:** `Qwen4-35B-A3B-FP8` + `Qwen4-35B-A3B-DFlash2` on GPUs 8–11 (4 × T10 16 GiB), TP4 × DP1 × PP1, **DCP2**, FP8 KV, profile `qwen4-35b-a3b/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-3x200K-text-image.env` (static KV, 200K context, 0.96 GPU util, max batched tokens 4,096), RAM Engram, `--mode fast`, runtime image `vllm-2080ti:0.3.8-vllm0.34.0`. Run `dcp2-sm75prefill-ab-20261229T1613Z` (16:13:37Z–16:39:48Z, port 18081) used the core tree of candidate branch `perf/qwen4-sm75-prefill-routes` equal to PR #371 head `13cffe8068`. Off passed explicit `=0` for both QSA flags; on used the default injection (`=1`); container env read-back confirmed `VLLM_QWEN4_SM75_TUNING=1` with flags `0/0` (off) and `1/1` (on). Prefill gate: one warm-up + two measured runs per length, temperature 0, `max_tokens=24`, `LONGCTX7` needle.
- **Prefill throughput and TTFT (medians; actual prompt tokens 4,119/32,791/130,583/199,895):**

| Route | Length | OFF tok/s | ON tok/s | Change | OFF TTFT | ON TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 DCP2 3 × 200K + DFlash2 | 4K | 3,392.3* | 4,891.0 | +44.2%* | 2.583 s* | 0.876 s |
| FP8 DCP2 3 × 200K + DFlash2 | 32K | 5,062.2 | 5,114.6 | +1.0% | 6.478 s | 6.412 s |
| FP8 DCP2 3 × 200K + DFlash2 | 130K | 4,210.5 | 4,776.0 | +13.4% | 31.045 s | 27.349 s |
| FP8 DCP2 3 × 200K + DFlash2 | 200K | 4,027.4 | 4,533.3 | +12.6% | 49.634 s | 44.107 s |

  `*` OFF 4K run 1 was cold (922.9 tok/s; run 2 5,861.6 tok/s vs ON warm runs 3,936.0 and 5,846.0 tok/s), so 4K is noisy and effectively parity on warm runs. Both sides passed 8/8 prefill requests with 8/8 needle hits and 0 request errors.
- **Stability checks:** Fixed-prompt output check (same prompt hashes off/on) was exact on 4/6 cases: needle 4K, 130K, 200K and 200K continuation (64 tokens). Differences were formatting/heading near-ties: 32K needle returned `LONGCTX7` off vs `**LONGCTX7**` on (first diff 0; needles passed both sides, 4/4 each); 32K continuation differed from token index 1 (`# Reversing a List in Python…` vs `# Python Function: reverse_list…`, both valid Python). The 32K quality suite (7 categories × 2 greedy runs, `max_tokens=64`) had 14/14 valid outputs per side; `code_generation`, `factual_qa`, `needle`, `chinese` and `instruction_format` were token-identical across all off/on/self comparisons, while `open_continuation` showed heading/docstring near-ties (first-token `#` logprob off −0.306/−0.169 vs on −0.045/−0.206) and one `tool_json` ON run wrapped the same JSON payload in a ```` ```json ```` fence (` ``` ` −0.673 vs `{"` −1.454; off `{"` −0.271). Three concurrent ~199.5K requests: 3/3 needles each side, 0 errors, all outputs `LONGCTX7`; wall time improved 159.667 s → 132.656 s (−16.9%). Monitor recorded 0 GPU 8–11 overlap events, min MemAvailable 83.3 GiB, and GPUs 8–11 returned to 0 MiB/0% after both containers stopped.
- **Evidence:** `/home/max/results/vllm-longctx-20261229/dcp2-sm75prefill-ab-20261229T1613Z/REPORT.md` (raw off/on JSONs, logs, monitor log, `MANIFEST.sha256`); summary section in `/home/max/results/vllm-longctx-20261229/summary.md`; harness `tools/dcp2_stability_ab.sh`.
- **Scope limits:** The A/B covers FP8 DCP2 3 × 200K only. NVFP4 DCP2 `4x262K` and Qwen3.8-Flash-Next injection are covered by launcher schema tests only, not a fresh GPU A/B; DCP2 `1x850K`/`2x360K` and DCP1/DSpine2 were not rerun in this DCP2 A/B. Greedy sampling is not bitwise deterministic at near-ties.
