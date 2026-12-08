# SM75 NVFP4 Marlin MoE GEMM2 FP16 overflow

## Fused SM75 fix

The current Docker build applies the NVFP4 global scale and router weight in the Marlin GEMM2 CUDA epilogue before converting the result to FP16. This path covers bias-free FP16 NVFP4 with FP32 reduction and no atomic accumulation. Credit to jemitoburt for reporting, isolating, and reproducing the overflow. The RTX 2080 Ti measurements below document the original wrapper implementation. [Issue #285](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/285).

On a T10, the built Docker layer passed 15 standalone cases in eager mode and under CUDA Graph replay. The fixture calls the installed wrapper and exercises both signs of the original overflow, multi-expert routing, and cases where the result fits in FP16 only after both factors are applied. [Fused regression fixture](../tests/standalone_tests/nvfp4_marlin_epilogue.py).

The four-T10 A/B used Qwen4-35B-A3B NVFP4, single-stream 1M, FP8 KV, DFlash2 n=7, TP4/DCP2, and CUDA Graph with HCSP disabled. Both versions used identical prompts and emitted identical token sequences with 100% draft acceptance. Each value is the median of six warmed requests, in tok/s.

| Test | Prefill stock → fused | Decode stock → fused |
|---|---:|---:|
| 4K/128 | 3,356 → 3,326 (−0.9%) | 346 → 343 (−0.8%) |
| 32K/512 | 3,177 → 3,157 (−0.6%) | 308 → 305 (−0.8%) |

## Original RTX 2080 Ti investigation

### Environment

- Two RTX 2080 Ti GPUs with 22 GiB each, SM75, NVLink NV2, TP2/PP1/DCP1, and 200/180 W power limits. Xeon E5-2682 v4 with 32 GiB host RAM.
- Ubuntu 26.04.1 LTS, NVIDIA 595.112.07, PyTorch 2.14.0+cu130, and CUDA toolkit 13.0.88.
- vLLM 2080 Ti Definitive Edition by weicj. Tested fork commits were v0.3.4 `886c43d674142981ba15d7b40add1d83ac680053` and v0.3.5 `fef96f62ac56393149fa7250606248bdf07da4c5`, both based on upstream vLLM 0.34.0 at `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`.
- RadixArk/Qwen4-35B-A3B-NVFP4 at `7d83fac3c8f038eebf69d6373e332853fb5001a7`. RadixArk/Qwen4-35B-A3B-Dflash2 at `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`. NVFP4 W4A16 Marlin, FP16 activations, FP8 target KV, and FP16 draft KV.
- Local changes include the shared host IQ4_NL Engram, read-only mmap prefault, direct-I/O checkpoint loader, and isolated tracing. Those changes are separate from the proposed Marlin patch. The full-model reproduction uses these local changes. [Fork](https://github.com/weicj/vLLM-2080Ti-Definitive) · [Upstream source and license](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca).

## Reproduction and localization

A 38,062-token coding-agent conversation repeatedly generated the same token sequence (`ductductduct...`) and NaN target logits. It reproduced with autoregressive decoding, DFlash2/3, greedy sampling, zero prefix-cache hits, and both tested GDN prefill implementations (legacy FlashQLA and Triton/FLA). It also reproduced on v0.3.5. Direct engine tests caught the first invalid scores before sampling, so the client and reasoning parser are unnecessary to reproduce the corruption. Short arithmetic and a separate 32K continuation control produced finite scores.

The first invalid values arose during prefill chunk 12, layer 36, TP rank 1, prompt position 27,024. Positions and layer indices are zero-based. The first failing route selected expert 8, channel 3. The second routed-expert Marlin GEMM produced 3,002 positive and 3,188 negative infinities with finite observed activation, FP32 global scales, and FP32 routing inputs. Rank 0's GEMM output was finite. The TP sum propagated the infinities, and later recurrent state carried the corruption into subsequent chunks. A full raw target-logit row contained 248,320 NaNs before sampling.

| Tensor | Shape | Dtype | NaN | +Inf | −Inf |
|---|---|---|---:|---:|---:|
| Layer 36 MoE input | 2,112 × 2,048 | FP16 | 0 | 0 | 0 |
| Layer 36 MoE output | 2,112 × 2,048 | FP16 | 0 | 3,390 | 3,633 |
| Final target logits | 1 × 248,320 | FP16 | 248,320 | 0 | 0 |

The layer-36 MoE output counts are from the boundary trace after combining the routed branch into the MoE output, while 3,002 positive and 3,188 negative infinities are from the focused rank-local GEMM2 trace. Rank 0's routed GEMM2 output was finite before TP reduction. The counts come from separate traces and different tensor boundaries.

With the candidate, the previously failing lane returned a scaled value of −1,107 at global scale 0.015625. Dividing the corrected scaled value by its scale implies an unscaled accumulator near −70,848, beyond FP16's finite range. The trace did not capture that accumulator directly. A layer-36-only change cleared that layer and exposed a separate layer-37 MoE overflow on the same input. The all-layer correction eliminated observed non-finites on both TP ranks.

## Original wrapper workaround

In the affected FP16 NVFP4 weighted epilogue, the kernel rounds the unscaled FP32 accumulator to FP16 and then multiplies by a folded router weight and global scale. The overflow happens at the first conversion. The original workaround used the existing unweighted GEMM2 branch, which applies the FP32 global scale before the conversion, then applies the FP32 router weight outside GEMM2. GEMM1, other activation dtypes and quantizations, input-side weighting, expert maps and biased experts stay on their original paths.

The independent real-arithmetic reference is `((A @ W_dequantized) + bias) * router_weight`. In the investigated bias-free path, `bias=0`. The workaround changed the Python wrapper’s selection of the existing CUDA epilogue path. The two orderings are algebraically equivalent in exact arithmetic. The corrected split introduces an intermediate FP16 rounding after scaling and keeps the routed result 16-bit. If the weight-scaled intermediate itself exceeds the finite FP16 range, external router weighting cannot recover it even when the mathematically weighted result fits. A fused follow-up could apply both factors to the FP32 accumulator and narrow once.

PR #33972 moved the unfused scale ahead of conversion and left the weighted NVFP4 branch folded. Issue #48895 discusses a related bias-ordering problem and a separate reproducer dtype mismatch. Our case uses valid FP32 top-k weights and no expert bias. Open PR #66901 proposes external weighting for the bias-ordering issue. The reviewed upstream main revision `26b69837e5a0b0b21d89ea036f596d2276e897c2` still has the folded ordering. Related Turing NVFP4 reports include #33461 and #33560. Issue #45212 tracks missing input scales, a separate source of infinities. [PR #33972](https://github.com/vllm-project/vllm/pull/33972) · [Issue #48895](https://github.com/vllm-project/vllm/issues/48895) · [PR #66901](https://github.com/vllm-project/vllm/pull/66901) · [Issue #33461](https://github.com/vllm-project/vllm/issues/33461) · [Issue #33560](https://github.com/vllm-project/vllm/issues/33560) · [Issue #45212](https://github.com/vllm-project/vllm/issues/45212) · [Reviewed main kernel](https://github.com/vllm-project/vllm/blob/26b69837e5a0b0b21d89ea036f596d2276e897c2/csrc/moe/marlin_moe_wna16/marlin_template.h).

## Results

| Run | Result |
|---|---|
| v0.3.4 autoregressive stock | NaN logits, including a completely invalid raw-logit row |
| v0.3.4 DFlash2/3 stock | Reproducible NaN logits |
| v0.3.5 autoregressive stock | NaN metric increment and 32 repeated generated tokens |
| v0.3.4 layer-36 candidate | Layer 36 finite, a separate layer-37 overflow remained |
| v0.3.4 all-layer candidate, autoregressive | All traced prefill activations and all 248,320 final logits finite on both ranks |
| v0.3.4 all-layer candidate, DFlash2/3 | All traced prefill activations and all 248,320 final logits finite on both ranks |

The isolated candidate's 15 requests had zero corrupt-request increments. Seeded exact replays returned valid parsed tool actions. The test intentionally left those actions unexecuted. Arithmetic, 32K deterministic continuation, tool-call argument verification, and tool continuation passed. Engram residency was 100% and swap writes stayed unchanged.

## Vision and independent 96K requests

The v0.3.4 release candidate and its fresh stock control both passed native image understanding, English and Czech OCR, multiple images, screenshot reading, image-derived tool calling and continuation, mixed text/image serving, and client cancellation. At two and four concurrent populated 96K conversations the corrected backend returned all six requested answers, with 4.50 and 5.64 seconds of common decode. Stock returned all six with 4.90 and 5.58 seconds of common decode. Both had zero observed preemptions and corrupt-request increments. The production metrics detect NaNs, while the incident-only boundary trace above checked every raw score for both NaN and infinity. Per-request output lengths differ in these free-generation cohorts.

## Coding and exact DFlash2/7 replay

The minimal patch and stock each completed three small FAST coding fixtures. Stock passed 3/3. The corrected run passed 2/3. The failing solution accepted non-ASCII digits in a parser with an ASCII-only requirement. Its deterministic downstream unit test failed without a NaN counter increment. This is a release-screen regression on one model output pair, separate from the compiled numerical fix. The exact 38,062-token input ran on the corrected DFlash2/7 backend with zero prefix-cache hits, all 495 reported top-logprob entries finite, and a valid parsed tool action. The benchmark left that action unexecuted.

## Long-context control

The corrected DFlash2/3 LONG profile retrieved all expected values from a cold 262,186-token prompt. It generated 116 tokens with 162.44 s time to first token, no observed preemptions, and no corrupt-request increments. Packed Engram residency was 100% before and after the request.

## Matched serving measurements

| Profile | Input / output | Prefill tok/s | Decode tok/s | E2E tok/s | Power match |
|---|---:|---:|---:|---:|---|
| MULTI Vision DFlash2/3 | 4,096 / 128 | 3,177.23 → 3,053.98 (-3.88%) | 240.62 → 234.64 (-2.48%) | 70.43 → 67.98 (-3.48%) | 200/180 W |
| MULTI Vision DFlash2/3 | 32,768 / 512 | 2,982.10 → 2,867.33 (-3.85%) | 210.34 → 206.08 (-2.03%) | 38.16 → 36.81 (-3.52%) | 200/180 W |
| MULTI Vision DFlash2/3 | 100,000 / 512 | 2,718.78 → 2,617.40 (-3.73%) | 196.87 → 193.04 (-1.94%) | 13.00 → 12.53 (-3.61%) | 200/180 W |
| FAST DFlash2/7 | 4,096 / 128 | 2,705.91 → 2,644.72 (-2.26%) | 422.09 → 415.26 (-1.62%) | 70.52 → 69.00 (-2.15%) | 200/180 W |
| FAST DFlash2/7 | 32,768 / 512 | 2,221.38 → 2,177.79 (-1.96%) | 376.65 → 370.59 (-1.61%) | 31.78 → 31.17 (-1.93%) | 200/180 W |

Each row shows stock → corrected and percent change after a warm-up. Input IDs and output counts match across the pair. There was one measured trial per workload size, so these results establish no statistical significance. The five 200/180 W pairs measured 1.96–3.88% lower effective prefill throughput, 1.61–2.48% lower decode throughput, and 1.93–3.61% lower end-to-end throughput. DFlash2 acceptance in the synthetic continuations was 99.8–100% on both variants.

### FAST 100K with thermal intervention

The watchdog varied GPU 1’s effective cap between 160 and 180 W on each side.

| Profile | Input / output | Prefill tok/s | Decode tok/s | E2E tok/s | Power |
|---|---:|---:|---:|---:|---|
| FAST DFlash2/7 | 100,000 / 512 | 2,009.27 → 1,992.31 (-0.84%) | 339.47 → 340.45 (+0.29%) | 9.99 → 9.90 (-0.81%) | 160–180 W on GPU 1 |


For two and four independent 96K requests, aggregate decode was 120.05 → 115.72 and 145.50 → 140.34 tok/s. Aggregate end-to-end was 9.14 → 8.20 and 10.95 → 10.35 tok/s. These are descriptive rates from free-generation cohorts with unequal output counts. The two-agent runs also crossed the thermal cap change. All expected retrieval answers passed.

Stock FAST completed three correct tasks in 39.02 s. Corrected FAST completed two correct tasks in 27.72 s across the three attempts. Per-task engine decode was 210.41 → 189.78 tok/s for money, 190.68 → 174.76 for inventory SQL, and 168.53 → 188.56 for React. The paired attempts generated different token counts. Draft acceptance ranged from 34.2–46.4% on stock and 36.5–41.1% on corrected FAST.

Peak sampled GPU memory in MiB was 21,788/21,796 stock and 21,786/21,790 corrected for Vision, and 21,502/21,502 stock and 21,510/21,510 corrected for FAST. The lowest available host RAM across workloads was about 19.8 GiB. Workload stages held 100% IQ4_NL Engram residency with zero additional swap writes.

## Standalone compiled-kernel reproduction

The original [standalone regression fixture](../tests/standalone_tests/nvfp4_marlin_gemm2_overflow.py) reproduced both signs of overflow on a single SM75 GPU using the compiled `moe_wna16_marlin_gemm` operator from the same upstream base image. No model or conversation is required. The fixture uses finite FP16 activations, constant NVFP4 expert weights, FP8 block scales, and FP32 global and routing weights. A separate dequantized FP32 matrix multiply supplies the reference. The synthetic GEMM has K=256, N=2,048, group size 16, block size 8, uniform E2M1 weight +6, E4M3 block scale 128 and checkpoint global scale 2⁻¹³. FP16 activation rows are constant 64, −64, 8 and −8. FP32 routing weights are 0.75, 0.5, 0.625 and 0.375. The FP16 Marlin preprocessing makes the effective epilogue global scale 0.015625. The reference multiplies the FP32 dot product of the dequantized weights by the FP32 router weight.

| Row | Unscaled accumulator | Stock non-finite elements | Corrected and FP32 reference |
|---|---:|---:|---:|
| Positive overflow | 98,304 | 2,048 positive infinities | 1,152 |
| Negative overflow | −98,304 | 2,048 negative infinities | −768 |
| Positive control | 12,288 | 0 | 120 |
| Negative control | −12,288 | 0 | −72 |

Each row has 2,048 output channels. The maximum absolute error against the FP32 reference was zero. In this small fixture the stock and corrected CUDA-event loop timings were 94.2 and 108.8 µs per call, including dispatch and output allocation. The matched serving results are reported above. Run from the repository root in the stock CUDA-enabled vLLM 0.34.0 environment with one SM75 GPU visible.

```bash
python3 tests/standalone_tests/nvfp4_marlin_gemm2_overflow.py
python3 tests/standalone_tests/nvfp4_marlin_gemm2_overflow.py --arithmetic-only
```

The first command calls the actual compiled `ops.moe_wna16_marlin_gemm` directly for both epilogue paths. It now also checks three experts and top-k two with expert-sorted dispatch and token-major output rows. This case uses expert choices `(2, 0), (1, 2), (0, 1)` and signed expert scales to distinguish rows. It expects `96, 144, 36, -240, 48, -24` across the six routes. A separate case documents the remaining overflow limitation with an effective epilogue scale of 1 and routing weight 0.125. The CPU command checks the arithmetic, expected route values and limitation without using the GPU. The CPU checks ran for this contribution. The original signed-overflow fixture and CUDA-event timings were measured earlier on SM75.

The verified full-model input cannot be publicly shared. The standalone fixture requires no checkpoint, conversation, Engram table, or multi-GPU setup. Source and derivative files retain Apache-2.0 attribution to upstream vLLM and credit to vLLM 2080 Ti Definitive Edition by weicj.

## Coding follow-up

The original money-parser result differed between the two runtimes. Stock used ASCII digit comparisons. Corrected used `str.isdigit()` and then `int()`, so it accepted full-width decimal digits. The original measurements had a GPU power-cap mismatch. Neither run incremented the corrupt-request counter.

We repeated the unchanged fixture with identical initial request bodies within each seed pair, cold initial prompts, fresh workspaces, and GPUs sampled at 200/180 W. Stock passed five of five paired attempts. Corrected passed three of five. Both passed at the original seed. One corrected failure used Unicode-aware regex digit matching and exhausted the six-turn allowance. The other rejected Unicode digits and accepted a missing integer part in `.2`. All ten attempts recorded zero corrupt-request increments. These are agent-generated implementation choices observed in a small repeat screen at temperature zero.

We then ran the same pre-existing 24-task suite once per runtime. Both finished 19 tasks correctly. Stock produced 19 passing patches and corrected produced 20, including one passing patch whose tool session did not finish. Each runtime completed one case that the other missed. Task time totaled 255.37 s on stock and 273.20 s on corrected. The watchdog temporarily reduced the second GPU cap to 160 W during different portions of the suites, so those totals are descriptive. Both had zero corrupt-request increments and 100% measured Engram residency. The suite showed no aggregate drop in correct and complete tasks in this run. The focused result still leaves uncertainty about the frequency of parser implementation mistakes.

| Coding check | Stock | Corrected |
|---|---:|---:|
| Original small FAST suite | 3/3 | 2/3 |
| Money-parser repeats | 5/5 | 3/5 |
| Archived suite, correct and complete | 19/24 | 19/24 |
| Archived suite, passing patches | 19/24 | 20/24 |
| Archived suite, total task time | 255.37 s | 273.20 s |

## Production deployment

Live acceptance completed on December 8, 2026 at 14:03:27 UTC. All four daily Qwen4 profiles share the corrected module. The live text MULTI check verified the mounted module, authenticated API readiness and model discovery, and an arithmetic answer. It recorded 100% Engram residency with zero additional swap writes. The watchdog and independent interlock were healthy. The deployment retained the stock module and a managed rollback procedure. Vision and the other profile capabilities were covered by the earlier guarded qualification.

## Limitations

The full-model replay used local Engram and loader modifications. These are outside this patch and are unnecessary for the standalone reproduction. The original compiled fixture was measured on SM75. Applicability to other GPU architectures requires verification. The external weighting path introduces intermediate FP16 rounding and can still overflow on a scaled intermediate. The separate vLLM bias-related issue shares the epilogue but has a different trigger. Coding output varies even under matched settings, and these fixture counts do not establish coding-quality equivalence.

AI-assisted investigation, implementation, and testing were used. The numerical results were measured on physical RTX 2080 Ti hardware.
