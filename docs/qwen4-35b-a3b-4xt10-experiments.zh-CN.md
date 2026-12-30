# Qwen4 35B-A3B 4 × T10 实验路线

[English](qwen4-35b-a3b-4xt10-experiments.md) · 简体中文

[返回 Qwen4 Profile](../profiles/qwen4-35b-a3b/README.zh-CN.md) · [Profile 指南](../profiles/README.zh-CN.md)

## DSpine2 对比（FP8，4x16G）

- 草稿计算改写自 Tencent 的 Apache-2.0 参考实现，提交为 `63d70e56a381c0e11c648a1a57746f9bbdb273a7`。该配置要求 4 × T10 16 GiB、TP4、DCP1、同一 PCIe 交换芯片内 P2P、`MODE=fast`、单路纯文本服务、主模型 FP8 KV、草稿 FP16 KV、7 个贪心提案、关闭前缀缓存并启用 FULL decode CUDA Graph。主模型为 `Qwen4-35B-A3B-FP8`；在 Launcher 中选择 `Qwen4-35B-A3B-DSpine2-b8`（修订 `e7ec19cd8be5e94168ba24c5403c9edcafe2aff4`）作为草稿，或通过 `SPECULATIVE_MODEL`/`--speculative-model` 指定。路线支持最多 131,072 token 上下文，启动前会拒绝不支持的配置。
- 使用同一 v0.3.7-post3 运行时、4 × T10 16 GiB、同一 PCIe P2P switch、4,096-token 分块、FP8 主 KV、FULL decode CUDA Graph、单路纯文本、关闭前缀缓存和 7 个贪心提案。合成续写使用完整输入长度；4K/128 取三轮中位数，32K/512 和 100K/512 各测一轮，均排除预热。合成输出与自回归及 DFlash2 对照逐字节一致。

| 负载 | DSpine2 decode tok/s | DSpine2 接受长度 | DFlash2 decode tok/s | DFlash2 接受长度 | 自回归 decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 合成 4K/128 | 285.10 | 8.00 | 378.99 | 8.00 | 76.41 |
| 合成 32K/512 | 283.08 | 8.00 | 382.84 | 8.00 | 75.47 |
| 合成 100K/512 | 289.76 | 8.00 | 390.52 | 8.00 | 75.19 |
| Python LRU | 180.17 | 4.76 | 237.87 | 4.69 | 58.05 |
| Python CSV | 168.14 | 4.40 | 205.31 | 4.03 | 78.64 |
| Python schedule | 181.04 | 4.78 | 236.05 | 4.65 | 78.65 |
| 中文散文 ferry | 73.65 | 1.87 | 82.43 | 1.56 | 77.92 |
| 中文散文 library | 72.22 | 1.85 | 85.18 | 1.62 | 77.93 |
| 中文散文 repair | 70.38 | 1.80 | 79.84 | 1.51 | 77.97 |

- 三个 Python 任务各返回 1,024 token。散文任务 DSpine2 分别返回 712、744、725 token，DFlash2 分别返回 709、809、684 token。不同路线的 Python 和散文输出并非逐字节一致，因为主模型数值路径不同；接受长度与吞吐分开报告。DSpine2 在全部 Python 和散文任务上的接受长度仍高于 DFlash2，但草稿开销使其在所有实测负载上的 decode 仍慢于 DFlash2。DFlash2 仍是更快的路线，DSpine2 为实验性支持，不作为优于 DFlash2 的推荐配置。
- 相对该路线首次实测（4K/128 为 277.13 tok/s），草稿路径做了优化：融合 staging 与 GDN 历史更新，QSA 反量化改用 256 项 FP8 到 FP16 查找表，Split-K 使用调优后的 block 大小，QSP 核心投影在本地共享。各负载的每轮验证成本降低约 0.66–0.87 ms（2.49%–3.28%）。合成 4K/128 吞吐提高 2.9%；Python LRU 提高 0.9%，中文散文 library 提高 4.0%。Python CSV、散文 ferry 和散文 repair 的吞吐低于首次实测，是因为接受长度与首次实测不同；其轮次耗时仍更低，接受长度也仍高于 DFlash2。
- 优化后的 DSpine2 合成负载 prefill 分别为 6316.7 tok/s（4K/128）、3301.5 tok/s（32K/512）和 2977.2 tok/s（100K/512）。DFlash2 对照分别为 6368.27、3308.35 和 2983.99 tok/s；自回归对照未开启 HC sequence parallel，因此其 prefill 不能直接比较。
- 容量验证：一条 130,560 输入、512 输出的请求填满了 131,072 token 窗口，首 token 耗时 44.92 秒，prefill 2906.8 tok/s，decode 269.55 tok/s，接受长度 7.98，preemption 为 0。启动时分配 206,861 KV token；主模型与草稿 CUDA Graph 均在约两秒内捕获成功。

## DCP1 QSA 优化实验

- 早期在单独的四卡 FP8 DCP1 实验中，单路窗口设为 245,760。关闭和开启两项 QSA 优化时，32K/512 prefill 各测一次，分别为 2,848 和 5,322 tok/s。当时 220K 配置默认关闭这两项优化；该默认值已随下文的默认注入改变。 [#279](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/279)

## SM75 QSA prefill 默认值与 off/on 实测

- Launcher 现在会为 QSA 模型家族注入 `VLLM_SM75_QSA_INDEXER_CUBLAS=1` 和 `VLLM_SM75_QSA_ATTN_CUDA=1`（运行时内核自身保留 SM75/FP16/shape guard）：`MODEL_FAMILY=qwen4` 路线（`Qwen4ExpForConditionalGeneration` / `qwen4_exp`，包括 Qwen3.8-Flash-Next）即使 launcher 从不为该家族设置 `QWEN4_SM75_TUNING` 也会收到两项 flag；`MODEL_FAMILY=qwen4_moe` 路线在 launcher 设置 `QWEN4_SM75_TUNING=1` 时收到（fast 模式下 tuned 的 TP4 FP8/NVFP4 DCP1/DCP2、DSpine2，以及 tuned 的 TP2、TP2 × PP2 路线）。`qwen35` 等非 QSA 家族不会注入。此前这两项 flag 只在 tuned TP2 路线或 FP8 T10 DCP2 静态 KV 配置中注入，导致 tuned TP4 DCP1/DSpine2 路线与 Qwen4Exp 路线回退到 Triton FP32 FMA prefill 内核。
- **Qwen3.8-Flash-Next 运行时范围：** 对于 `qwen4`（`Qwen4Exp`），实际生效的注入内核是 QSA attention WMMA 路径（`VLLM_SM75_QSA_ATTN_CUDA`）。`VLLM_SM75_QSA_INDEXER_CUBLAS` 在该架构目前是 no-op，因为 `models/qwen4_exp/nvidia/qsa_indexer.py` 的运行时 `tune_sm75` gate 只接受 `Qwen4MoeForConditionalGeneration`；注入两个 flag 是为了让所有 QSA 路线保持同一策略。若要把 indexer cuBLAS 推广到 `Qwen4Exp`，需要单独的运行时/vLLM 源码改动与新实测。本 PR 不修改运行时/vLLM 模型代码，也没有新跑 Qwen3.8-Flash-Next 的运行时 A/B；其既有 profile 实测使用的是手动导出 attention flag。
- **DCP2 范围说明：** FP8 DCP2 静态 KV 路线（TP4 `1x850K`/`2x360K`/`3x200K`）在本改动之前就已通过 `QUANTIZATION=fp8 && is_qwen4_t10_dcp2_static_kv_profile` 接收这两项 flag，默认行为不变。NVFP4 TP4 DCP2 配置（`4x262K`）不在该 FP8-only 条件内，现在和其他 `QWEN4_SM75_TUNING=1` 路线一样收到默认注入；launcher schema 测试覆盖 FP8 DCP2 `1x850K` 与 NVFP4 DCP2 的注入。下文的 off/on 实测覆盖 FP8 DCP1 220K + DFlash2 和 FP8 DCP1 131K + DSpine2；文末的 **FP8 DCP2 3 × 200K 稳定性 A/B** 小节单独覆盖 prefill、固定 prompt 输出、32K 质量套件和 3 × 200K 并发（PASS，无功能分叉）。NVFP4 DCP2 `4x262K` 与 Qwen3.8-Flash-Next 仍只有注入/schema 测试；DCP2 `1x850K`/`2x360K` 不在本次新 GPU A/B 内。
- 用户显式设置会被保留。如需单次回退到 Triton prefill 内核，可通过导出环境变量或 `--set` 同时关闭两项：

```bash
./launcher.sh --profile qwen4-35b-a3b/experimental/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x220K-text-image-dcp1.env \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --speculative-model /path/to/Qwen4-35B-A3B-DFlash2 \
  --gpu-devices 10,11,12,13 --tp-size 4 --mode fast \
  --set VLLM_SM75_QSA_INDEXER_CUBLAS=0 --set VLLM_SM75_QSA_ATTN_CUDA=0
```

  非 QSA 家族不会收到默认注入，Qwen4Moe 非 tuned 路线保持原有行为。`tests/standalone_tests/launcher_profile_schema.sh` 的 schema 测试覆盖 FP8/NVFP4 DCP1/DCP2、DSpine2、Qwen3.8-Flash-Next（`MODEL_FAMILY=qwen4` 且无 `QWEN4_SM75_TUNING`）、显式 `=0` 覆盖、非 QSA 家族以及非 fast Qwen4Moe 路线。
- **实测 DCP1/DSpine2 路线与方法（2026-12-29）：** `Qwen4-35B-A3B-FP8`，4 × T10 16 GiB（GPU 10–13），TP4 × DP1 × PP1，DCP1，FP8 主 KV，4,096-token 分块，单路，内存 Engram，`--mode fast`，运行时镜像 `vllm-2080ti:0.3.8-vllm0.34.0`。220K 配置的草稿为 `Qwen4-35B-A3B-DFlash2`（`dflash2-fp8kv-1x220K-text-image-dcp1.env`），131K 纯文本配置的草稿为 `Qwen4-35B-A3B-DSpine2-b8`（`dspine2-fp8kv-1x131K-text-only.env`）。Prefill gate 使用 chat completions，`enable_thinking=false`、temperature 0、`max_tokens=24`，每个长度 1 次预热 + 2 次实测（目标 4K/32K/130560；实际 prompt token 4,119/32,791/130,583），TTFT 从请求开始到首 token，prefill 吞吐 = prompt token / TTFT。表中数值为两轮实测中位数；off 显式传入两项 `=0`，on 使用默认 `=1`。
- **Prefill 吞吐与 TTFT：**

| 路线 | 长度 | OFF tok/s | ON tok/s | 变化 | OFF TTFT | ON TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 DCP1 220K + DFlash2 | 4K | 3,327.6* | 5,238.0 | +57.4% | 2.003 s* | 0.795 s |
| FP8 DCP1 220K + DFlash2 | 32K | 3,093.9 | 4,827.0 | +56.0% | 10.626 s | 6.794 s |
| FP8 DCP1 220K + DFlash2 | 130K | 2,825.9 | 4,547.7 | +60.9% | 46.237 s | 28.716 s |
| FP8 DSpine2 131K + DSpine2-b8 | 4K | 4,601.4 | 4,814.6 | +4.6% | 0.899 s | 0.858 s |
| FP8 DSpine2 131K + DSpine2-b8 | 32K | 3,101.1 | 4,866.4 | +56.9% | 10.605 s | 6.738 s |
| FP8 DSpine2 131K + DSpine2-b8 | 130K | 2,848.0 | 4,681.1 | +64.4% | 45.851 s | 27.896 s |

  `*` FP8 4K off 有一次冷启动/竞争异常（1,270.5 tok/s，TTFT 3.242 s），另一轮为 5,384.6 tok/s；on 两轮为 4,677.3 和 5,798.7 tok/s。更早一次重启前的 4K off/on 对比为 5,290.7 → 5,640.9 tok/s。重启后的 FP8 ON 中位数和 130K OFF 中位数与重启前数值相差约 1–2%；32K OFF 中位数低 4.9%，原因是两轮中有一轮较慢。采样期间宿主机存在其他 CPU 负载，GPU 0/1/4/5 上有无关服务；实测快照中 GPU 6–9 为空闲，因此 4K 数值与较小百分比差异仅作参考。
- **质量与限制：** 使用固定中点 needle prompt（`LONGCTX7`）时，两条路线在 4K/32K/130K 的 off/on 都返回逐 token 相同的 `LONGCTX7`（两侧固定 prompt 检查均为 3/3 通过）。32K 质量套件（7 类任务 × 2 次贪心运行，`max_tokens=64`）中，开放续写、事实问答、中文问答、needle 和指令格式在 off/on 间完全一致（FP8 开放续写 64/64 token；DSpine2 64/64）。其余差异为格式或近似并列，而非事实/needle 错误：代码生成仅在 docstring 空行空白不同（FP8 第 33/64 token，DSpine2 第 2 轮第 31 token）；`tool_json` 返回等价的 JSON，仅空白/代码围栏不同（DSpine2 on 用 `json` 围栏包裹；首 token top-2 logprob 为三反引号围栏 token −0.751 对 `{"` −0.876，off 为 `{"` −0.118 对 `{` −2.493）；另一条独立的 32K 开放式续写 prompt 出现近似并列翻转（FP8 首 token 都是 `#`，随后为 `# Reversing a List...` 对 `# Python Function: reverse_list...`；DSpine2 off 以 Python 代码围栏开头，on 以 `# Reversing a List...` 开头；两种回答语义等价）。FP8 prefill gate 的 needle 检查为 on 6/6、off 5/6（工具中一次 130K nonce 未命中；固定 prompt 检查为 3/3，质量套件 needle 为 2/2），DSpine2 两侧均为 6/6。贪心采样在重复运行间并非逐 bit 确定，这些内核可能暴露近似并列的格式翻转；不要将开放式输出逐 token 相同作为回归判据。
- **证据：** 宿主机持久路径 `/home/max/results/vllm-longctx-20261229/`（`summary.md`、原始 `*-chat-prefill.json`、`*-quality*.json`、对比 JSON、启动日志、`system-during-*.txt`）；本地副本 `/tmp/vllm-longctx-evidence/20261229-persistent/`。PR [#371](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/371)。

### FP8 DCP2 3 × 200K 稳定性 A/B（2026-12-29）

- **路线与方法：** `Qwen4-35B-A3B-FP8` + `Qwen4-35B-A3B-DFlash2`，GPU 8–11（4 × T10 16 GiB），TP4 × DP1 × PP1，**DCP2**，FP8 KV，配置 `qwen4-35b-a3b/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-3x200K-text-image.env`（静态 KV、200K 上下文、显存利用率 0.96、max batched tokens 4,096），内存 Engram，`--mode fast`，运行时镜像 `vllm-2080ti:0.3.8-vllm0.34.0`。运行 `dcp2-sm75prefill-ab-20261229T1613Z`（16:13:37Z–16:39:48Z，端口 18081）使用候选分支 `perf/qwen4-sm75-prefill-routes` 的核心代码树，与 PR #371 head `13cffe8068` 一致。off 显式传入两项 QSA flag `=0`，on 使用默认注入（`=1`）；容器环境回读确认 `VLLM_QWEN4_SM75_TUNING=1`，off flags 为 `0/0`，on 为 `1/1`。Prefill gate 每个长度 1 次预热 + 2 次实测，temperature 0，`max_tokens=24`，needle 为 `LONGCTX7`。
- **Prefill 吞吐与 TTFT（中位数；实际 prompt token 4,119/32,791/130,583/199,895）：**

| 路线 | 长度 | OFF tok/s | ON tok/s | 变化 | OFF TTFT | ON TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 DCP2 3 × 200K + DFlash2 | 4K | 3,392.3* | 4,891.0 | +44.2%* | 2.583 s* | 0.876 s |
| FP8 DCP2 3 × 200K + DFlash2 | 32K | 5,062.2 | 5,114.6 | +1.0% | 6.478 s | 6.412 s |
| FP8 DCP2 3 × 200K + DFlash2 | 130K | 4,210.5 | 4,776.0 | +13.4% | 31.045 s | 27.349 s |
| FP8 DCP2 3 × 200K + DFlash2 | 200K | 4,027.4 | 4,533.3 | +12.6% | 49.634 s | 44.107 s |

  `*` OFF 4K 第 1 轮为冷启动异常（922.9 tok/s；第 2 轮 5,861.6 tok/s，ON 两轮 3,936.0 与 5,846.0 tok/s），因此 4K 波动大、热运行接近持平。两侧 prefill 均为 8/8 通过、8/8 needle 命中、0 请求错误。
- **稳定性检查：** 固定 prompt 输出检查（off/on prompt 哈希相同）有 4/6 逐 token 一致：needle 4K、130K、200K 与 200K 续写（64 token）。差异为格式/标题近似并列：32K needle off 返回 `LONGCTX7`，on 返回 `**LONGCTX7**`（首个差异 index 0；两侧 needle 均通过，各 4/4）；32K 续写从第 1 token 起不同（`# Reversing a List in Python…` 对 `# Python Function: reverse_list…`，均为有效 Python）。32K 质量套件（7 类 × 2 次贪心运行，`max_tokens=64`）每侧 14/14 输出有效；`code_generation`、`factual_qa`、`needle`、`chinese`、`instruction_format` 的 off/on/self 对比全部逐 token 一致，`open_continuation` 出现标题/docstring 近似并列（首 token `#` logprob off −0.306/−0.169 对 on −0.045/−0.206），一次 `tool_json` ON 运行把相同 JSON 载荷包在 ```` ```json ```` 围栏中（` ``` ` −0.673 对 `{"` −1.454；off `{"` −0.271）。3 路并发约 199.5K：两侧各 3/3 needle、0 错误、所有输出 `LONGCTX7`；wall time 从 159.667 s 降至 132.656 s（−16.9%）。监控记录 0 次 GPU 8–11 资源重叠事件、最低 MemAvailable 83.3 GiB，两个容器停止后 GPU 8–11 回到 0 MiB/0%。
- **证据：** `/home/max/results/vllm-longctx-20261229/dcp2-sm75prefill-ab-20261229T1613Z/REPORT.md`（off/on 原始 JSON、日志、监控日志、`MANIFEST.sha256`）；`/home/max/results/vllm-longctx-20261229/summary.md` 对应小节；harness `tools/dcp2_stability_ab.sh`。
- **范围限制：** 本次 A/B 仅覆盖 FP8 DCP2 3 × 200K。NVFP4 DCP2 `4x262K` 与 Qwen3.8-Flash-Next 注入只有 launcher schema 测试，没有新的 GPU A/B；DCP2 `1x850K`/`2x360K` 与 DCP1/DSpine2 未在本次 DCP2 A/B 中重跑。贪心采样在近似并列处并非逐 bit 确定。
