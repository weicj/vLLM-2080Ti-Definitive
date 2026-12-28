# Muse-Glimmer DFlash2 投机宽度：n=7 对 n=15

[English](muse-glimmer-dflash2-width.md) · [Muse-Glimmer 测速参考](muse-glimmer-benchmarks.zh-CN.md) · [投机解码设置参考](speculative-decoding.zh-CN.md)

本文是一份补充说明，记录在 2 × T10 的 Muse-Glimmer INT4 路线上，把 DFlash2 候选宽度调高到已交付的 `n=7`（`b=8`）之上的探索性测试。`Muse-Glimmer-1.5-30B-INT4-assistant` 草稿声明 `block_size: 16`，运行时草稿块长度为 `1 + num_speculative_tokens`；`SPECULATIVE_TOKENS=15` 能正常启动、捕获解码 CUDA Graph 并完成请求，不存在宽度 7 的限制。本说明不修改任何 profile 或运行时默认值：发布的 profile 仍使用 DFlash2/7。

## 测试条件

除特别说明外，测试在 Superserver 的 Tesla T10 双卡上进行，使用官方 `Muse-Glimmer-1.5-30B-INT4` 权重和 `Muse-Glimmer-1.5-30B-INT4-assistant` 草稿，路由为历史 2 × 262K 档 `muse15-30b/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x262K-text-image.env`（2 × T10、TP2、FP8 目标 KV、FP16 草稿 KV、`MAX_MODEL_LEN=262144`、`MAX_NUM_SEQS=2`、解码 CUDA Graph），使用 Launcher fast 模式、`DISABLE_PREFIX_CACHING=1` 以及 `--long-prefill-token-threshold 512 --prefill-schedule-interval 1`。该档文件后来改名为 `dflash2-fp8kv-2x400K-text-image.env`；launcher 的旧档名映射会把旧名解析到新档，因此下面命令显式传入 `--set MAX_MODEL_LEN=262144` 以复现这些 262K 测量条件。该路线使用 fractional-Q4 `libw4a8.so` W4A8 语言投影和按 token 动态量化的 INT8 激活；launcher 汇总里打印的 `W/A type` 标签仅按目录名推断，不代表实际运行时路径。

两种宽度各自启动独立的 TP2 服务进程，通过 `--set SPECULATIVE_TOKENS=7` 或 `15` 切换。模型启动时间（fast 模式下每个 TP2 实例约 4 分钟）不计入端到端（E2E）时间。结果为 `temperature=1.0` 下的单轮会话，因此两种宽度的输出长度不同；对比应看有效吞吐和延迟，而不是完全相同的 token 数。

## 采样与测量口径

- 采样遵循 Muse-Glimmer 模型卡推荐设置：`temperature=1.0`、`top_p=0.95`、`top_k=64`、`reasoning_effort=xhigh`（模型默认值；模型卡推荐在复杂问题求解和编码任务中使用 high 或 xhigh）。请求额外固定 `seed=29` 以方便复现。
- **Launcher 真实任务**使用 `tools/launcher_console_data.py` 中的四项任务（`real_code`、`real_sci`、`real_scifi`、`real_wuxia`），包括其 1,900-token 目标的提示裁剪逻辑。每项任务发送一条流式 `/v1/chat/completions` 请求，`max_tokens=16384`。completion tokens 包含思考 token 和最终回答 token；墙钟为主流式请求耗时；有效 tok/s 为 completion tokens 除以该墙钟。Prefill 使用 launcher 的未缓存回放探测，思考/正文解码拆分依据 `include_reasoning`。
- **GSM8K** 使用固定的 manager 数据集 `gsm8k-test.jsonl`（1,319 行，SHA-256 `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`）。只测前 101 行作为约 100 题样本，并非完整测试集。每题追加 `\nSolve the problem. Write your final number on the last line after ####.`，以 chat completion、`max_tokens=2048`、并发 2 运行。严格准确率要求回答内容末尾存在 `#### <number>`；宽松准确率接受内容中任意位置的 `#### <number>`。生成墙钟从请求池首条分发覆盖到最后一条响应，不含启动和正则判题。
- **HumanEval** 使用固定的 manager 数据集 `HumanEval.jsonl.gz`（164 行，SHA-256 `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef`），全量 164 行。每题要求在一个标记为 `python` 的代码块中返回完整 Python 函数；从最终内容提取代码，并在隔离的主机 `python3 -I -B` 子进程里以 4 秒超时执行题目测试。请求使用 chat completion、`max_tokens=2048`、并发 2。164 行拆成两份 82 行分片，在两对 2 × T10 上并行运行；生成墙钟同时给出分片耗时和并行窗口。判题合计增加约 3.1 秒 CPU 时间。

## Launcher 真实任务

| 任务 | n=7 completion tokens（思考） | n=7 墙钟（s） | n=7 有效 tok/s | n=15 completion tokens（思考） | n=15 墙钟（s） | n=15 有效 tok/s | 平均接受长度 n=7 → n=15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `real_code` | 6,632（5,388） | 63.50 | 104.4 | 5,309（4,703） | 74.00 | 71.7 | 4.31 → 3.40 |
| `real_sci` | 5,343（4,903） | 47.35 | 112.8 | 9,626（9,143） | 108.68 | 88.6 | 4.63 → 4.18 |
| `real_scifi` | 4,333（3,993） | 65.94 | 65.7 | 2,759（2,342） | 40.81 | 67.6 | 2.71 → 3.21 |
| `real_wuxia` | 4,005（3,595） | 57.99 | 69.1 | 4,730（4,400） | 55.12 | 85.8 | 2.84 → 4.06 |
| **整套** | **20,313** | **240.38** | **84.5** | **22,424** | **283.99** | **79.0** | — |

补充指标：

- 草稿接受率：n=7 在 `real_code`/`real_sci` 为 47.3–51.9%、在 `real_scifi`/`real_wuxia` 为 24.4–26.3%；n=15 分别为 16.0–21.2% 和 14.7–20.4%。
- 引擎每步耗时：n=7 为 40.5–40.8 ms，n=15 为 46.6–47.0 ms。Prefill：n=7 为 2,675–2,754 tok/s，n=15 为 2,644–2,678 tok/s。
- 最终回答正文 decode 在 n=15 更快（277–343 tok/s，n=7 为 186–192 tok/s），而思考 decode 在 n=15 为 60–86 tok/s、n=7 为 63–110 tok/s。思考 token 占 n=7 completion tokens 的 88%、占 n=15 的 92%。
- 整套墙钟 n=15 慢 18.1%，有效 completion 吞吐低 6.6%。单任务墙钟会随采样输出长度变化（例如 n=15 的 `real_scifi` 和 `real_wuxia` 生成 token 更少），因此整套结果才是有效对比。四项任务均以 `stop` 正常结束，没有触达 16,384-token 上限。

## GSM8K 与 HumanEval 端到端

GSM8K，前 101 行：

| 指标 | n=7 | n=15 |
| --- | ---: | ---: |
| 完成情况（stop / length） | 98 / 3 | 99 / 2 |
| 严格准确率 | 95/101（94.06%） | 96/101（95.05%） |
| 宽松准确率 | 96/101（95.05%） | 97/101（96.04%） |
| **E2E 生成墙钟** | **469.5 s（7m50s）** | **566.6 s（9m27s）** |
| 平均请求延迟（中位；最大） | 9.09 s（6.90 s；30.73 s） | 11.02 s（8.69 s；41.36 s） |
| completion tokens（合计；平均） | 74,057；733.2 | 73,394；726.7 |
| 聚合 completion 吞吐 | 157.7 tok/s | 129.5 tok/s |

HumanEval，全量 164 行：

| 指标 | n=7 | n=15 |
| --- | ---: | ---: |
| 完成情况（stop / length） | 128 / 36 | 127 / 37 |
| 整体 pass@1 | 128/164（78.05%） | 127/164（77.44%） |
| 正常完成（stop）样本通过率 | 128/128（100%） | 127/127（100%） |
| **E2E 生成墙钟（两份 82 行分片并行）** | **704.2 s（11m44s）** | **825.4 s（13m45s）** |
| 分片墙钟（82 + 82 行） | 578.4 + 693.2 s | 715.7 + 794.4 s |
| 分片墙钟合计 | 1,271.6 s | 1,510.1 s |
| 平均请求延迟（中位；最大） | 15.28 s（12.20 s；35.54 s） | 18.24 s（14.00 s；47.54 s） |
| completion tokens（合计；平均） | 210,851；1,285.7 | 211,909；1,292.1 |
| 分片聚合 completion 吞吐 | 164.1 / 167.3 tok/s | 135.4 / 144.7 tok/s |

两项测试的准确率都只差 1 题，处于 `temperature=1.0` 的采样噪声内。E2E 时间上 n=7 的 GSM8K 快 20.7%，HumanEval 并行快 17.2%（分片墙钟合计少 15.8%）。两种宽度都有约 22% 的 HumanEval 行撞到 `max_tokens=2048` 上限；所有正常 `stop` 的行都通过了测试。这些截断行在本口径下属于预算不足导致的失败，因此上面的绝对 pass@1 仅代表 2,048-token 上限下的结果；提高上限会同时增加完成/通过率和 E2E 时间。

## 合成 100% 接受率

为隔离“所有草稿 token 都被接受”时的宽度效应，提示由 token 化后的 ` 1 2 3 4` 重复到 4,096 个 prompt token，通过 `/v1/completions` 请求生成 128 或 512 个 token；解码为贪心（`temperature=0`），启用 `ignore_eos`、`return_token_ids` 和 `stream_options.include_usage`。每个长度先跑一次 4K/128 预热，再测三次取中位数。所有 prompt/completion 用量均与请求一致，实际发出的每个 token ID 都与预期重复序列一致（两种宽度在每个长度上均为 3/3 次）。n=15 和 n=7 服务分别在两对 T10（6–7 和 8–9）上同时运行。

| 指标 | n=7 | n=15 | n=15 相对 n=7 |
| --- | ---: | ---: | ---: |
| 草稿接受率 | 100% | 100% | — |
| 平均接受长度 | 8.0（上限 8） | 16.0（上限 16） | 2× |
| 4K/128 prefill（tok/s） | 2,882.7 | 2,844.1 | -1.3% |
| 4K/128 decode（tok/s） | 197.38 | 329.84 | 1.67× |
| 4K/128 引擎每步耗时（ms） | 40.21 | 48.13 | +19.7% |
| 4K/512 prefill（tok/s） | 2,861.3 | 2,829.9 | -1.1% |
| 4K/512 decode（tok/s） | 198.18 | 335.44 | 1.69× |
| 4K/512 引擎每步耗时（ms） | 40.29 | 47.61 | +18.2% |
| 4K/512 请求墙钟（含 prefill，s） | 4.02 | 2.98 | 快 1.35× |
| 按 step 推算的 decode 上界（tok/s） | 198.9 | 336.1 | 1.69× |
| token/用量完全匹配 | 3/3 | 3/3 | — |

## 结论与解读

在 100% 草稿接受率下，n=15 每个目标步提交的 token 数翻倍，decode 相对 n=7 确实达到 **1.67–1.69×** 加速。它没有达到 2×，是因为更大的验证块使引擎每步耗时增加 18–20%（约 48 ms 对 40 ms）；由每步耗时推算的理论上界与实测吞吐一致。

在四项 Launcher 真实任务中，n=15 的接受率降到 15–21%（n=7 为 24–52%），平均接受长度与 n=7 接近或更低（3.2–4.2 对 2.7–4.6），每步耗时更高。最终回答正文在 n=15 上仍然解码更快，但思考 token 占输出的 88–92%，因此整套 E2E 慢 18.1%、有效吞吐低 6.6%。在 GSM8K 和 HumanEval 上，使用模型卡推荐的采样设置和 `reasoning_effort=xhigh` 时，准确率只差 1 题，而 n=7 的 E2E 快 17–21%。

**结论：** DFlash2 n=15 在该路径上可用，并在高接受率、高度可预测的输出上具有明确速度优势；但在官方采样设置下的 Muse-Glimmer INT4 真实任务中，它没有提升 E2E 效率或质量。发布的 profile 继续保持 DFlash2/7；更宽的 DFlash2 设置仅作为面向结构化、低熵负载的可选实验。

## 范围与限制

- Launcher 真实任务每种宽度只跑一轮，GSM8K/HumanEval 每题只采样一次，不是多种子中位数。固定 `seed=29` 也不能让两种宽度产生完全相同的 token 流。
- GSM8K 只测了 1,319 行中的 101 行；HumanEval 测了全量 164 行。
- HumanEval 的绝对 pass@1 取决于 2,048-token 上限和 chat completion 的代码提取提示词。代码测试在隔离的 `python3 -I -B` 主机子进程中运行，每次测试超时 4 秒，并非 manager 的 Docker 判题环境。
- E2E 时间不含模型启动。本说明不修改任何 profile 文件或运行时默认值。

## 启动 n=15

```bash
./launcher.sh \
  --profile muse15-30b/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x262K-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-INT4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-INT4-assistant \
  --gpu-devices 6,7 --tp-size 2 --pp-size 1 --mode fast --port 18820 \
  --set SPECULATIVE_TOKENS=15 --set MAX_MODEL_LEN=262144 \
  --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

n=7 基线使用 `--set SPECULATIVE_TOKENS=7`（即 profile 默认值）。
