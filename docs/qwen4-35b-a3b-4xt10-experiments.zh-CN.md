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

- 在单独的四卡 FP8 DCP1 实验中，单路窗口设为 245,760。关闭和开启两项 QSA 优化时，32K/512 prefill 各测一次，分别为 2,848 和 5,322 tok/s。220K 配置默认关闭这两项优化。 [#279](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/279)
