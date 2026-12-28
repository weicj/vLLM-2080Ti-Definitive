# 投机解码设置参考

投机解码用额外的草稿计算换取目标模型单次验证提交更多 token。最佳深度取决于草稿架构和具体任务，并不是可以随便拉满的免费倍率：接受率低或验证成本高时，增加草稿 token 只会浪费计算，未必提升吞吐。本文记录 Profile 实际交付的深度以及对应实测数据。

## 仓库采用的设置

| 方法 | 推荐深度 | 说明 |
| --- | --- | --- |
| DFlash2 | `n=7`（`b=8`） | 原生草稿块：1 个 anchor 加 7 个候选。Qwen4 与 Qwen3.8 的 DFlash2 草稿 checkpoint 均声明 `block_size: 8`，DFlash2 官方/Qwen3.8 的 vLLM 指引也使用 7 个候选。 |
| MTP | `k=3–4` | MTP 逐 token 串行草稿，每多一个 token 都会增加单步成本。实测收益平台期为 `k=3–4`。当前 Qwen4 TP2 × PP2 和 NemoChonk 使用 MTP/3，Qwen3.8-27B 提供 MTP/3 和 MTP/4。 |
| AR | 不启用草稿 | 作为速度对比与质量检查的基线。 |

原生参考：

- [DFlash2 发布与方法说明](https://inco.ai/blog/dflash2/)
- [RadixArk Qwen4-35B-A3B-Dflash2 草稿配置](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/main/config.json)（`block_size: 8`）
- [Inco AI Qwen3.8-27B-DFlash2 草稿配置](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2/blob/main/config.json)（`block_size: 8`）

## DFlash2 深度实测

![Qwen4 FP8 4 × T10 与 Qwen3.8 FP8 1 × 170HX 上 DFlash2 候选深度对解码速度与每轮提交 token 的影响](assets/dflash2-depth.png)

*图中文字为中文，具体数值见下表。Qwen4 数据来自 vLLM 2080 Ti Definitive Edition；Qwen3.8 为同次评估中的单卡 SGLang 对比。*

### Qwen4-35B-A3B FP8，4 × T10

vLLM 2080 Ti Definitive Edition，TP4/DCP2，FP8 主 KV，FP16 草稿 KV，98,304 token 窗口，4,096 分块，单并发，关闭前缀缓存与异步调度。合成输入为每个长度一次；真实任务为每个深度三题配对。

真实任务，关思考、温度 0：

| 深度 | Python 解码（tok/s） | Python 提交/轮 | 中文创作解码（tok/s） | 中文创作提交/轮 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 80.4 | 1.924 | 59.6 | 1.419 |
| 3 | 140.5 | 3.502 | 65.7 | 1.649 |
| 5 | 155.9 | 4.521 | 61.6 | 1.630 |
| 7 | 193.1 | 5.208 | 64.7 | 1.636 |

相同接受条件下，`n=3` 需要两轮提交约 8 个 token（约 54.17 ms），`n=7` 一轮即可提交约 8 个 token（约 27.66 ms）。Python 在 `n=7` 时收益明显；中文创作在 `n=3` 附近已经基本饱和，`n=7` 仍接近最佳值。

### Qwen3.8-27B FP8，1 × 170HX

SGLang 对比，BF16 激活/KV，2,048 分块，36,864 token 上下文：

| 深度 | 合成 32K/512 decode（tok/s） | Python decode（tok/s） | 中文创作 decode（tok/s） |
| ---: | ---: | ---: | ---: |
| 1 | 70.0 | 72.2 | 51.1 |
| 3 | 132.5 | 120.0 | 54.9 |
| 5 | 198.2 | 184.2 | 54.2 |
| 7 | 261.3 | 230.4 | 56.5 |

DFlash2 会并行生成多个候选位置，单步验证成本高于自回归 MTP。它的选择器/Markov 式草稿设计让增加候选的边际成本相对平缓，因此把 `n` 从 7 调低通常没有可感知的加速收益，反而可能降低代码和合成续写等真实任务的吞吐。`n=7` 是原生设置，不是为刷速度分单独调出来的参数。

Muse-Glimmer 2 × T10 INT4 上 `n=15` 对已交付 `n=7` 的补充实测见 [Muse-Glimmer DFlash2 投机宽度](muse-glimmer-dflash2-width.zh-CN.md)。两种宽度均可正常启动并完成请求；100% 草稿接受率下 `n=15` 的 decode 达到 1.67–1.69×，但在模型卡推荐采样设置的 Launcher 真实任务与 GSM8K/HumanEval 中接受率下降、E2E 慢于 `n=7`，因此仓库继续默认交付 `n=7`。

## MTP 深度

MTP 对任务比 DFlash2 更敏感：每多一个草稿 token 都增加一轮串行草稿与验证，有效接受通常在 `k=3–4` 进入平台期。

| 测试 | MTP 深度 | 解码（tok/s） | 观察 |
| --- | --- | ---: | --- |
| Qwen3.6-27B GPTQ-INT4，历史 SM75 扫描 | off / 1 / 2 / 3 / 4 / 5 | 43.59 / 42.94 / 49.11 / 60.62 / 60.77 / 59.55 | 3–4 进入平台期；k=5 略回退；中文散文 k=3 更好 |
| Qwen4-35B-A3B FP8，4 × T10，真实任务 | k=1 / k=3 | Python 82.7 → 123.3；中文创作 66.9 → 77.9 | 原生 Profile 为 MTP k=3 |
| Qwen3.8-27B FP8，1 × 170HX | MTP k=5 / k=7 | Python 146.7 / 163.5 | 低于 DFlash2 n=7（230.4）；Profile 交付 MTP3/MTP4 |

评估期间 Qwen4 原生 MTP 权重做过更新；使用当前权重后，原生 k=3 块在合成续写测试中达到满接受率，并达到生产 Profile 速度。仓库不推荐 MTP/16 这类宽配置：验证成本的增长快于有效提交 token 的收益。

### 0.1.x LongGen3 任务敏感性扫描

0.1.x 分支曾在双 RTX 2080 Ti TP=2 上做过更完整的 MTP 深度扫描。该
LongGen3 4096/1024 测试使用三条中文长生成 prompt，每条约 4,096 个 prompt
token、最多生成 1,024 个 token；已排除冷启动、模型加载、图捕获和首次请求
JIT。`Prefill TTFT` 为 prompt token 数除以 TTFT；`Decode` 为 TTFT 之后完成
token 数除以解码时间。任务列为各任务的解码 tok/s：`Code` 为简单 Python
程序生成，`Science` 为科学计算分析，`Prose` 为中文言情/自然散文。加权接受率
来自服务端 `SpecDecoding` 日志窗口并映射回顺序请求，并非测速脚本单独输出的
字段。

#### Qwen3.6-27B GPTQ-INT4

| MTP | Prefill TTFT tok/s | 解码 tok/s | 相对 noMTP | Code | Science | Prose | 加权接受率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| noMTP | 1788.36 | 43.59 | 1.00x | 43.27 | 44.11 | 43.27 | — |
| MTP1 | 1740.58 | 42.94 | 0.99x | 44.05 | 46.35 | 38.98 | 87.0% |
| MTP2 | 1735.05 | 49.11 | 1.13x | 48.01 | 55.19 | 45.04 | 77.2% |
| MTP3 | 1729.25 | 60.62 | 1.39x | 59.95 | 63.87 | 58.14 | 67.9% |
| MTP4 | 1738.42 | 60.77 | 1.39x | 63.10 | 64.57 | 55.31 | 57.7% |
| MTP5 | 1732.00 | 59.55 | 1.37x | 61.16 | 66.67 | 52.41 | 51.3% |

MTP3 与 MTP4 的综合解码基本持平（60.62 对 60.77 tok/s），但中文散文上 MTP3
更快（58.14 对 55.31 tok/s）。因此 MTP3 仍是混合任务下更稳妥的默认值，MTP4
可作为代码/科学计算的专项提速选项。

加权接受率从 MTP1 的 87.0% 降至 MTP5 的 51.3%。K 增大后草稿与验证开销继续
增加，接受率却在下降，因此高 K MTP 是针对特定结构化负载调优的 Profile 选项，
不是通用默认值。

## 选择建议

- **通用/代码任务：** 有 DFlash2 草稿时用 `n=7`；否则用 MTP/3。
- **中文创作或延迟敏感的混合流量：** 用真实任务对比 MTP/3 与 DFlash2 `n=7`。由于 DFlash2 每轮验证成本更高，中文创作上 MTP 可能更快；合成续写和 Python 则是 DFlash2 `n=7` 更快。
- **质量验证：** 与自回归路线对比，并在代表性 prompt 上验证。投机解码改变的是速度，不是模型质量，但草稿接受率高度依赖任务。

真实任务测试（代码、科学计算、英文科幻小说、中文创作）见 [Launcher 性能测试工作区](launcher-console.zh-CN.md#性能测试)；Profile 标称吞吐则统一采用高接受率合成续写，便于横向比较。
