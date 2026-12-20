# <img src="../../../../docs/assets/meta-mark.png" width="20" height="20" alt="" /> Muse-Glimmer 1.5 30B NVFP4 · 2 × T10

语言 · [English](README.md) | 简体中文

[返回 2 × T10 Profile](../../README.zh-CN.md)

官方 NVFP4 权重在两张 16 GiB Tesla T10 上用 TP2 运行，使用基于 vLLM 0.34.0 的 0.3.7 镜像。三个档都支持图文输入，DFlash2 每步最多提议 7 个 token，解码使用 CUDA Graph。post1 的 Muse NVFP4 线性层使用 Humming。草稿端使用 FP16 KV。目标端 NVFP4 KV 在 SM75 FlashInfer FA2 attention 中使用打包的 E2M1 值，每 16 个值配一个 E4M3 缩放因子。 [模型卡](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [DFlash2 草稿](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)

显存 KV 预算为每卡 1,408 MiB。上下文上限含输入与生成。启动容量按实际分配的 KV 池统计，吞吐按表中的请求长度实测。

| Profile | Prefill token 预算 | 启动 KV token | 并发 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| [NVFP4 KV · 1 × 600,000](dflash7-nvfp4kv-1x600K-text-image.env) | 2,048 | 665,786 | 1 | 754 / 160.6 | 447 / 127.2 |
| [NVFP4 KV · 2 × 260,000](dflash7-nvfp4kv-2x260K-text-image.env) | 2,048 | 605,215 | 2 | 1,197 / 366.0 | 1,077 / 347.8 |
| [FP8 KV · 1 × 320,000](dflash7-fp8kv-1x320K-text-image.env) | 2,048 | 383,988 | 1 | 1,031 / 160.6 | 972 / 161.7 |

测速关闭前缀缓存，使用独立前缀和合成续写，单位为 tok/s。单路 4K/128 取三次中位数，32K/512 取一次长测。并发档取三次中位数。并发 prefill 统计所有请求收到首个 token 前的总输入吞吐，并发 decode 统计共同解码区间的总输出吞吐。区间两端各裁去 10%，每端最多 250 ms。所有正式测速请求都生成了预期 token 序列，此负载的草稿 token 接受率为 100%。

### 早期同条件对照

单路权重对照使用同一个 0.3.7 镜像、FP8 KV、131,072 上下文、2,048 prefill token 预算和 DFlash2/7，分别使用各自的官方草稿。

| 权重 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: |
| NVFP4 | 1,040 / 160.3 | 983 / 163.6 |
| Fractional INT4 | 1,211 / 167.0 | 1,133 / 168.7 |

两个 FP8 KV 配置和两个 NVFP4 KV 档都在 Muse Glimmer 推理解析器下通过算术、Python 和图文检查。双路档并发识别了两张不同图片。320K 和 600K 档都从 62,838 token 的输入里找回了指定标记。600K 档的流式检查也只在回答字段返回了最终答案。打包词嵌入加载基于 finty1k0 对 vLLM 2080 Ti Definitive Edition 的贡献。 [PR #318](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/318)

### v0.3.7-post1 TP2 对照

旧 Muse 验证镜像（`0.3.7-muse-nvfp4-final`）和 post1 可选镜像在同一对
16 GiB T10 上使用上述 profile。两轮均使用官方 NVFP4 权重、FP16 草稿 KV 的
DFlash2/7、Launcher fast 模式和解码 CUDA Graph，并关闭前缀缓存。
主模型 KV 类型、批处理预算和上下文上限均沿用这三个随仓库提供的 profile。
post1 通过 `kernel-config` 为 Muse NVFP4 的 W4A16 和 W4A4 线性层选择 Humming。
Muse NVFP4 KV 在 SM75 上使用 FlashInfer FA2。双路档将 prefill batch 调为 2,048，
并将 FlashInfer workspace 调为 64 MiB，以适应两张 T10 的显存预算。

| Profile | 旧版 → post1 启动 KV token | 4K/128 旧版 → post1 | 32K/512 旧版 → post1 |
| --- | ---: | ---: | ---: |
| FP8 KV · 1 × 320,000 | 383,988 | 1,031.07 / 163.16 → 1,217.89 / 188.84 | 981.31 / 166.60 → 1,139.12 / 190.25 |
| NVFP4 KV · 1 × 600,000 | 665,786 | 745.34 / 161.50 → 1,220.39 / 188.70 | 445.38 / 128.32 → 1,127.49 / 191.98 |
| NVFP4 KV · 2 × 260,000 | 547,307 → 605,215 | 737.63 / 287.62 → 1,196.84 / 366.02 | 436.80 / 198.79 → 1,076.86 / 347.76 |

吞吐单元格依次为 prefill / decode，单位为 tok/s。Prefill 用总输入 token 数除以从
提交第一路请求到所有请求都收到首个 token 的时间。单路 decode 统计首批之后的
输出。双路 decode 在较晚的首批与较早的末批之间统计两路合计吞吐，区间两端各裁去
10%，每端最多裁去 250 ms。4K/128 预热后取三轮中位数。32K/512 的旧版单路档
测一轮，双路档测三轮。Post1 的 FP8 KV 档测三轮，两个 NVFP4 KV 档各测一轮。
所有正式合成请求均生成了预期的 `1 2 3 4` 续写。启动 KV token 数为分配容量。

两个单路档均正确识别图片颜色，双路档也同时正确识别了红、绿两张图片。
图像请求使用 `reasoning_effort=low`，单个请求的输出上限为 256 tokens。

Post1 的 Humming 实测在每个 profile 上逐个发送 Python 源码审查请求。每条输入为
10,240 tokens，输出上限为 128 tokens。吞吐取预热后三轮中位数，草稿计数为三轮合计。

| 主模型 KV Profile | Prefill tok/s | Decode tok/s | 接受数 / 草稿数 |
| --- | ---: | ---: | ---: |
| FP8 KV · 1 × 320,000 | 1,169.44 | 56.53 | 164 / 1,547 |
| NVFP4 KV · 1 × 600,000 | 1,172.78 | 60.57 | 189 / 1,358 |
| NVFP4 KV · 2 × 260,000 | 1,165.40 | 26.63 | 77 / 2,128 |

### 启用 Humming 前的 post1 真实任务

任务分别为带测试的 Python LRU 实现和中文秋日城市散文。经模型模板处理后，
输入分别为 201 和 187 tokens。两项任务均使用贪心采样、模型模板默认的
`reasoning_effort=xhigh`，输出上限为 512 tokens。解码吞吐包含思考 token，部分请求
在思考阶段用完了输出预算。吞吐取预热后三轮中位数，草稿接受数为三轮合计。

| 主模型 KV Profile | 任务 | Prefill tok/s 旧版 → post1 | Decode tok/s 旧版 → post1 | 接受数 / 草稿数 旧版 → post1 |
| --- | --- | ---: | ---: | ---: |
| FP8 KV · 1 × 320,000 | Python LRU | 811.99 → 963.66 | 75.02 → 86.25 | 1,083 / 3,150 → 1,083 / 3,150 |
| FP8 KV · 1 × 320,000 | 中文散文 | 834.75 → 983.39 | 39.74 → 60.75 | 684 / 5,964 → 903 / 4,536 |
| NVFP4 KV · 1 × 600,000 | Python LRU | 817.64 → 949.91 | 74.16 → 95.47 | 1,047 / 3,549 → 1,089 / 3,213 |
| NVFP4 KV · 1 × 600,000 | 中文散文 | 833.64 → 973.41 | 49.40 → 56.65 | 774 / 5,313 → 762 / 5,397 |

Chat Completions 复测沿用同样的提示词，显式设置 `reasoning_effort=low`，输出上限
为 1,024 tokens。每种 KV 的新旧镜像都在同一对 16 GiB T10 上对照。Python 请求都在
生成代码时达到输出上限，散文请求正常结束。吞吐取预热后三轮中位数，解码吞吐
包含思考 token，草稿接受数为三轮合计。

| 主模型 KV Profile | 任务 | Prefill tok/s 旧版 → post1 | Decode tok/s 旧版 → post1 | 接受数 / 草稿数 旧版 → post1 |
| --- | --- | ---: | ---: | ---: |
| FP8 KV · 1 × 320,000 | Python LRU | 805.25 → 962.81 | 117.79 → 135.09 | 2,517 / 3,990 → 2,499 / 4,032 |
| FP8 KV · 1 × 320,000 | 中文散文 | 805.49 → 960.65 | 32.05 → 35.14 | 903 / 13,692 → 837 / 14,910 |
| NVFP4 KV · 1 × 600,000 | Python LRU | 796.16 → 951.07 | 117.91 → 137.15 | 2,445 / 4,368 → 2,451 / 4,368 |
| NVFP4 KV · 1 × 600,000 | 中文散文 | 741.48 → 914.65 | 34.42 → 39.88 | 825 / 13,356 → 912 / 14,490 |

### 启动示例

在仓库根目录执行 `./build.sh --with-muse` 构建包含 post1 解码优化的可选镜像。示例关闭前缀缓存并开启统计日志，以复现测速配置。选择 profile，配置本地路径和 GPU 编号，检查后去掉 `--print-config` 启动。

```bash
SM75_MUSE_TP2=1 ./launcher.sh --profile 2xT10/muse15-30b/nvfp4/dflash7-fp8kv-1x320K-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1 --tp-size 2 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 --set DISABLE_LOG_STATS=0 --print-config
```
