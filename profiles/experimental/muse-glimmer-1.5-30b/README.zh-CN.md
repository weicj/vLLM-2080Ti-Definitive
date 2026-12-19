# 双 Tesla T10 运行 Muse Glimmer 1.5 30B NVFP4

[English](README.md) · 简体中文 · [实验配置](../README.zh-CN.md)

该实验配置使用 30B NVFP4 主模型和配套的 1.5 NVFP4 DFlash2 草稿模型。需要两张空闲的 16 GiB T10 显卡，支持双向 P2P。使用 TP2、PP1、单并发纯文本和 BLNHC 布局的 FP16 KV 缓存。专用镜像复用 v0.3.6 锁定的 nightly 版本和公共 SM75 补丁。通用镜像保持独立。

## 构建与启动

在仓库根目录运行以下命令，将两个路径改为相应的权重目录。请使用配套的 [NVFP4 草稿模型](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)。输入嵌入和输出层直接读取原始打包权重，无需转换 FP16 检查点。

```bash
./build.sh --muse
MODEL=/path/to/Muse-Glimmer-1.5-30B-Uncensored-NVFP4
DRAFT=/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant
PROFILE=experimental/muse-glimmer-1.5-30b/2xT10/nvfp4/dflash2-fp16kv-1x16K-text-only.env
./launcher.sh --profile "$PROFILE" --model-dir "$MODEL" --speculative-model "$DRAFT" \
  --gpu-devices 0,1 --tp-size 2 --pp-size 1 --mode fast \
  --set SERVED_NAME=muse-glimmer --set DISABLE_LOG_STATS=0 --print-config
```

去掉 `--print-config` 后启动服务，默认端口为 8000。自定义专用镜像标签时，构建和启动须使用相同的 `VLLM_DOCKER_IMAGE`。首次编译 FlashInfer 可能需要数分钟。

长上下文预设的文件名为 `dflash2-fp16kv-1x262K-text-only.env`。以下开关相互独立，默认均关闭。

- `SM75_MUSE_LONG_QK=fp16` 在 KV 长度达到 16,384 token 后，为满足条件的因果预填充启用 Turing MQA 内核。QK 点积采用 FP16 累加，softmax 和 PV 部分采用 FP32 累加。`fp32` 选项保留 FP32 点积累加。改变累加精度或分块边界可能影响贪心解码的文本。默认的 `off` 使用标准 FlashInfer 路径。
- `SM75_MUSE_SWA_TAIL=1` 在滑窗缓存稀疏保存的回放边界前额外保留 8 个 64-token 块，改善短尾部编辑后的缓存复用。注意力窗口仍为 2,048 token。

## 验证

2026-12-19 的主机测试使用锁定的 vLLM 0.36.0rc1.dev217+g124544149 wheel、公共运行时补丁、Muse 补丁和重新编译的五个 CUDA 库。按启动器生成的参数在独立 Python 3.13 环境中运行，使用 Torch 2.14.0+cu132、FlashInfer 0.7.7、CUDA 13.0 nvcc 和 595.91.07 驱动。Docker 构建本身尚未验证。测试使用 [melkorvp 的 NVFP4 权重](https://huggingface.co/melkorvp/Muse-Glimmer-1.5-30B-Uncensored-NVFP4)，提交为 `c72f88fd96f82f6735390f3e859ca3ade585d831`，草稿权重提交为 `29586efd3008f8df8f0c6fd573ec283e3cd85e43`。两个预设均使用 7 个草稿 token 和完整解码 CUDA Graph。

| 上下文与预设 | 每卡 KV MiB | 分块 | 启动时 GPU KV token | 4K/128 | 32K/512 | Java 审查 10,209/256 |
|---|---:|---:|---:|---:|---:|---:|
| [16,384](2xT10/nvfp4/dflash2-fp16kv-1x16K-text-only.env) | 1,280 | 5,120 | 49,672 | 1830.11 / 67.06 | 超过上下文 | 1691.28 / 66.12 |
| [262,144](2xT10/nvfp4/dflash2-fp16kv-1x262K-text-only.env) | 2,240 | 5,184 | 295,844 | 1827.11 / 67.05 | 1664.15 / 140.67 | 1639.04 / 66.12 |

每组为预填充和解码速度，单位为 token/s。短上下文使用默认选项，长上下文开启 FP16 QK 和额外尾部保留。KV 容量为引擎启动估算值。固定输入重复 ` the`，使用温度 0 和独立的缓存盐值。4K/128 取三轮中位数，32K/512 和 Java 审查各测一轮。重复输入可能显著提高草稿接受率，评估普通工作负载可参考 Java 测试。引擎预填充速度用输入 token 数除以预填充时间，解码速度用首个 token 之后的已验证输出数除以解码时间。表内各轮均无前缀缓存命中。

```bash
python3 tests/standalone_tests/muse/benchmark.py --model muse-glimmer --context 16384
```

长上下文使用 `--context 262144`。在空闲服务上测试并开启统计。独立的启动器测试在主机上运行，同目录的缓存、CUDA 内核和双卡通信测试需要在 Muse 运行环境中使用空闲显卡。

## 增量测试

长上下文预设需要一份至少 262,144 token 的 UTF-8 源码文件。使用与服务端相同的分词器。脚本会把代码发送至指定的推理端点，请使用允许在该端点处理的代码。脚本只输出 JSON 指标，不保存生成的正文。

```bash
python3 tests/standalone_tests/muse/long_context.py --model muse-glimmer \
  --tokenizer "$MODEL/tokenizer.json" --source /path/to/renderer.java
```

每轮追加 10,240 个输入 token，达到 256,000 后最后一次追加 4,096。在输入 10,240、133,120 和 260,096 个 token 时各请求输出 2,048 个 token，其余轮次只请求 16 个以推进缓存。脚本核对缓存计数，并按每段约 512 个 token 报告客户端解码速度。可用 `--rounds` 缩短测试，或用 `--pause` 设置请求间隔秒数。

在 GPU 2、3 上运行 26 轮 Java 代码增量测试，共复用 3,326,400 个输入 token，实际计算 261,696 个。每轮追加时额外计算 64 个旧 token。没有请求抢占或显存不足。请求间降温时间不计入引擎耗时。以下为同时打开两个长上下文选项的一次实测。

| 输入 | 实际计算 | 预填充 token/s | 连续输出 2,048 个 token 的解码速度 token/s |
|---:|---:|---:|---:|
| 10,240 | 10,240 | 1626.55 | 55.95 |
| 133,120 | 10,304 | 1100.70 | 48.91 |
| 256,000 | 10,304 | 833.14 | 仅做短输出探测 |
| 260,096 | 4,160 | 806.95 | 49.88 |

最后一次请求填满 262,144 token 的上下文窗口。该测试验证了吞吐和缓存复用，回答质量和远距离信息召回仍需单独评估。
