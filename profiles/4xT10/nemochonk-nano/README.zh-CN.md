# NemoChonk Nano 95B · 4×T10

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../README.zh-CN.md)

在 v0.3.7 仓库根目录执行 `./build.sh --with-nemochonk`，然后用 Launcher 选择 PP4 配置。下表保留 v0.3.6 技术验证环境的实测数据。

使用官方 MXFP8/MXFP4 权重和 4 张 16 GiB Tesla T10，全部采用 PP4。Humming 执行量化线性层和 MoE。CUDA Graph 捕获 1,024-token 的 PIECEWISE prefill 和 FULL decode。MTP/3 档启用三 token 投机解码，草稿注意力 KV 使用 FP16。[官方权重](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)

| Profile | 上下文 | KV 预算 / 卡 | 启动 KV token | 并发 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [NVFP4 · 纯文本 · 自回归](nomtp-nvfp4kv-pp4-1x368K-gpu-kv-text-only.env) | 1 × 368,000 | 576 MiB | 373,935 | 1 | 3,281 / 34.6 | 4,971 / 33.5 |
| [NVFP4 · 纯文本 · 自回归](nomtp-nvfp4kv-pp4-2x180K-gpu-kv-text-only.env) | 2 × 180,000 | 576 MiB | 363,461 | 1 | 3,343 / 35.1 | 4,997 / 33.9 |
| [NVFP4 · 纯文本 · 自回归](nomtp-nvfp4kv-pp4-2x180K-gpu-kv-text-only.env) | 2 × 180,000 | 576 MiB | 363,461 | 2 | 3,808 / 69.9 | 3,454 / 67.5 |
| [NVFP4 · 纯文本 · MTP/3](mtp3-nvfp4kv-pp4-1x210K-gpu-kv-text-only.env) | 1 × 210,000 | 576 MiB | 218,115 | 1 | 3,315 / 76.0 | 5,034 / 50.0 |
| [NVFP4 · 图文 · MTP/3](mtp3-nvfp4kv-pp4-1x72K-gpu-kv-text-image.env) | 1 × 72,000 | 256 MiB | 78,620 | 1 | 2,514 / 72.7 | 5,400 / 44.0 |
| [FP8 · 图文 · MTP/3](mtp3-fp8kv-pp4-1x56K-gpu-kv-text-image.env) | 1 × 56,000 | 256 MiB | 60,307 | 1 | 3,199 / 73.9 | 5,393 / 41.2 |
| [FP8 · 图文 · MTP/3 · 主存 KV（实验）](mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env) | 2 × 500,000 | 4,096 MiB | 1,257,206 | 1 | 2,076 / 47.0 | 4,664 / 34.1 |
| [FP8 · 图文 · MTP/3 · 主存 KV（实验）](mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env) | 2 × 500,000 | 4,096 MiB | 1,257,206 | 2 | 2,991 / 83.8 | 4,609 / 62.6 |

## 测试口径

- Launcher 默认启用 Mistral reasoning parser。聊天 API 将答复放在 `content`，将解析后的思考放在 `reasoning`。请求中传入 `include_reasoning: false` 可只返回答复。
- **主存容量建议** · 系统内存建议至少 64 GiB，同机运行其他服务时建议 128 GiB。四个 PP 阶段各有 4 GiB 锁页 KV 预算，合计最多 16 GiB。实测主机可用内存总量约 189 GiB，锁页 KV 实际分配约 10.9 GiB。建议值为模型加载、CPU offload 和运行时开销留出余量。
- 主存档为实验数据。实测容器在技术验证镜像上加载额外的 indexer 与 FlashQLA/GDP 修复文件，完成 CUDA Graph 捕获，标准测试输出正确，六项文本与图文质量测试全部通过。启动并发估算为 2.51×，整合 runtime 仍需复验。
- 使用 4 张 16 GiB Tesla T10、NVIDIA 驱动 615.71.09，以及本仓库 v0.3.6 定义的 NemoChonk 技术验证运行时。其固定的 vLLM 0.36.0rc1.dev217 底座属于运行时来源信息。表中启动容量来自引擎的 KV 池估算。固定预算独立于 GPU utilization。FP8 主存档使用每个 PP 阶段最多 4 GiB 锁页内存保存 KV。
- 速度单位为 tok/s，关闭前缀缓存。每请求使用 4,096/128 或 32,768/512 输入/输出 token。启动器单路测试使用高命中 `1 2 3 4` 续写，4K/128 取三次中位数，32K/512 取一次长测。双路预填充以总输入 token 除以两个请求均得到首 token 的时间，解码取两路共同解码窗口的合计吞吐。各端裁去窗口时长的 10%，每端最多 250 ms。双路各取三次中位数。
- 图文质量使用文本问答、480/512 像素纯色图和双色形状图验证。SM75 视觉编码器最后一层在 FP32 中保留 FFN 残差，经过 RMSNorm 后转回 FP16。
- NVFP4 和 FP8 指主模型稀疏 MQA 的 KV 精度。DSA indexer 仍使用 FP16。Prefill 使用 FlashQLA GDP，稀疏 MQA 在支持的形状上使用 FlashInfer FA2。

[上游 vLLM 模型支持](https://github.com/vllm-project/vllm/pull/75326)

### 实测 v0.3.6-post1 的 MTP 优化

NemoChonk 镜像已包含 v0.3.6-post1 的 packed MTP head 和 SM75 Humming
overlap，两项均可按需开启。各轮使用相同的四张 T10、PP4 MTP/3 GPU-KV
profile、权重和镜像。启动 Launcher 前设置下列环境变量，每轮重启服务。

| 测试项 | `VLLM_NEMO_MTP_PACKED_HEAD` | `VLLM_NEMO_SM75_HUMMING_OVERLAP` |
| --- | ---: | ---: |
| 基线 | 0 | 0 |
| Packed head | 1 | 0 |
| Humming overlap | 0 | 1 |
| 同时开启 | 1 | 1 |

关闭前缀缓存，记录 4K/128 和 32K/512 的 prefill 与 decode 吞吐、草稿接受率，
以及文本和图像冒烟结果。每项配置均与基线比较，以确定吞吐变化来自哪项设置。
