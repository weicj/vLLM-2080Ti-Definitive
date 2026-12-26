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

## 快速 Prefill 设置

4×T10 配置为 FlashInfer 整段 KV 暂存设置了单卡预算，FP8 为 32 MiB，NVFP4 为 64 MiB。NemoChonk 的这块 FP16 临时缓冲区每个上下文 token 占 1 KiB。GPU 驻留的 SM75 indexer 另有 32,768 token 的快速 prefill 阈值。超过各自阈值时，分别走现有回退路径。

显存余量更大的机器可以调高参数来测试长提示词的 prefill 性能。暂存预算覆盖 FP16 K/V 张量，CUDA Graph 捕获和其他工作区也需要显存余量。这两项独立于模型上下文上限、持久 KV 分配和并发 prefill 调度。

在 Launcher 启动参数中加入 `--set NEMO_FLASHINFER_STAGING_MIB=128 --set NEMO_INDEXER_PREFILL_MAX_TOKENS=131072` 即可覆盖 Profile。用 `--print-config` 查看实际值。Profile 和启动参数均未指定时，默认 FP16/FP8 为 32 MiB、NVFP4 为 64 MiB，indexer 为 32,768 token。应用了这些补丁的原生 vLLM 可以在启动前设置 `VLLM_NEMO_FLASHINFER_STAGING_MIB` 和 `VLLM_NEMO_INDEXER_PREFILL_MAX_TOKENS`。

## 测试口径

- Launcher 默认启用 Mistral reasoning parser。聊天 API 将答复放在 `content`，将解析后的思考放在 `reasoning`。请求中传入 `include_reasoning: false` 可只返回答复。
- **主存容量建议** · 系统内存建议至少 64 GiB，同机运行其他服务时建议 128 GiB。四个 PP 阶段各有 4 GiB 锁页 KV 预算，合计最多 16 GiB。实测主机可用内存总量约 189 GiB，锁页 KV 实际分配约 10.9 GiB。建议值为模型加载、CPU offload 和运行时开销留出余量。
- 主存档为实验数据。实测容器在技术验证镜像上加载额外的 indexer 与 FlashQLA/GDP 修复文件，完成 CUDA Graph 捕获，标准测试输出正确，六项文本与图文质量测试全部通过。启动并发估算为 2.51×，整合 runtime 仍需复验。
- 使用 4 张 16 GiB Tesla T10、NVIDIA 驱动 615.71.09，以及本仓库 v0.3.6 定义的 NemoChonk 技术验证运行时。其固定的 vLLM 0.36.0rc1.dev217 底座属于运行时来源信息。表中启动容量来自引擎的 KV 池估算。固定预算独立于 GPU utilization。FP8 主存档使用每个 PP 阶段最多 4 GiB 锁页内存保存 KV。
- 速度单位为 tok/s，关闭前缀缓存。每请求使用 4,096/128 或 32,768/512 输入/输出 token。启动器单路测试使用高命中 `1 2 3 4` 续写，4K/128 取三次中位数，32K/512 取一次长测。双路预填充以总输入 token 除以两个请求均得到首 token 的时间，解码取两路共同解码窗口的合计吞吐。各端裁去窗口时长的 10%，每端最多 250 ms。双路各取三次中位数。
- 图文质量使用文本问答、480/512 像素纯色图和双色形状图验证。SM75 视觉编码器最后一层在 FP32 中保留 FFN 残差，经过 RMSNorm 后转回 FP16。
- NVFP4 和 FP8 指主模型稀疏 MQA 的 KV 精度。DSA indexer 仍使用 FP16。Prefill 使用 FlashQLA GDP，稀疏 MQA 在支持的形状上使用 FlashInfer FA2。

[上游 vLLM 模型支持](https://github.com/vllm-project/vllm/pull/75326)
