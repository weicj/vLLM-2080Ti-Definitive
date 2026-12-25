# NemoChonk Nano 95B · 4×T10

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../README.zh-CN.md)

在 v0.3.7 仓库根目录执行 `./build.sh --with-nemochonk`，然后用 Launcher 选择 PP4 配置。下表保留 v0.3.6 技术验证环境的实测数据。

使用官方 MXFP8/MXFP4 权重和 4 张 16 GiB Tesla T10，全部采用 PP4。Humming 执行量化线性层和 MoE。CUDA Graph 捕获 1,024-token 的 PIECEWISE prefill 和 FULL decode。MTP/3 档启用三 token 投机解码，草稿注意力 KV 使用 FP16。[官方权重](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)

| Profile | 上下文 | 测速 KV 预算 / 卡 | 启动 KV token | 并发 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [NVFP4 · 纯文本 · 自回归（实验）](../../experimental/nemochonk-nano/4xT10/nomtp-nvfp4kv-pp4-1x368K-gpu-kv-text-only.env) | 1 × 368,000 | 576 MiB | 373,935 | 1 | 3,281 / 34.6 | 4,971 / 33.5 |
| [NVFP4 · 纯文本 · 自回归](nomtp-nvfp4kv-pp4-2x180K-gpu-kv-text-only.env) | 2 × 180,000 | 576 MiB | 363,461 | 1 | 3,343 / 35.1 | 4,997 / 33.9 |
| [NVFP4 · 纯文本 · 自回归](nomtp-nvfp4kv-pp4-2x180K-gpu-kv-text-only.env) | 2 × 180,000 | 576 MiB | 363,461 | 2 | 3,808 / 69.9 | 3,454 / 67.5 |
| [NVFP4 · 纯文本 · MTP/3](mtp3-nvfp4kv-pp4-1x210K-gpu-kv-text-only.env) | 1 × 210,000 | 576 MiB | 218,115 | 1 | 3,315 / 76.0 | 5,034 / 50.0 |
| [NVFP4 · 图文 · MTP/3](mtp3-nvfp4kv-pp4-1x72K-gpu-kv-text-image.env) | 1 × 72,000 | 256 MiB | 78,620 | 1 | 2,514 / 72.7 | 5,400 / 44.0 |
| [FP8 · 图文 · MTP/3](mtp3-fp8kv-pp4-1x56K-gpu-kv-text-image.env) | 1 × 56,000 | 256 MiB | 60,307 | 1 | 3,199 / 73.9 | 5,393 / 41.2 |
| [FP8 · 图文 · MTP/3 · 主存 KV（实验）](../../experimental/nemochonk-nano/4xT10/mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env) | 2 × 500,000 | 4,096 MiB | 1,257,206 | 1 | 2,076 / 47.0 | 4,664 / 34.1 |
| [FP8 · 图文 · MTP/3 · 主存 KV（实验）](../../experimental/nemochonk-nano/4xT10/mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env) | 2 × 500,000 | 4,096 MiB | 1,257,206 | 2 | 2,991 / 83.8 | 4,609 / 62.6 |

## 测试口径

- Launcher 默认启用 Mistral reasoning parser。聊天 API 将答复放在 `content`，将解析后的思考放在 `reasoning`。请求中传入 `include_reasoning: false` 可只返回答复。
- **主存容量建议** · 系统内存建议至少 64 GiB，同机运行其他服务时建议 128 GiB。四个 PP 阶段各有 4 GiB 锁页 KV 预算，合计最多 16 GiB。实测主机可用内存总量约 189 GiB，锁页 KV 实际分配约 10.9 GiB。建议值为模型加载、CPU offload 和运行时开销留出余量。
- 主存 KV 档位于 **Experimental profiles** 菜单。表中实测关闭了全局 **Prefix cache** 设置。实测容器在技术验证镜像上加载额外的 indexer 与 FlashQLA/GDP 修复文件，完成 CUDA Graph 捕获，标准测试输出正确，六项文本与图文质量测试全部通过。启动并发估算为 2.51×。
- 主存 KV 的 PIECEWISE 图捕获失败已由 [#341](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/341) 修复。开启和关闭 Prefix Cache 时，四个 PP rank 均成功捕获并重放 `FULL_AND_PIECEWISE`。开启缓存时，两条并发文本请求各命中 31,104 / 31,836 个 token，重复图文前缀命中 5,760 / 6,613 个 token。冒烟测试最长输入为 31,839 token。2 × 500K 档仍为实验配置。
- 在整合镜像上使用显存 NVFP4 KV 并开启 Prefix Cache 时，2 × 180K 自回归档以历史测速的 576 MiB 预算得到 347,852 个 KV token。将预算调至 608 MiB 后，启动报告 366,625 个 KV token，完成 PIECEWISE 和 FULL 图捕获，两条并发请求各命中 31,616 / 31,836 个 token。1 × 368K 实验档现使用每卡 640 MiB。在 4 × T10 上开启 Prefix Cache 后，启动报告 406,309 个 KV token，四个 rank 完成图捕获，并通过 Launcher 冒烟请求。表中吞吐保留关闭缓存时使用 576 MiB 的历史测试结果。
- 使用显存 FP8 KV 并开启 Prefix Cache 时，1 × 56K MTP/3 档启动报告 56,811 个 KV token，完成 PIECEWISE 和 FULL 图捕获。文本前缀命中 14,976 / 15,636 个 token，图文前缀命中 5,760 / 6,613 个 token。同一文本请求在冷、热缓存下生成的 token ID 完全相同。
- 使用 4 张 16 GiB Tesla T10、NVIDIA 驱动 615.71.09，以及本仓库 v0.3.6 定义的 NemoChonk 技术验证运行时。其固定的 vLLM 0.36.0rc1.dev217 底座属于运行时来源信息。表中启动容量来自引擎的 KV 池估算。固定预算独立于 GPU utilization。FP8 主存档使用每个 PP 阶段最多 4 GiB 锁页内存保存 KV。
- 速度单位为 tok/s，关闭前缀缓存。每请求使用 4,096/128 或 32,768/512 输入/输出 token。启动器单路测试使用高命中 `1 2 3 4` 续写，4K/128 取三次中位数，32K/512 取一次长测。双路预填充以总输入 token 除以两个请求均得到首 token 的时间，解码取两路共同解码窗口的合计吞吐。各端裁去窗口时长的 10%，每端最多 250 ms。双路各取三次中位数。
- 图文质量使用文本问答、480/512 像素纯色图和双色形状图验证。SM75 视觉编码器最后一层在 FP32 中保留 FFN 残差，经过 RMSNorm 后转回 FP16。
- NVFP4 和 FP8 指主模型稀疏 MQA 的 KV 精度。DSA indexer 仍使用 FP16。Prefill 使用 FlashQLA GDP，稀疏 MQA 在支持的形状上使用 FlashInfer FA2。

[上游 vLLM 模型支持](https://github.com/vllm-project/vllm/pull/75326)
