# NemoChonk Nano 95B

[English](README.md) · 简体中文

[返回 Profile 指南](../README.zh-CN.md)

## 目录结构

目录树末级目录存放下文表格链接的路线 `.env` 文件；正式路线与 `experimental/` 实验性路线统一位于同一模型目录树中。

```text
profiles/nemochonk-nano/
├── mxfp8_mxfp4/
│   └── 4x16G/
│       └── pp4/
└── experimental/
    └── mxfp8_mxfp4/
        └── 4x16G/
            └── pp4/
```

## mxfp8_mxfp4

权重 [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)

### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 测速 KV 预算 / 卡 | 启动 KV token | 并发 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [nomtp-nvfp4kv-pp4-2x180K-gpu-kv-text-only.env](mxfp8_mxfp4/4x16G/pp4/nomtp-nvfp4kv-pp4-2x180K-gpu-kv-text-only.env) | NVFP4 | AR | 2 × 180,000 | 576 MiB | 363,461 | 1 | 3,343 / 35.1 | 4,997 / 33.9 |
| [nomtp-nvfp4kv-pp4-2x180K-gpu-kv-text-only.env](mxfp8_mxfp4/4x16G/pp4/nomtp-nvfp4kv-pp4-2x180K-gpu-kv-text-only.env) | NVFP4 | AR | 2 × 180,000 | 576 MiB | 363,461 | 2 | 3,808 / 69.9 | 3,454 / 67.5 |
| [mtp3-nvfp4kv-pp4-1x210K-gpu-kv-text-only.env](mxfp8_mxfp4/4x16G/pp4/mtp3-nvfp4kv-pp4-1x210K-gpu-kv-text-only.env) | NVFP4 | MTP/3 | 1 × 210,000 | 576 MiB | 218,115 | 1 | 3,315 / 76.0 | 5,034 / 50.0 |
| [mtp3-nvfp4kv-pp4-1x72K-gpu-kv-text-image.env](mxfp8_mxfp4/4x16G/pp4/mtp3-nvfp4kv-pp4-1x72K-gpu-kv-text-image.env) | NVFP4 | MTP/3 | 1 × 72,000 | 256 MiB | 78,620 | 1 | 2,514 / 72.7 | 5,400 / 44.0 |
| [mtp3-fp8kv-pp4-1x56K-gpu-kv-text-image.env](mxfp8_mxfp4/4x16G/pp4/mtp3-fp8kv-pp4-1x56K-gpu-kv-text-image.env) | FP8 | MTP/3 | 1 × 56,000 | 256 MiB | 60,307 | 1 | 3,199 / 73.9 | 5,393 / 41.2 |

在仓库根目录执行 `./build.sh --with-nemochonk`，然后用 Launcher 选择 PP4 配置。表格保留 v0.3.6 技术验证环境的实测数据；v0.3.8 已按下文快速 prefill 设置复测这些路线。

## 实验性

以下路线位于 `profiles/nemochonk-nano/experimental/`，均设置 `EXPERIMENTAL=1`。

### mxfp8_mxfp4

权重 [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)

#### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 测速 KV 预算 / 卡 | 启动 KV token | 并发 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [nomtp-nvfp4kv-pp4-1x368K-gpu-kv-text-only.env](experimental/mxfp8_mxfp4/4x16G/pp4/nomtp-nvfp4kv-pp4-1x368K-gpu-kv-text-only.env) | NVFP4 | AR | 1 × 368,000 | 576 MiB | 373,935 | 1 | 3,281 / 34.6 | 4,971 / 33.5 |
| [mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env](experimental/mxfp8_mxfp4/4x16G/pp4/mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env) | FP8 | MTP/3 | 2 × 500,000 | 4,096 MiB | 1,257,206 | 1 | 2,076 / 47.0 | 4,664 / 34.1 |
| [mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env](experimental/mxfp8_mxfp4/4x16G/pp4/mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env) | FP8 | MTP/3 | 2 × 500,000 | 4,096 MiB | 1,257,206 | 2 | 2,991 / 83.8 | 4,609 / 62.6 |

实验性 1 × 368K 显存 KV 与 2 × 500K 主存 KV 路线；主存 KV 档位于 **Experimental profiles**。v0.3.8 复测和主存需求见下方说明。

## 说明

所有配置使用官方 MXFP8/MXFP4 权重和 4 张 16 GiB Tesla T10，全部采用 PP4。Humming 执行量化线性层和 MoE；CUDA Graph 捕获 1,024-token 的 PIECEWISE prefill 和 FULL decode。MTP/3 使用三 token 投机解码和 FP16 草稿注意力 KV。NVFP4 和 FP8 指主模型稀疏 MQA 的 KV 精度；DSA indexer 使用 FP16，预填充使用 FlashQLA GDP，稀疏 MQA 在支持的形状上使用 FlashInfer FA2。

### 快速 Prefill 设置

- 4×T10 配置为 FlashInfer KV 暂存设置单卡预算：FP8 为 32 MiB，NVFP4 为 64 MiB。该临时 FP16 缓冲区每个上下文 token 占 1 KiB，现作为单段预算使用：超过预算的长上下文会按有界分段处理 FP8 和 NVFP4 稀疏 MQA。每段把分页 KV 行收集到暂存缓冲区，运行 FlashInfer FA2 稀疏 MQA，并用自然对数 LSE 合并各段输出；未超出预算的短上下文保留单段路径。同一 prefill 批次内的多个请求共享一个可复用的暂存缓冲区。
- GPU 驻留的 SM75 indexer 将 `NEMO_INDEXER_PREFILL_MAX_TOKENS`（默认 32,768）作为单次分组 prefill 路径的上下文 token 阈值。更长上下文会在固定宽度分数 tile 上流式计算精确 top-k，使用有界的 4 MiB 分数工作区和更大的分组查询批次，不再退化为单行批次；环境变量和 Launcher 覆盖方式保持有效。
- 显存余量更大的机器可调高暂存预算，以减少长提示词的分段数与 LSE 合并次数。预算约束 FP16 K/V 暂存张量（以及请求的合并累加缓冲区），CUDA Graph 捕获和其他工作区也需要显存。两项设置独立于模型上下文上限、持久 KV 分配和并发 prefill 调度。
- 可在 Launcher 参数中加入 `--set NEMO_FLASHINFER_STAGING_MIB=128 --set NEMO_INDEXER_PREFILL_MAX_TOKENS=131072` 覆盖 Profile；用 `--print-config` 查看实际值。未指定时默认 FP16/FP8 为 32 MiB、NVFP4 为 64 MiB、indexer 为 32,768 token。原生构建可在启动前设置 `VLLM_NEMO_FLASHINFER_STAGING_MIB` 和 `VLLM_NEMO_INDEXER_PREFILL_MAX_TOKENS`。

### 测试说明

- Launcher 默认启用 Mistral reasoning parser。聊天 API 将答复放在 `content`，将解析后的思考放在 `reasoning`；传入 `include_reasoning: false` 可只返回答复。
- **主存容量建议**：系统内存建议至少 64 GiB，同机运行其他服务时建议 128 GiB。四个 PP 阶段各有 4 GiB 锁页 KV 预算，合计最多 16 GiB。实测主机可用内存约 189 GiB，锁页 KV 实际分配约 10.9 GiB。
- 主存 KV 档位于 **Experimental profiles** 菜单。表中实测关闭全局 **Prefix cache** 设置。实测容器在技术验证镜像上加载额外 indexer 与 FlashQLA/GDP 修复文件，完成 CUDA Graph 捕获，输出符合预期，并通过六项文本与图文质量测试。启动并发估算为 2.51×。
- 主存 KV 的 PIECEWISE 图捕获失败已由 [#341](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/341) 修复。开启和关闭 Prefix Cache 时，四个 PP rank 均成功捕获并重放 `FULL_AND_PIECEWISE`。开启缓存时，两条并发文本请求各命中 31,104 / 31,836 个 token，重复图文前缀命中 5,760 / 6,613 个 token。冒烟测试最长输入为 31,839 token；2 × 500K 档仍为实验配置。
- 在整合镜像上使用显存 NVFP4 KV 并开启 Prefix Cache 时，2 × 180K 自回归档在历史 576 MiB 预算下得到 347,852 个 KV token；调至 608 MiB 后得到 366,625 个 KV token，完成 PIECEWISE/FULL 图捕获，两条并发请求各命中 31,616 / 31,836 个 token。实验性 1 × 368K 档现使用每卡 640 MiB；4 × T10 开启 Prefix Cache 启动报告 406,309 个 KV token，四个 rank 完成图捕获并通过冒烟请求。表中吞吐保留关闭缓存时 576 MiB 的历史测试结果。
- 使用显存 FP8 KV 并开启 Prefix Cache 时，1 × 56K MTP/3 档启动报告 56,811 个 KV token，完成 PIECEWISE/FULL 图捕获；文本前缀命中 14,976 / 15,636 个 token，图文前缀命中 5,760 / 6,613 个 token。同一文本请求冷、热缓存下 token ID 完全相同。
- 测试使用 4 张 16 GiB Tesla T10、NVIDIA 驱动 615.71.09 和本仓库 v0.3.6 NemoChonk 技术验证运行时，其固定的 vLLM 0.36.0rc1.dev217 底座属于运行时来源信息。启动容量来自引擎 KV 池估算；固定预算独立于 GPU utilization；FP8 主存档每个 PP 阶段最多使用 4 GiB 锁页内存保存 KV。
- 4×T10 PP4 暂存测速对比了基于父提交的 `vllm-2080ti:0.3.8` 镜像与 v0.3.8 分段运行时（关闭前缀缓存；`bench_chat` 流式测量、`max_tokens=1`，此时其 TTFT 回退为总耗时）。NVFP4 210K profile：4K（3,923 token）2,835 → 2,859 tok/s，32K（30,235 token）4,900 → 4,901 tok/s，116,972 token 2,105 → 3,392 tok/s（+61.1%，前后各一次）。FP8 56K profile：4K 2,966 → 2,908 tok/s（5 次中位数，含预热爬升；第 5 次稳态仅 +0.3%），8K（8,210 token）4,117 → 4,067 tok/s（prefill -1.2%），32K 5,130 → 5,137 tok/s（+0.1%），46,803 token 2,272 → 4,738 tok/s（+108.5%，前后各一次）。两个 profile 的长上下文填充探针均回答 `PINEAPPLE`。
- 在整合镜像 `vllm-2080ti:0.3.8-nemo-vllm0.36.0rc1.dev217` 上使用 `tools/profile_request.py` completions 复测（关闭前缀缓存、` 1 2 3 4` 合成续写）：NVFP4 210K 的 116,972-token prefill 为 3,441 tok/s；FP8 56K 的 46,803-token prefill 为 5,018 tok/s；2 × 180K 608 MiB 档报告 383,076 个 KV token（2.13×），128/8096 双路合计解码 68.4 tok/s；实验性 2 × 500K host-KV 档报告 1,257,206 个 KV token（2.51×），完成图捕获并通过文本与图像卡片检查（含 OCR `K7P`）。所有精确 token 续写请求均一致，零预抢占。
- 速度单位为 tok/s，关闭前缀缓存。每请求使用 4,096/128 或 32,768/512 输入/输出 token。单路测试使用高命中 `1 2 3 4` 续写，4K/128 取三次中位数，32K/512 取一次。双路预填充以总输入 token 除以两路均得到首 token 的时间；解码取共同解码窗口内的合计吞吐，各端裁去 10% 最多 250 ms。双路各取三次中位数。
- 图文质量用文本问答、480/512 像素纯色图和双色形状图验证。SM75 视觉编码器最后一层在 FP32 中保留 FFN 残差，经 RMSNorm 后转回 FP16。

[上游 vLLM 模型支持](https://github.com/vllm-project/vllm/pull/75326)
