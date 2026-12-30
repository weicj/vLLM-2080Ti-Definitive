# Muse-Glimmer 1.5 30B 测速参考

[English](muse-glimmer-benchmarks.md) · [Muse-Glimmer Profile](../profiles/muse15-30b/README.zh-CN.md)

当前配置与吞吐见模型指南。本文记录测试口径、v0.3.8 自动 KV 实测，并保留 v0.3.7 和早期 post1 的实测结果。

DFlash2 `n=7` 与 `n=15` 的补充实测（Launcher 真实任务、GSM8K/HumanEval E2E 及 100% 草稿接受率对照）见 [Muse-Glimmer DFlash2 投机宽度：n=7 对 n=15](muse-glimmer-dflash2-width.zh-CN.md)。

## v0.3.8 自动 KV 档实测

v0.3.8 移除 Muse-Glimmer NVFP4、FP8 KV、INT4 和 INT8 profile 的固定 `KV_CACHE_MIB` 预算，让 vLLM 根据可用显存分配每张卡的 KV 池。所有发布的 NVFP4、FP8 KV、INT4 与 INT8 档都支持图文输入；Muse 视觉 MLP 在 TP rank 间做张量并行分片，低显存的 2 × T10 和 FP8 TP4 档设置 `SKIP_MM_PROFILING=1` 以跳过多模态 profiling 峰值，同时推理时仍启用视觉塔。表中数据使用最终 v0.3.8 镜像（`vllm-2080ti:0.3.8-vllm0.34.0`，vLLM 0.34.0，CUDA 13.0，FlashInfer 0.7.3），在 Tesla T10 上测得，INT8 还包含 `docker/sm75/patches/humming/humming-int8-epilogue-scale.patch`。发布的 INT4 1 × 1M、INT4 FP8 KV 2 × 400K 和 NVFP4 FP8 KV 1 × 900K 档已在最终镜像上独立复测（见下文）；4 × 262K 行在包含更新后 4 路分页暂存补丁的派生镜像上复测（见下文）。2 × T10 TP2 使用同一 PCIe switch 的一对卡（本次复测的 INT4 档使用另一对同 switch 卡；8 × 170K 档同样使用同 switch 卡），4 × T10 TP2 × PP2 使用同一 PCIe switch 的 4 × T10，4 × T10 TP4 使用同一 PCIe switch 的 4 × T10。测试使用 fast 模式、配套 DFlash2/7 草稿和 FP16 草稿 KV、解码 CUDA Graph、表中目标 KV 精度，关闭前缀缓存，并使用 ` 1 2 3 4` 合成续写。Launcher 标准测试流程为：预热一次 4K/128，随后连续三次 4K/128（取中位数）、一次 32K/512；当 profile 允许一路以上并发时，再按 profile 并发数发送一次 128/8096（报告 N 路并发解码）。N 路并发解码在重叠区间两端各裁去 10%，每端最多 250 ms。所有正式采样均通过 token 数与重复续写校验。除特别注明外，调度参数为 512-token prefill 上限和 1 步间隔（`512 / 1`）；TP2 × PP2 NVFP4 4 × 1M 使用 `256 / 1`，8 × 512K 使用 Launcher 默认的 `128 / 4`。

2 × T10 通过视觉 MLP 张量并行分片把每卡模型加载从 12.09 GiB 降到 10.68 GiB；配合 `SKIP_MM_PROFILING=1`，自动 KV 分配在 NVFP4 档可提供 3.1–3.4 GiB KV（每行启动容量见表格）。模型原生 `max_position_embeddings` 为 1,048,576，因此单路档为 1 × 1M；NVFP4 多路档在共享 KV 池中分配 2 × 750K、4 × 375K 和 8 × 170K，FP8 KV 档为 1 × 900K，INT4 档为 1 × 1M、2 × 650K、4 × 262K 和 FP8 KV 2 × 400K。1 × 1M INT4 档分配 3.2 GiB（1,561,356 token），2 × 650K 档分配 2.8 GiB（1,308,349 token，2.01× 650,000），4 × 262K 档分配 2.6 GiB（1,077,111 token，4.11× 262,144），FP8 KV 2 × 400K 档分配 908,714 token（2.27× 400,000）。早期 2 × 1M/4 × 512K/8 × 256K 档需要约 2M token，在 16 GiB 卡上只能以纯文本运行，因此改为上述多模态档位。4 × T10 FP8 TP4 通过视觉 MLP 分片把每卡加载从 12.68 GiB 降到 10.58 GiB；配合 `SKIP_MM_PROFILING=1` 和 `GPU_UTIL=0.92`，准入 1,067,528 KV token（1.02×），可启用视觉塔运行 1 × 1M。其余 4 × T10 NVFP4、FP8 与 INT8 TP2 × PP2 档同样使用图文输入。图像使用检查点默认 token 处理（`processor_config.json` 中 `max_image_tokens` 为 4096）；v0.3.8 移除此前 profile 中的 512 token 覆盖以保留图像细节。1280×960 图像卡片检查在 2 × T10 INT4 FP8 KV 2 × 400K 档（908,714 token）与最终镜像的 NVFP4 FP8 KV 1 × 900K 档（1,011,828 token）上均产生 1,532 个图像 token，并读出两段文字和全部颜色、识别出三角形与矩形，但把蓝色圆形描述为“oval”（早期 2 × 262K 运行同样如此，严格匹配“circle”会失败）；2 × T10 NVFP4/INT4、4 × T10 FP8 TP4 和两个 INT8 档均通过小图卡片 OCR/颜色/形状冒烟检查。自动 KV 分配在 TP2 × PP2 流水线上可能超过其报告的 fit（每级 0.15–0.49 GiB），8 路 profile 还需要为 CUDA Graph 捕获留出额外空间。因此所有 TP2 × PP2 自动 KV profile 使用 `GPU_UTIL=0.92`，其中 8 × 512K 使用 `0.90`，INT8 2 × 750K 使用 `0.91`；2 × T10 8 × 170K 使用 `0.925`，为 8 路 CUDA Graph 和 prefill 留出余量，FP8 TP4 1 × 1M 使用 `0.92`，4 × T10 TP4 NVFP4 档使用 `0.90` 为 DFlash2 Graph 捕获留出余量，其余自动 KV NVFP4/FP8 档使用 `0.94`。INT4 档 1 × 1M 使用 `GPU_UTIL=0.92`，2 × 650K 使用 `0.90`，4 × 262K 使用 `0.89`，FP8 KV 2 × 400K 使用 `0.91`，为两路并发和暂存 prefill 留出激活显存余量；FP8 KV 档在 `0.94` 下曾将 KV 扩到 1,007,175 token 并在首个 4K prefill OOM。

INT4 档同样使用自动 KV 分配。符合条件的 prefill 批次在每卡 `MUSE_INT4_FLASHINFER_STAGING_MIB` 分块预算内将 KV 页暂存为 FP16 交给 FlashInfer（TP2 默认 32 MiB，每块容纳 4,096 个 FP16 页，即 65,536 个 token；4 路 4 × 262K 档按 16 MiB（2,048 页 / 32,768 token）的 Launcher 暂存预算验证，以便在 `GPU_UTIL=0.89` 下保留运行时余量；该设置为 Launcher 级状态，不写入路线 Profile（默认 32 MiB））。该暂存路径支持调度器准入的并发 prefill 批次，plan 槽位按活跃形状动态增长，并按当前 plan 形状的 `workspace_size()` 分配 FlashInfer float 与 int workspace，而不是固定分配（接口不可用时回退 64 MiB float / 8 MiB int 默认分配）。超过预算的 KV 前缀会按页切分为不超过该预算的块，逐块交由 FlashInfer 计算，再以 float32、base-2 LSE 在线 softmax 合并（非因果前缀块加每个请求末尾的因果块）；解码和不满足条件的批次使用 Triton。1 × 1M 档通过了 4K/128、32K/512、70,000-token fallback、图像卡片 OCR/颜色/形状和文本检查；2 × 650K 档通过了 4K/128、32K/512、2 路 128/8096 并发和图像卡片 OCR/颜色/形状检查，并在 `GPU_UTIL=0.90` 下通过满上下文 2 × 650K 压力检查（0.91 在 64K/256 请求的 DFlash2 隐状态暂存阶段 OOM）；0.90 分配 1,308,349 个启动 KV token（2.01× 650,000）。4 路 4 × 262K 档使用 `GPU_UTIL=0.89`（1,077,111 token，4.11× 262,144），现启用分页暂存 INT4 FlashInfer FA2 prefill（测量时使用 16 MiB Launcher 暂存预算）；在更新补丁上测得 4K/128 2,438.13 / 180.23（三次中位数）、32K/512 2,441.45 / 182.30、4 路 128/8096 聚合解码 469.02 tok/s，续写全部匹配，高于此前 Triton 回退路径的 1,584.94 / 178.08、468.91 / 182.48 与 466.43，并通过满上下文 4 路压力检查（4 路同时运行、零排队、无 OOM）。下表记录复测的 v0.3.8 INT4 数据，并验证已合入的 INT4 MMA 解码路径。INT8 Coder393 profile 现通过 `QUANTIZATION=humming` 选择 vLLM 的 Humming W8A8 引擎，并在应用 `docker/sm75/patches/humming/humming-int8-epilogue-scale.patch` 的 v0.3.8 配置上复测；仓库 Dockerfile 已将该补丁纳入 v0.3.8 镜像。SM75 补丁在收窄为 FP16 前以 FP32 将逐通道权重缩放应用到 INT32 累加器，而未打补丁的镜像会使 INT8 TP2 × PP2 输出崩坏。TP2 × PP2 从固定的 29/23 层分区和 2,200 MiB KV 预算改为 31/21 分区、自动 KV 分配（`GPU_UTIL=0.91`）和 2 × 750K 上下文；PP0/PP1 每卡加载分别为 10.57/10.65 GiB，KV 池为 3.18 GiB（1,512,735 token，2.02× 750K）。TP4 现使用自动 KV 分配（`GPU_UTIL=0.93`，948,782 token，3.62× 262,144）；`GPU_UTIL=0.94` 通过并分配到 995,328 token，选择 0.93 保留一档余量。两档均通过图像卡片 OCR/颜色/形状、语义和 65,158-token 自然填充聊天检索检查；检索按标称并发运行（TP4 单路、TP2 × PP2 双路），设置 `reasoning_effort=low` 和 `include_reasoning=false`，每条最终回答字段都包含指定密钥。

INT4 FP8 KV 2 × 400K 档改编自 [lepoulet1/VLLM-SM75-lepoulet](https://github.com/lepoulet1/VLLM-SM75-lepoulet) 提交 `7851c990`（Apache-2.0），并按本仓库 route schema 与自动 KV 分配调整；未照搬 fork 的 2,176 MiB 固定 KV 预算。最终镜像在同一 PCIe switch 的 2 × T10 上使用 Launcher fast 模式、DFlash2/7、FP16 草稿 KV、关闭前缀缓存、`--long-prefill-token-threshold 512 --prefill-schedule-interval 1` 以及使用 ` 1 2 3 4` 合成续写的 `tools/profile_request.py` 完成对照，结果如下：

| Profile | KV | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | 2 路并发 decode |
| --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-int4kv-2x650K-text-image.env](../profiles/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x650K-text-image.env) | INT4 group32 | 1,308,349 | 2,400.60 / 178.97 | 2,489.34 / 176.73 | 304.23 |
| [dflash2-fp8kv-2x400K-text-image.env](../profiles/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env) | FP8 | 908,714 | 2,301.11 / 198.61 | 2,439.45 / 197.23 | 348.23 |

FP8 KV 路线以更低的总 KV 容量和单路上下文（908,714 token / 2 × 400,000 对 1,308,349 token / 2 × 650,000）换取更高的单路 decode：4K/128 提升 11.0%，32K/512 提升 11.6%，2 路并发 decode 提升 14.5%，单路 prefill 低 2.0–4.1%。匹配的 INT4 group32 2 × 650K 基线已采用长上下文 prefill 余量更新（`GPU_UTIL=0.90`，1,308,349 个启动 KV token，2.01× 650,000）；此前的 `GPU_UTIL=0.91` 在 64K/256 请求的 DFlash2 隐状态暂存阶段 OOM。该路线走原生 FlashInfer FP8 prefill；早期 2 × 262K 档（`MAX_MODEL_LEN=262144`、`GPU_UTIL=0.91`）通过 128K/16 冷 prefill，实测 1,696.20 tok/s（TTFT 77.27 s，16 token 全部匹配）；INT4 KV 基线在 4K/32K 上激活了分页暂存 FlashInfer FA2 路径，但在其早先的 `GPU_UTIL=0.91` 下 128K/16 OOM。旧 2 × 262K 路由名通过 launcher 的旧档名映射解析到本 2 × 400K 档。两条路线均通过文本（17 × 23 = 391）与图像卡片（红色方块、蓝色圆形、`HELLO 42`）冒烟检查；所有实测续写均匹配，FP8 KV 运行无 KV 预抢占记录。FP8 KV 档的启动并发准入通过 2 × 400,000 检查（908,714 token，2.27×）；两路 399,900-token 全上下文压力（各 16 token 输出）均返回 HTTP 200，无 OOM、无预抢占。

| Route | Profile | Weights / target KV | Input | Context × concurrency | Startup KV tokens | Sched | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发解码 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 · TP2 | [dflash2-nvfp4kv-1x1M-text-image.env](../profiles/muse15-30b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env) | NVFP4 / NVFP4 | text+image | 1 × 1,048,576 | 1,659,521 | 512 / 1 | 1,108.74 / 190.59 | 1,080.08 / 191.52 | — |
| 2 × T10 · TP2 | [dflash2-nvfp4kv-2x750K-text-image.env](../profiles/muse15-30b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-2x750K-text-image.env) | NVFP4 / NVFP4 | text+image | 2 × 750,000 | 1,694,699 | 512 / 1 | 1,037.30 / 193.34 | 1,002.05 / 192.44 | 362.81 |
| 2 × T10 · TP2 | [dflash2-nvfp4kv-4x375K-text-image.env](../profiles/muse15-30b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-4x375K-text-image.env) | NVFP4 / NVFP4 | text+image | 4 × 375,000 | 1,620,501 | 512 / 1 | 1,024.18 / 192.50 | 1,012.54 / 193.61 | 582.07 |
| 2 × T10 · TP2 | [dflash2-nvfp4kv-8x170K-text-image.env](../profiles/muse15-30b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-8x170K-text-image.env) | NVFP4 / NVFP4 | text+image | 8 × 170,000 | 1,392,617 | 512 / 1 | 1,058.25 / 190.53 | 1,011.04 / 191.32 | 792.59 |
| 2 × T10 · TP2 | [dflash2-fp8kv-1x900K-text-image.env](../profiles/muse15-30b/nvfp4_w4a16/2x16G/tp2/dflash2-fp8kv-1x900K-text-image.env) | NVFP4 / FP8 | text+image | 1 × 900,000 | 1,016,025 | 512 / 1 | 1,092.49 / 191.69 | 1,104.28 / 192.35 | — |
| 2 × T10 · TP2 | [dflash2-int4kv-1x1M-text-image.env](../profiles/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-1x1M-text-image.env) | INT4 (W4A8) / INT4 group32 | text+image | 1 × 1,048,576 | 1,561,356 | 512 / 1 | 2,290.12 / 181.97 | 2,472.57 / 182.78 | — |
| 2 × T10 · TP2 | [dflash2-int4kv-2x650K-text-image.env](../profiles/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x650K-text-image.env) | INT4 (W4A8) / INT4 group32 | text+image | 2 × 650,000 | 1,308,349 | 512 / 1 | 2,337.94 / 177.87 | 2,474.87 / 180.01 | 314.56 |
| 2 × T10 · TP2 | [dflash2-int4kv-4x262K-text-image.env](../profiles/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x262K-text-image.env) | INT4 (W4A8) / INT4 group32 | text+image | 4 × 262,144 | 1,077,111 | 512 / 1 | 2,438.13 / 180.23 | 2,441.45 / 182.30 | 469.02 |
| 2 × T10 · TP2 | [dflash2-fp8kv-2x400K-text-image.env](../profiles/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env) | INT4 (W4A8) / FP8 | text+image | 2 × 400,000 | 908,714 | 512 / 1 | 2,301.11 / 198.61 | 2,439.45 / 197.23 | 348.23 |
| 2 × 2080Ti 22G · TP2 | [dflash2-int4kv-3x1M-text-image.env](../profiles/muse15-30b/int4_w4a8/2x22G/tp2/dflash2-int4kv-3x1M-text-image.env) | INT4 (W4A8) / INT4 group32 | text+image | 3 × 1,000,000 | 3,105,272 | 2048 / — | 3,599.73 / 258.30 | 3,121.66 / 261.99 | 516.57 |
| 4 × T10 · TP2 × PP2 | [dflash2-fp8kv-1x1M-text-image.env](../profiles/muse15-30b/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env) | FP8 (W8A16) / FP8 | text+image | 1 × 1,048,576 | 1,351,229 | 512 / 1 | 1,279.98 / 108.77 | 1,700.39 / 110.16 | — |
| 4 × T10 · TP2 × PP2 | [dflash2-fp8kv-2x560K-text-image.env](../profiles/muse15-30b/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-2x560K-text-image.env) | FP8 (W8A16) / FP8 | text+image | 2 × 560,000 | 1,283,030 | 512 / 1 | 1,337.19 / 109.86 | 1,672.24 / 110.07 | 201.17 |
| 4 × T10 · TP4 | [dflash2-fp8kv-1x1M-text-image.env](../profiles/muse15-30b/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x1M-text-image.env) | FP8 (W8A16) / FP8 | text+image | 1 × 1,048,576 | 1,067,528 | 512 / 1 | 1,153.82 / 150.18 | 1,244.45 / 154.59 | — |
| 4 × T10 · TP4 | [dflash2-nvfp4kv-2x1M-text-image.env](../profiles/muse15-30b/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-2x1M-text-image.env) | NVFP4 / NVFP4 | text+image | 2 × 1,048,576 | 4,099,284 | 512 / 1 | 1,229.40 / 196.58 | 1,366.50 / 196.77 | 347.41 |
| 4 × T10 · TP4 | [dflash2-nvfp4kv-4x512K-text-image.env](../profiles/muse15-30b/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-4x512K-text-image.env) | NVFP4 / NVFP4 | text+image | 4 × 512,000 | 3,885,972 | 512 / 1 | 1,281.62 / 197.99 | 1,353.96 / 201.43 | 571.83 |
| 4 × T10 · TP4 | [dflash2-nvfp4kv-8x256K-text-image.env](../profiles/muse15-30b/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-8x256K-text-image.env) | NVFP4 / NVFP4 | text+image | 8 × 256,000 | 3,530,452 | 512 / 1 | 1,270.79 / 194.34 | 1,352.81 / 202.29 | 825.87 |
| 4 × T10 · TP2 × PP2 | [dflash2-nvfp4kv-4x1M-text-image.env](../profiles/muse15-30b/nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-4x1M-text-image.env) | NVFP4 / NVFP4 | text+image | 4 × 1,048,576 | 4,541,838 | 256 / 1 | 1,438.55 / 162.58 | 1,715.63 / 166.04 | 502.62 |
| 4 × T10 · TP2 × PP2 | [dflash2-nvfp4kv-8x512K-text-image.env](../profiles/muse15-30b/nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-8x512K-text-image.env) | NVFP4 / NVFP4 | text+image | 8 × 512,000 | 4,131,877 | 128 / 4 | 1,530.48 / 164.42 | 1,766.00 / 166.14 | 721.07 |
| 4 × T10 · TP4 | [dflash2-fp8kv-1x262K-text-image.env](../profiles/muse15-30b/int8_w8a8/4x16G/tp4/dflash2-fp8kv-1x262K-text-image.env) | INT8 (W8A8) / FP8 | text+image | 1 × 262,144 | 948,782 | 512 / 1 | 1,287.13 / 152.03 | 1,427.61 / 154.44 | — |
| 4 × T10 · TP2 × PP2 | [dflash2-fp8kv-2x750K-text-image.env](../profiles/muse15-30b/int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x750K-text-image.env) | INT8 (W8A8) / FP8 | text+image | 2 × 750,000 | 1,512,735 | 512 / 1 | 1,576.15 / 110.42 | 2,187.74 / 110.49 | 187.56 |

最终镜像复测（独立复跑；上表仍保留匹配对照 / 建立各档时的原始数据；`vllm-2080ti:0.3.8-vllm0.34.0`，fast 模式，DFlash2/7，关闭前缀缓存，` 1 2 3 4` 合成续写）：INT4 1 × 1M 4K/128 **2,400.6 / 180.0**、32K/512 **2,484.5 / 178.6**、131072/16 1,736.0 tok/s（1,561,356 KV token，零预抢占，token 一致）；INT4 FP8 KV 2 × 400K 4K/128 **2,301.11 / 198.61**、32K/512 **2,439.45 / 197.23**、2 路并发聚合解码 **348.23** tok/s（908,714 KV token，2.27× 400,000，零预抢占，token 一致；两路 399,900-token + 16 输出全上下文压力均返回 HTTP 200，无 OOM、无预抢占）；NVFP4 FP8 KV 1 × 900K 4K/128 1,311.2 / 191.6、32K/512 1,310.8 / 195.5（1,011,828 KV token，token 一致），小图与 1280×960 图像卡片均通过（1,532 图像 token）；INT8 TP4 4K/128 1,287.1 / 152.0、32K/512 1,427.6 / 154.4（948,782 KV token，65,158-token 检索匹配，零预抢占）。4 × 262K 行在由当前开发树构建的预发布测试镜像（在 `vllm-2080ti:0.3.8-vllm0.34.0` 上替换本分支 `int4_fi_prefill.py`）上复测：4K/128 2,438.13 / 180.23、32K/512 2,441.45 / 182.30、4 路聚合解码 469.02 tok/s，启动 KV 1,077,111 token，token 一致。该 4 × 262K 分页暂存路径数据及满上下文检查在最终镜像按本分支重建前不能视为已发布最终镜像结论。

已发布最终镜像上的满上下文并发压力检查（`vllm-2080ti:0.3.8-vllm0.34.0`、fast 模式、DFlash2/7、开启前缀缓存、压力脚本调度 `128 / 4`、满上下文减 256 输出 token 的 prompt、保持 22 秒并每 2 秒健康检查）在 INT4 2 × 650K、INT4 FP8 KV 2 × 400K、NVFP4 2 × 750K、4 × 375K、8 × 512K、4 × 1M（TP2 × PP2）、2 × 1M（TP4）、4 × 512K（TP4）、8 × 256K（TP4）和 FP8 2 × 560K 上均无 OOM 且服务保持存活；4 × 262K 分页暂存路径的满上下文检查限定于上文派生镜像。NVFP4 8 × 170K 档使用 `GPU_UTIL=0.925`（1,392,617 个启动 token，8.19× 170K）；在原先的 `0.93` 下首个满上下文批次即 OOM。`0.925` 下将长 prefill 上限设为 64 时（`512 / 64`，8 路同时运行、零排队、KV 使用率 10.4%），8 个满上下文请求全部并发且无 OOM；压力脚本默认的 `512 / 128` 上限一次只调度 4 条长 prefill、其余 4 条排队（这是调度上限，不是 KV 容量不足）。

2 × 2080Ti 22G 3 × 1M 行来自外部 2 × RTX 2080 Ti 22 GiB 测试报告：使用 `MAX_BATCHED_TOKENS=2048` 和 `GPU_UTIL=0.92`，开启前缀缓存且 benchmark 使用唯一前缀，启动 KV 池为 3,105,272 token（3.11× 1,000,000）。4K/128 与 32K/512 为单路 prefill / decode，最后一列为 3 路 128/8096 共享区间合计 decode。图像冒烟通过；该报告未写明 prefill interval，且未在同一 PCIe switch 的 T10 双卡上复跑；profile 已通过仓库 schema、launcher 配置及 3 × 1,000,000 准入容量检查。

### SM75 通用 W8A8/W4A8 后端对比

默认 SM75 镜像还安装与模型无关的 `vllm_sm75_wint8` 算子（`docker/sm75/runtime/w_int8/`）以及 `sm75-wint8.patch` Humming 分发补丁。较早的分支对比在同一 PCIe switch 的 4 × T10 上测得通用 W8 路径 4K/128 为 1,236.95 / 143.65 tok/s、32K/512 为 1,438.42 / 147.90，Humming 为 1,262.16 / 149.08 与 1,471.29 / 153.33。后续一次优化为激活量化内核加入逐通道快路径、分块预取和直接写码，但通用 W8 路径仍落后于 Humming，因此默认分发策略改为只自动升级符合条件的 W4（`pack-quantized`）层；W8（`int-quantized`）层默认继续走 Humming，只有设置 `VLLM_SM75_WINT8_LINEAR=force` 或显式 `--quantization sm75_wint8` 时才启用通用路径。

下列匹配复测使用同一份 v0.3.8 `Dockerfile` 构建的两个预发布镜像：未加入新运行时的基线镜像，以及加入运行时和补丁的测试镜像。两者使用同一组同一 PCIe switch 下的四卡，并采用等价的 Launcher 直接启动参数、fast 模式、DFlash2/7、FP16 草稿 KV、解码 CUDA Graph、关闭前缀缓存、`--long-prefill-token-threshold 512 --prefill-schedule-interval 1`，以及相同的 4K/128（预热加三次中位数）与 32K/512（单次）合成续写口径。每个实测请求均生成预期的 `1 2 3 4` 续写 token；两个镜像均通过图像卡片 OCR/颜色/形状检查与启动 KV 容量检查。

Muse-Glimmer-1.5-30B-Coder393-EfficientThink INT8，TP4，FP8 主 KV，同一 PCIe switch 下的 4 × T10（两个镜像使用同一组四卡），`dflash2-fp8kv-1x262K-text-image.env`：

| 后端 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: |
| Humming W8A8 基线（匹配对照） | 410,974 | 1,320.28 / 143.56 | 1,477.88 / 145.34 |
| 通用 `vllm_sm75_wint8`（强制 W8；`VLLM_SM75_WINT8_LINEAR=force` 或显式配置） | 410,974 | 1,285.13 / 137.91 | 1,435.75 / 140.48 |

优化后的强制通用 W8 路径的 prefill 仍比匹配 Humming 慢 2.7–2.9%，decode 慢 3.3–3.9%；因此默认 `auto` 让 W8 继续走 Humming，发布的 Muse INT8 档保持现有 Humming 路线。采用最终 W8 走 Humming 的默认策略后，测试镜像在同一 PCIe switch 的 4 × T10 上 4K/128 实测 1,317.77 / 151.39 tok/s、32K/512 为 1,452.18 / 153.06（启动 KV 410,974 tokens），日志中无 `SM75 generic` W8 分发记录，图像卡片与续写检查均通过。`VLLM_SM75_WINT8_LINEAR=off` 会让 Humming 配置强制走上游 Humming 路径，显式 `--quantization sm75_wint8` 对符合条件的层强制启用通用路径。Muse-Glimmer-1.5-30B-INT4 使用未改动的 fractional-Q4 `libw4a8.so` 快速路径：在同一 PCIe switch 的 2 × T10 pair 和 `dflash2-int4kv-1x1M-text-image.env` 上，测试镜像 4K/128 为 2,508.28 / 180.03、32K/512 为 2,487.50 / 179.86；基线为 2,439.53 / 178.05 与 2,457.83 / 180.47；两者启动 KV tokens 均为 1,561,356，图像卡片与续写检查均通过（差异在运行波动范围内）。

### SM75 Muse W4A8 decode 内核调优

SM75 fractional-Q4 的 `w4a8.cu`/`libw4a8.so` 保持 prefill 主核（`M >= 65`）不变，新增小 batch 非 volatile decode 内核：`M 1–8` 用 MSTEPS 1、`M 9–16` 用 MSTEPS 2、`M 33–64` 用 MSTEPS 8 与 64 行窄 N CTA；`M 17–32` 保持已发布的 MSTEPS 4 小核。full token tile 的 `token_scales` 读取增加 `lane < 16` 守卫，修复精确尺寸 workspace（`rows = 2048`、对齐的 `rows > 2048` 或 graph capture 私有存储）下 128 字节尾部越界读。

kernel-only decode 延迟（µs，shipped → tuned）：qkv M16/64 72.9/91.4 → 52.0/72.8；gate 72.4/92.0 → 51.4/72.9；o 27.2/42.0 → 23.0/32.7；gate_up 183.4/382.3 → 180.8/330.2；down 117.5/195.6 → 96.5/146.4；M17–32 与 shipped 路径在运行噪声内。prefill 五形状加权 M512 持续吞吐 84.67 TOPS（宽 `gate_up`/`down` 形状为 90–95 TOPS；小 N 的 qkv/gate 仍是限制形状），prefill 主核未改动。

2 × T10 端到端（Muse-Glimmer-1.5-30B-INT4、TP2、DFlash2/7、GPU P0 1590MHz）在运行波动内：4K/128 prefill 2,753–2,840 → 2,868 tok/s，decode 162–165 → 165.3–165.8 tok/s；32K/512 prefill 2,461–2,485 → 2,484–2,507 tok/s，decode 99.5–99.8 → 100.0–100.1 tok/s。质量门禁（chat、JSON、tool、27K 长上下文、图像 placeholder、GSM8K 4 题、3 次重复）相对 shipped 库 token IDs 完全一致、`max|Δlogprob| = 0`、`ΔNLL = 0`；精确形状/ canary / CUDA graph 检查以及 compute-sanitizer 的 memcheck/racecheck/synccheck 均 0 错误。
### SM75 通用 W8A8 per-warp 内核对比

通用 `vllm_sm75_wint8` W8A8 内核新增 4 × 2 warp 分块 CTA 路径（CTA 128 × 128，每 warp 64 × 32，warp 私有 16-token 共享内存 epilogue），用于 `group_size=0` 且 `m >= 256` 的 W8。它保留已有的边界修复：row-tile 与尾 token clamp、尾 token 零操作数、统一的 epilogue 共享内存 stride 与大小，以及 >64 KiB 共享内存守卫。符合条件的 W8 per-channel 形状全部派发到 per-warp 内核；原先不可达的 direct 内核及其 launcher 已在本改动中移除。`VLLM_SM75_WINT8_LINEAR=auto` 默认策略不变：W8 仍走 Humming，只有设置 `VLLM_SM75_WINT8_LINEAR=force` 或 `--quantization sm75_wint8` 时才走通用路径。

匹配的端到端测试在同一个 PCIe switch 上的 4 × T10（TP4）逐个启动服务完成，使用 Muse-Glimmer-1.5-30B-Coder393-EfficientThink INT8、TP4、FP8 目标 KV、DFlash2/7 与 FP16 草稿 KV、解码 CUDA Graph、关闭前缀缓存、`--long-prefill-token-threshold 512 --prefill-schedule-interval 1`，以及仓库 Launcher 标准口径（`/v1/completions` token-ID 提示词、重复 ` 1 2 3 4`、预热加三次 4K/128 取中位数、一次 32K/512、`GPU_UTIL=0.90`）。每个实测请求的 token ID 均与预期一致。拓扑复核让两臂继续使用同一 PCIe switch 上的 4 × T10，并按 ABBA 顺序（generic → new → new → generic）运行；表中给出同 switch 第一轮数值，括号内为第二轮：

| 路径 | 4K/128 prefill / decode | 32K/512 prefill / decode | 启动 KV tokens |
| --- | ---: | ---: | ---: |
| 0.3.8 发布通用 W8（`VLLM_SM75_WINT8_LINEAR=force`） | 1,521.37 / 130.42（第二轮：1,521.73 / 131.61） | 1,458.83 / 131.54（第二轮：1,456.51 / 133.62） | 800,768 |
| 新 per-warp W8（`VLLM_SM75_WINT8_LINEAR=force` + 重编译 `.so`） | 1,655.02 / 131.86（第二轮：1,654.94 / 132.62） | 1,577.29 / 132.02（第二轮：1,582.97 / 133.55） | 800,768 |
| Humming 默认（`VLLM_SM75_WINT8_LINEAR=auto`，暂定：此前跨 switch 测量，未在本轮同 switch 复测） | 1,547.03 / 128.12 | 1,485.69 / 125.06 | 807,496 |

同一 PCIe switch 上新内核相对发布通用版：4K/128 prefill +8.8%，decode +0.9%；32K/512 prefill +8.4%，decode +0.2%（基本持平；第二轮配对为 4K +1.1% / +0.8%，32K +0.4% / −0.1%）。per-warp 内核把强制通用路径的 prefill 提升约 8–9%，但未达到 80% 算力目标；默认 `auto`（W8 继续走 Humming）不变。Humming 行以及此前相对 Humming 的增益（prefill 4K +7.5%、32K +8.0%）仅作为旧跨 switch 测量的暂定参考保留。负载下两臂均在 P0 1,590 MHz 运行。

此前匹配轮次的质量门禁（`reasoning_effort=low`、`include_reasoning=true`、`muse_glimmer` reasoning/tool parser、`return_token_ids` 与 `logprobs`）：英文、中文、SQL、JSON、Python、工具调用、长上下文与收据图片提示在两条通用路径和 Humming 上均通过。发布通用路径与新 per-warp 路径在所有门禁提示及 4 题 GSM8K 上的生成 token ID 和 logprobs 完全一致，三次重复的 text/reasoning/token ID/logprobs 也逐位一致。Humming 在 4 题 GSM8K 上同样得分 4/4 且语义正确，但在解码 CUDA Graph 下并非确定性（例如同一提示三次重复长度为 57/52/52 tokens）。门禁本身在温度 0 下使用普通 `greedy` 采样。同 switch 复核中抽检 `chat_en` 与 `json_format`（各两次重复），发布通用与新 per-warp 两臂的 token ID、prompt token ID、logprobs 与 text/reasoning 再次逐位一致，且两次重复均确定。

per-warp 内核还通过了 `test_sm75_wint8_realpath.py`（288 个未对齐 N/K/offset/bias/尾行用例，与参考打包路径最大差 0.0）、`test_sm75_wint8_stress.py`（独立 int32 参考、尾 N、canary、CUDA Graph 捕获；6 例，bad=0）、`test_sm75_wint8_tail_guard.py`（CPU 索引安全模拟）以及 compute-sanitizer 的 memcheck/racecheck/synccheck（强制路径 0 errors / 0 hazards）。

### SM75 FlashInfer FP8 verify tile-Q 对比

默认 SM75 镜像应用 `docker/sm75/patches/muse/flashinfer-fp8-verify-tile-q.patch`，改编自 `lepoulet1/VLLM-SM75-lepoulet` 提交 `7851c990bcb4c087ba85b056b4084b5dc32e12e7`（`07-attn-glimmer.patch`，Apache-2.0；保留上游 FlashInfer 和 vLLM 声明）。在 SM75 上补丁通过 `MuseTileQ` 修改 FlashInfer FA2 planner：当打包 query 长度为 65–128、`head_dim`/`head_dim_qk` 为 128 且 KV 为 1 字节（FP8/FP4）时返回 `cta_tile_q=64`（上游为 128 行 tile）；其他形状保持上游 `FA2DetermineCtaTileQ` 结果。Muse-Glimmer DFlash2/7 校验步骤在 FP8 KV 上打包 8 query token × GQA 分组 16 = 128 行，因此 plan 从 128 变为 64。Dockerfile 还将 FA2 `batch_prefill.cu` 和 `batch_prefill_paged.cu` 的 include 指向打过补丁头文件的版本化副本（`scheduler_muse_tileq_v1.cuh`），使已有主机 FlashInfer JIT 缓存会重写生成的 host 源码并重编受影响的 batch-prefill 对象，而不会复用基线对象。

匹配对比在同一 PCIe switch 的 2 × T10（TP2，PP1）上进行：Muse-Glimmer-1.5-30B-NVFP4 及配套 DFlash2/7 草稿，`muse15-30b/nvfp4_w4a16/2x16G/tp2/dflash2-fp8kv-1x900K-text-image.env`，fast 模式，目标 FP8 KV、草稿 FP16 KV，解码 CUDA Graph，关闭前缀缓存（`DISABLE_PREFIX_CACHING=1`），贪心采样，使用显式 token ID 提示（4K/32K 为合成 ` 1 2 3 4` 重复，另加四个自然提示）。基线和补丁镜像由同一份 v0.3.8 Dockerfile 构建（基线 56 层，补丁镜像增加最后的 FlashInfer 层，已核对共享前缀）。每个镜像在独立服务会话中各运行两轮（每轮先预热一次 4K/128）；表中给出 decode 均值 ± 样本标准差、中位数与样本数 `n`，以及 prefill 均值。切换镜像时复用保存的主机缓存中已编译 FP8 模块；最终带版本化 include 的镜像另行用对象 mtime 晚于镜像头文件的基线缓存验证（生成源码变化、对象重编译、probe plan 128→64）。

| 测量（prompt / completion） | 基线 decode tok/s | 补丁后 decode tok/s | Decode 变化（均值 / 中位数） | 基线 → 补丁后 prefill tok/s |
| --- | --- | --- | ---: | ---: |
| 4K / 128 | 186.21 ± 3.21（中位 185.89，n=10） | 189.24 ± 1.77（中位 189.25，n=10） | +1.63% / +1.81% | 1,427.5 → 1,421.2 (-0.44%) |
| 4K / 512 | 189.00 ± 1.96（中位 189.21，n=6） | 193.24 ± 2.07（中位 192.77，n=6） | +2.24% / +1.88% | 1,406.2 → 1,398.8 (-0.52%) |
| 4K / 1,024 | 187.88 ± 0.97（中位 188.39，n=3） | 193.35 ± 2.18（中位 192.18，n=3） | +2.91% / +2.01% | 1,381.1 → 1,375.8 (-0.39%) |
| 32K / 512 | 189.02 ± 3.09（中位 189.95，n=6） | 193.74 ± 2.11（中位 193.23，n=6） | +2.49% / +1.73% | 1,278.0 → 1,274.4 (-0.28%) |

所有记录请求的 prompt/completion token 数与请求一致，缓存 token 为 0 且无错误；合成 4K/32K 请求在两个镜像上均接受全部草稿 token（接受率 1.0，平均接受长度 8.0）。直接 FlashInfer probe 验证 planner 条件：128 打包行、128 维 head、FP8 KV 在 full、SWA 和 batch-2 形状上 plan `cta_tile_q` 由 128 变为 64，输出有限，最大绝对误差 7.6e-6–1.1e-5；非目标 packed 64/144/16 行以及 16 query head/GQA-8 packed 64 形状保持上游 plan 且输出逐位一致。端到端贪心输出在全部五个会话（两轮基线、两轮补丁、另加一轮补丁复测）中对 4K/128（128 token）、32K/512（512 token）和四个 64-token 自然提示逐 token 一致。一个自然提示的草稿接受计数从基线 24/273（39 步）可重复地变为 25/266（38 步），但输出的 64 个 token ID 完全相同；其余三个自然提示的投机指标一致。单 kernel probe 计时在重复运行间波动较大，属于微基准噪声，不作为提速依据；上表端到端数据为实测收益。风险：此 planner 改动对 SM75 上所有 packed query 长度 65–128、128 维 head、1 字节 KV 的 FlashInfer FA2 调用生效（不限于 Muse）；数值扰动约 1e-5；升级 FlashInfer 时需复查补丁上下文。升级后首次运行会在 GPU 主机上编译受影响的 FP8 batch-prefill 模块，实测 JIT 编译约需 1–2 分钟。

下方历史表格保留当时的 profile 版本和实测结果；已移除的 profile 文件可通过 v0.3.7-post3 标签链接查看。

## Post1 测试口径

原 post1 实测使用 2026 年 12 月 21 日通过 `./build.sh` 构建的统一默认镜像，版本为 vLLM 0.34.0、CUDA 13.0 和 FlashInfer 0.7.3。TP2 与 TP4 分别使用同一 PCIe 交换芯片下的 2 × T10 pair 和 4 × T10 组。容器内可见的 GPU 和实际推理进程占用的 GPU 均核对了 UUID。每档使用官方权重和配套草稿、DFlash2/7、固定显存 KV 池和解码 CUDA Graph，测速关闭前缀缓存。

用新版 launcher 复现 post1 的调度口径时，加上 `--long-prefill-token-threshold 512 --prefill-schedule-interval 1`。

4K/128 取预热后三轮的中位数，32K/512 的轮数见各组结果。每条请求使用不同前缀，检查合成续写的实际 token。Prefill 为输入 token 总数除以从发送首条请求到所有请求各收到首个 token 的时间。单路 decode 统计首批输出之后的吞吐。并发 decode 统计所有请求重叠的解码区间，两端各裁去区间的 10%，每端最多 250 ms。图像检查在各档标称并发下同时发送不同颜色的图片。

四卡档的上下文以启动分配和并发准入核定，吞吐和内容检查覆盖表格中的输入长度。INT4 全局 attention 的 FlashInfer prefill 路径每块最多暂存分块预算内的 KV token（按页取整）；更长的前缀按页切分为不超过同一预算的块，以 float32、base-2 LSE 在线 softmax 合并，并以按页对齐、覆盖查询窗口的因果块结束。解码和不满足条件的批次复用打包 KV 的 Triton 路径。4 路 4 × 262K 档测量时使用 16 MiB Launcher 暂存预算，并按每个 plan 的 `workspace_size()` 结果分配 FlashInfer workspace。历史上原单路和双路 INT4 KV 预算分别设为每卡 2,048 MiB 和 1,792 MiB，为暂存缓冲留出空间，滑窗 attention 的 FlashInfer workspace 使用运行时默认值。v0.3.8 profile 改为上文所述的自动 KV 分配，`MUSE_INT4_FLASHINFER_STAGING_MIB` 分块预算则作为 Launcher 级设置，不写入路线 Profile。

> 历史对照保留当时的 profile 和测试设置。INT4 一节包含 W4A8 复测。

## 2xT10 · NVFP4

官方 NVFP4 权重在两张 16 GiB Tesla T10 上用 TP2 运行，使用基于 vLLM 0.34.0 的 0.3.7 镜像。三个档都支持图文输入，DFlash2 每步最多提议 7 个 token，解码使用 CUDA Graph。post1 的 Muse NVFP4 线性层使用 Humming。草稿端使用 FP16 KV。目标端 NVFP4 KV 在 SM75 FlashInfer FA2 attention 中使用打包的 E2M1 值，每 16 个值配一个 E4M3 缩放因子。 [模型卡](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [DFlash2 草稿](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)

显存 KV 预算为每卡 1,408 MiB。上下文上限含输入与生成。启动容量按实际分配的 KV 池统计，吞吐按表中的请求长度实测。

| Profile | Prefill token 预算 | 启动 KV token | 并发 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-1x600K-text-image.env](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.7-post3/profiles/2xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-1x600K-text-image.env) | 2,048 | 665,786 | 1 | 754 / 160.6 | 447 / 127.2 |
| [dflash2-nvfp4kv-2x260K-text-image.env](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.7-post3/profiles/2xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-2x260K-text-image.env) | 2,048 | 605,215 | 2 | 1,197 / 366.0 | 1,077 / 347.8 |
| [dflash2-fp8kv-1x320K-text-image.env](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.7-post3/profiles/2xT10/muse15-30b/nvfp4/dflash2-fp8kv-1x320K-text-image.env) | 2,048 | 383,988 | 1 | 1,031 / 160.6 | 972 / 161.7 |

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

### 统一默认镜像复测 · 2026-12-21

在 GPU 主机上直接执行 `./build.sh` 构建统一默认镜像，镜像标签为
`vllm-2080ti:0.3.7-post1-unified-default`。TP2 使用同一 PCIe switch 下的 2 × T10 pair。Launcher 自动选择
默认镜像、Humming 和 Muse 的 FlashInfer 路线。沿用原来的 Python LRU 和中文散文题目，
设置 `reasoning_effort=low`，输出上限为 1,024 tokens，预热后测三轮。Prefill 和
decode 都包含思考 token。Python 三轮都达到输出上限，散文三轮正常结束。

| Profile | 任务 | 输入 token | Prefill tok/s | Decode tok/s | 接受数 / 草稿数 |
| --- | --- | ---: | ---: | ---: | ---: |
| FP8 KV · 1 × 320,000 | Python LRU | 201 | 1,060.39 | 135.43 | 2,499 / 4,074 |
| FP8 KV · 1 × 320,000 | 中文散文 | 187 | 1,059.13 | 36.38 | 828 / 13,797 |

同一镜像还通过了 TP2 FP8 KV 320K、TP2 NVFP4 KV 600K 和 2 × 260K，以及 TP4 NVFP4 KV
双路 1,048K 和四路 500K 的容量、token 和图像检查。

### 启动示例

在仓库根目录执行 `./build.sh` 构建包含 post1 Muse 解码优化的默认镜像。示例使用当前多模态 NVFP4 KV profile，并关闭前缀缓存、开启统计日志以复现测速配置；post1 表格使用的 320K profile 链接在 v0.3.7-post3 标签下。选择 profile，配置本地路径和 GPU 编号，检查后去掉 `--print-config` 启动。

```bash
./launcher.sh --profile muse15-30b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1 --tp-size 2 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 --set DISABLE_LOG_STATS=0 --print-config
```

## 2xT10 · INT4

表中 Profile 数据来自 post2 镜像，每种输入长度取预热后三轮的中位数。双路测速使用与 post1 相同的 512-token 分块和 1 步间隔。以默认 128-token 分块和 4 步间隔运行时，双路 32K prefill 为 1,074 tok/s，三轮均未形成双路共同解码区间。

INT4 语言投影在 prefill 和 decode 都使用 Humming W4A8，激活按 token 动态量化为 INT8。GEMM 使用打包的 4-bit 权重和整数中点，通过分组补偿保留 checkpoint 的小数偏移。INT4 权重保留全局 attention 的 group32 INT4 KV 路径，滑窗 attention 使用 FP16 KV。符合条件的 prefill batch 会先将相关页面暂存为 FP16，再交给 FlashInfer。超过暂存预算的前缀会拆成有界分段并用 float32 base-2 LSE 在线 softmax 合并；decode 和不满足条件的批次继续使用 Triton 路径。

| Profile | 上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: |
| [dflash2-int4kv-1x900K-text-image.env](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.7-post3/profiles/2xT10/muse15-30b/int4/dflash2-int4kv-1x900K-text-image.env) | 1 × 900,000 | 965,414 | 1,349 / 158 | 1,267 / 98 |
| [dflash2-int4kv-2x360K-text-image.env](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.7-post3/profiles/2xT10/muse15-30b/int4/dflash2-int4kv-2x360K-text-image.env) | 2 × 360,000 | 769,909 | 1,163 / 267 | 1,101 / 148 |

v0.3.8 分段路径在 2×T10 TP2 的 1 × 1M INT4 profile（DFlash2/7、32 MiB 暂存、关闭前缀缓存、合成 ` 1 2 3 4` 续写）上测得 4K/128 prefill 2,358 → 2,398 tok/s（+1.7%，在轮次波动范围内）、32K/512 2,456 → 2,441 tok/s（-0.6%，在波动范围内）。128K/16 档从 175.3 tok/s（baseline 单次）提升到 1,712.1 tok/s（三次中位数，9.77×）；256K/16 档新路径测得 1,225.2 tok/s。baseline 在 128K 时仅 175.3 tok/s，原因是 64K 以上走二次方 Triton 回退，故未实测 256K baseline。

每档用同一对 T10 对照 W4A16 和 W4A8，使用同一套 `meta-models/Muse-Glimmer-1.5-30B-INT4` 权重与 `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` 草稿（DFlash2/7）、INT4/FP16 混合目标 KV、1,024-token 批预算、512-token 并发 prefill 上限和 1 步预填充间隔。两档分别使用同一 PCIe switch 下的 2 × T10 pair。两档均通过原先的图像检查，所有测速轮次均通过逐 token 续写校验。上下文上限依照启动并发准入和分配的 KV 池，吞吐按表中输入长度实测。

2 × 360K 复测在同一对卡上依次运行各镜像，每轮同时发出两条独立请求。表中双路两种输入长度都取预热后三轮的中位数。早期 32K/512 每个镜像只测了一轮，数据为 1,077.45 / 137.92 → 1,259.09 / 136.53 tok/s。1 × 900K 沿用原先的 4K/128 三轮中位数和 32K/512 单轮结果。

| Profile | 4K/128 W4A16 → W4A8 | 32K/512 W4A16 → W4A8 |
| --- | ---: | ---: |
| 1 × 900K | 1,156.87 / 146.98 → 1,342.50 / 141.79 | 1,096.49 / 94.25 → 1,274.84 / 91.56 |
| 2 × 360K | 989.69 / 241.87 → 1,166.51 / 237.53 | 947.94 / 138.23 → 1,103.17 / 137.87 |

<a id="dflash-prep-seq-lens"></a>

### DFlash 精确 seq_lens 预取（可选）

v0.3.8 镜像包含一个可选的 FlashInfer metadata 预取补丁，改编自 [lepoulet1/VLLM-SM75-lepoulet](https://github.com/lepoulet1/VLLM-SM75-lepoulet) 提交 `7851c990bcb4c087ba85b056b4084b5dc32e12e7`（`docker/sm75/lepoulet/02-preparation-avancee.patch`，Apache-2.0）。`VLLM_DFLASH_PREP_SEQ_LENS=0|1|2` 默认 `0`（关闭）。模式 `1` 复用上一步 decode 后在侧流中拷回主机的精确 `seq_lens`；模式 `2` 还会在每次复用时与原同步读取比对，不一致时抛错。新请求、结束或抢占的请求、prefill 批次、流水/数据并行、PCP 与自适应验证仍走原来的同步路径。通过 `--set VLLM_DFLASH_PREP_SEQ_LENS=1` 启用（验证用 `2`）；该变量已注册到 `vllm.envs`。

在同一 PCIe switch 的 2 × T10 pair、2 × 16G TP2 `dflash2-int4kv-1x1M-text-image.env` profile（`Muse-Glimmer-1.5-30B-INT4` 与 `-assistant`、DFlash2/7、FP16 草稿 KV、decode CUDA Graph、关闭前缀缓存）上做同条件 A/B。baseline 为 `339292ec1e` 的干净 v0.3.8 镜像，候选为同镜像加补丁。请求使用 `/v1/completions`、贪心解码、`ignore_eos`，prompt 为重复英文绕口令文本经 `/tokenize` 得到的固定 token，先跑一次 512-token 预热，4K/128 取三次、32K/512 取两次的中位数。由于 prompt 内容影响草稿接受率，这里的绝对 decode 低于上方 Profile 表；所有路径在同一轮、同一对 GPU 上测量。

| 路径 | 4K/128 prefill / decode tok/s | Decode | 32K/512 prefill / decode tok/s | Decode | Token 一致性 |
| --- | ---: | ---: | ---: | ---: | --- |
| Baseline（`VLLM_DFLASH_PREP_SEQ_LENS=0`） | 2,847.5 / 175.47 | — | 2,505.4 / 169.83 | — | 参考 |
| 精确预取（`=1`） | 2,861.1 / 211.45 | +20.5% | 2,524.7 / 212.43 | +25.1% | 12/12 一致 |
| 3D split-KV attention，32 段（已评估，未集成） | 2,836.5 / 183.85 | +4.8% | 2,503.2 / 181.53 | +6.9% | 2/12 不一致 |
| 精确预取（`=1`）+ 3D split-KV，32 段 | 2,833.1 / 211.58 | +20.6% | 2,501.1 / 212.05 | +24.9% | 2/12 不一致 |

Token 级一致性测试覆盖 12 个补全用例及 abort 处理：5,861-token 冷启动 prompt、三次缓存重复加一次 7,200-token 缓存 prompt、797-token 冷/缓存故事 prompt、5,467-token 两轮对话、短回复与流式回复、abort 后请求。模式 1 与模式 2 在 12 个用例里的 prompt 与 completion token ID 均与 baseline 完全一致；模式 2 日志出现 `DFlash exact seq_lens prefetch verified` 且输出不变。fork 的 `03-attn-dflash-segments.patch` 将非因果 Triton attention 换成 3D split-KV 内核，与 2D 内核的 FP16 最大差值为 4.88e-4，但会改变贪心输出：多轮对话第 1 轮在 token 36、第 2 轮在 token 28 首次分叉；16 段配置还会在 5,861-token 冷启动 prompt 的 token 129 分叉并导致 abort 处理失败。由于相对精确预取没有额外吞吐收益且未通过 token 一致性，该补丁未进入镜像。

模式 2 也在启用 activation steering（`vllm_xargs`）的请求和已验证的 2 × 650K profile 双路并发测试中完成校验；顺序、并发与并发后的响应均与干净 baseline 逐 token 一致，同一向量的重复 steering 请求在缓存状态下保持确定。辅助函数的 CPU 独立测试见 [`tests/standalone_tests/test_dflash_prep_seq_lens.py`](../tests/standalone_tests/test_dflash_prep_seq_lens.py)，覆盖模式 1 复用、模式 2 不一致报错、指针/形状回退与非法环境变量值。

开启前缀缓存后，干净 baseline 镜像自身对同一 prompt 在冷启动与缓存命中时就会给出不同的贪心续写（5,861-token prompt 在 token 33 首次不同，797-token 故事 prompt 在 token 4 首次不同；缓存重复之间是确定的）。补丁 02 在每个缓存状态下保持与 baseline 相同的结果，既不引入也不消除这一既有敏感性。开启前缀缓存后的缓存 prompt 中位数（各取两次缓存运行，分别复用 4,032/4,096 与 32,704/32,768 tokens）如下：

| 路径 | 4K/128 缓存 TTFT / decode tok/s | 32K/512 缓存 TTFT / decode tok/s |
| --- | ---: | ---: |
| Baseline（`=0`） | 0.157 s / 181.93 | 0.464 s / 181.09 |
| 精确预取（`=1`） | 0.156 s / 213.66 | 0.457 s / 212.18 |
| 3D split-KV，32 段 | 0.154 s / 190.64 | 0.461 s / 190.30 |
| 精确预取（`=1`）+ 3D split-KV，32 段 | 0.148 s / 216.18 | 0.450 s / 215.62 |

被拒绝的 3D attention 补丁仅作为外部证据产物保留，不进入代码树。

## 4xT10 · NVFP4

TP4 两档均支持图文输入、NVFP4 KV、DFlash2/7、FP16 草稿 KV 和解码 CUDA Graph。

| Profile | 上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-2x1048K-text-image.env](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.7-post3/profiles/4xT10/muse15-30b/nvfp4/tp4/dflash2-nvfp4kv-2x1048K-text-image.env) | 2 × 1,048,576 | 2,327,459 | 1,394 / 349 | 1,313 / 338 |
| [dflash2-nvfp4kv-4x500K-text-image.env](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.7-post3/profiles/4xT10/muse15-30b/nvfp4/tp4/dflash2-nvfp4kv-4x500K-text-image.env) | 4 × 500,000 | 2,217,312 | 1,465 / 570 | 1,388 / 550 |

### TP2 × PP2

使用 Meta 官方 NVFP4 主模型和 NVFP4 DFlash2/7 草稿。线性层使用 Humming，主模型 NVFP4 KV 使用 FlashInfer FA2。视觉编码器在第一段运行，草稿在最后一段运行。26/26 分层使用同一 PCIe switch 的 4 张 T10，两段加载显存分别为每卡 7.26 GiB 和 5.43 GiB。30/22 分层使用另一组同一 PCIe switch 的 4 张 T10，两段加载占用分别为每卡 7.78 GiB 和 4.92 GiB。每路配置均在权重原生的 1,048,576 token 上限内。

| 上下文配置 | 实测并发 | 层数分配 | 每卡 KV MiB | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 × 1,048,576 | 1 | 26/26 | 5,120 | 2,466,104 | 1,552.18 / 161.51 | 1,995.81 / 165.18 |
| 2 × 1,048,576 | 2 | 26/26 | 5,120 | 2,466,104 | 1,607.90 / 247.79 | 1,943.97 / 298.18 |
| 4 × 800,000 | 4 | 26/26 | 7,168 | 3,390,127 | 1,761.84 / 441.89 | 2,031.40 / 480.39 |
| 4 × 900,000 | 4 | 30/22 | 7,936 | 3,785,306 | 1,636.10 / 463.74 | 1,859.51 / 476.58 |

镜像基于 post2 的 vLLM 0.34.0 和 CUDA 13.0，使用 fast 模式、`FULL_DECODE_ONLY` CUDA Graph 和 FP16 草稿 KV，关闭前缀缓存。批预算为 2,048 token，每个调度步最多安排 512 个并发预填充 token。测速使用合成续写，单位为 tok/s，每种长度取预热后三轮的中位数。并发数据为合计吞吐，解码只统计各路共同解码的窗口。

正式的 [4 × 1,048,576](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.7-post3/profiles/4xT10/muse15-30b/nvfp4/tp2pp2/dflash2-nvfp4kv-4x1048K-text-image.env) 和 [8 × 500,000](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.7-post3/profiles/4xT10/muse15-30b/nvfp4/tp2pp2/dflash2-nvfp4kv-8x500K-text-image.env) 均使用同一 PCIe switch 的 4 张 T10、1,024-token 批预算和相同的 post2 构建镜像。四路档每步调度，预填充上限为 256 token，三轮测试均形成四路共同解码窗口且续写 token 全部匹配。八路档使用 Launcher 默认的 128-token 上限和 4 步间隔，单次并发测试的共同解码持续 90.859 秒，端到端合计输出吞吐 697.42 tok/s。该档预填充吞吐按 8 × 128 输入 token 除以最后一路首 token 的到达时间估算。两档均通过各自并发数的图像检查，无 KV 抢占。上下文容量来自 KV 池及启动准入检查。

| 层数 | KV MiB/GPU | 调度（token / 步） | KV tokens | Input / output | Prefill / shared decode (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32/20 | 8,960 | 256 / 1 | 4,412,983 | 4K/128 | 1,703.57 / 473.59 |
| 32/20 | 8,960 | 256 / 1 | 4,412,983 | 32K/512 | 1,710.20 / 480.44 |
| 31/21 | 8,544 | 128 / 4 | 4,039,238 | 128/8,096 | ≈610 / 710.11 |

## 4xT10 · FP8

复测使用同一 PCIe switch 的 4 × T10（TP4 × PP1）、fast 模式、同一套 post2 验证镜像、DFlash2/7、FP16 草稿 KV 和 FULL decode CUDA Graph。关闭前缀缓存，批预算 1,024 token，测速统一使用 `--long-prefill-token-threshold 512 --prefill-schedule-interval 1`。FP8 使用 Firworks、Marlin W8A16、FP8 KV 和 Meta BF16 草稿，主模型与草稿加载占用 12.68 GiB/卡。对照使用官方 NVFP4 checkpoint、KV 和配套草稿，占用 7.94 GiB/卡。 [FP8 权重](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8) · [BF16 草稿](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)

| 路线 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: |
| FP8 1 × 180K | 1,321.38 / 152.25 | 1,266.10 / 154.33 |
| FP8 2 × 90K | 1,287.11 / 257.44 | 1,265.47 / 271.02 |
| NVFP4 2 × 90K | 1,360.85 / 326.91 | 1,304.05 / 339.12 |

合成续写预热后每种长度测三轮，并校验输出 token。双路报告合计 tok/s，decode 只统计两路共同解码区间。两个 FP8 测试配置均通过图像颜色检查。TP4 的 2 × 90K 行保留历史实测数据。

真实任务按单路测 Python LRU 缓存和中文秋日散文，使用 low reasoning、贪心采样和 1,024 token 上限。吞吐为预热后三轮中位数，decode 含思考 token。草稿接受率为三轮计数之比。NVFP4 的一次散文请求正常结束，其余样本均达到输出上限。

| 路线 | Python prefill / decode | Python 接受率 | 散文 prefill / decode | 散文接受率 |
| --- | ---: | ---: | ---: | ---: |
| FP8 | 975.68 / 95.29 | 53.6% | 957.86 / 28.05 | 5.7% |
| NVFP4 | 1,082.19 / 133.62 | 56.5% | 1,007.96 / 37.54 | 5.6% |

### TP2 × PP2

使用相同的 Firworks FP8 权重和 Meta BF16 DFlash2/7 草稿。视觉编码器在第一段运行，草稿在最后一段运行。29/23 分层下，单路每卡 FP8 KV 预算为 2,400 MiB，双路为 2,272 MiB。2 × 450K 在 2 × T10 TP2 实测，表中其余数据来自同一 PCIe switch 的 4 × T10 TP4。

| 上下文配置 | 层数分配 | 每卡 KV MiB | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 720K | 26/26 | 1,536 | 743,600 | 1,589.38 / 111.29 | 1,819.12 / 111.27 |
| 2 × 350K | 26/26 | 1,536 | 703,089 | 1,743.42 / 205.88 | 1,805.14 / 197.92 |
| 1 × 900K | 28/24 | 2,048 | 1,002,351 | 1,551.43 / 110.48 | 1,764.41 / 110.64 |
| 2 × 450K | 28/24 | 2,048 | 960,000 | 1,693.49 / 205.01 | 1,753.60 / 197.18 |
| 1 × 1,048,576 | 29/23 | 2,400 | 1,182,049 | 1,514.40 / 109.63 | 1,703.42 / 110.77 |
| 2 × 525K | 29/23 | 2,272 | 1,077,993 | 1,654.80 / 204.71 | 1,708.87 / 194.79 |

各档批预算为 1,024 token，每个调度步最多安排 512 个并发预填充 token，启用 `FULL_DECODE_ONLY` CUDA Graph 和 FP16 草稿 KV，关闭前缀缓存。吞吐单位为 tok/s，每种长度取预热后三轮的中位数。双路预填充为合计吞吐，双路解码只统计两路同时解码的窗口。

各档配置的上下文均通过启动 KV 准入，按配置的并发数通过图像颜色检查。所有测速续写均通过逐 token 校验，KV 抢占为零。
