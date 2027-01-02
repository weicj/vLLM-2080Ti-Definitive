# SM75 Docker 构建输入

[English](README.md)

本目录保存 SM75 运行时镜像的构建输入。`Dockerfile` 是默认镜像，
`Dockerfile.nemo` 是可选的 NemoChonk 镜像。两者是补丁应用目标、内容和顺序的
唯一权威清单。

## 目录职责

| 路径 | 内容 |
| --- | --- |
| `Dockerfile`、`Dockerfile.nemo` | 镜像阶段和显式补丁顺序。 |
| `patches/chat/` | 思考历史渲染器补丁，在共享补丁之后、运行时模块之前应用。 |
| `patches/shared/` | 按顺序应用到 site-packages 的共享 vLLM 补丁，文件名保留 `0001`–`0019` 顺序。 |
| `patches/humming/` | Humming 内核补丁、默认镜像最后的 SM75 INT8 epilogue 修复，以及 `sm75-wint8.patch`（通用 SM75 W4/W8 INT8 线性层注册与分发）。 |
| `patches/kv_cache/` | Prefix Cache 补丁；`swa-next-turn-retention.patch` 增加可选 SWA 下一轮 KV 保留（`VLLM_SWA_NEXT_TURN_RETENTION`，默认关闭）。 |
| `patches/sampling/` | `sampler-list-limits.patch`：当请求中的 token id 数量超出 worker 采样器的容量时拒绝该请求，而不是让引擎退出；`sampler-list-limits-nemo.patch` 拒绝超过 vLLM 0.36 Nemo worker 固定采样缓冲区长度的 token 列表；`trace-replay-max-len.patch` 拒绝长度超过模型最大上下文长度的 trace replay token 列表。 |
| `patches/<model>/` | 各模型补丁：`muse`、`qwen4`、`qwen-flash`、`nemo`、`deepseek-v41`、`inkling`、`marlin` 和 `steering`。`qwen4/dspine2`、`qwen-flash/gguf`、`nemo/overrides` 保留各自子目录分组。 |
| `runtime/<model>/` | 构建时拷入镜像的源码、CUDA 文件、Python 模块和构建脚本。`runtime/w_int8/` 是与模型无关的 SM75 W4/W8 × INT8 线性算子（`vllm_sm75_wint8` 包和 `sm75_wint8.py` vLLM 适配层）。 |
| `flashqla-LICENSE` | FlashQLA 源码的上游许可证。 |

补丁与运行时代码严格分开：`patches/` 下只放 `.patch`，`runtime/` 下只放源码
和构建辅助脚本。

## 默认镜像补丁顺序

1. 构建并安装共享 FlashQLA prefill 扩展。
2. 按文件名顺序应用 `patches/shared/*.patch`。
3. 安装 Inkling 源码，应用 `patches/inkling/*`，再应用
   `patches/humming/humming-nvfp4-gemm2.patch`。Inkling attention 补丁读取
   `VLLM_INKLING_PREFIX_TILE`（正整数，默认 `16384`）以限制全注意力前缀
   prefill 的分块大小。
4. 使用 `patches/qwen-flash/gguf/` 中的补丁构建 GGUF 插件。
5. 安装 Qwen-Flash 运行时并应用 `patches/qwen-flash/runtime.patch`；
   `install-gguf.sh` 从 `patches/qwen-flash/gguf/` 应用其余 GGUF 补丁。
6. 按 `Dockerfile` 顺序应用 `patches/deepseek-v41/` 的 runtime、performance、
   prefix-cache 和 dspark 补丁，并安装 `runtime/deepseek-v41/` 模块。
7. 按 `Dockerfile` 顺序应用 Qwen4 补丁，安装 `runtime/qwen4/` 源码并运行
   `build-sm75.py`；随后应用 DSpine2 补丁并安装 `runtime/qwen4/dspine2/`。
8. 使用 `patches/marlin/epilogue.patch` 构建 Marlin，并应用
   `patches/marlin/runtime.patch`。
9. 从 `runtime/muse/` 安装 Muse 运行时模块，按 `Dockerfile` 顺序应用
   `patches/muse/` 中的 Muse vLLM 补丁；同目录下的 FlashInfer tile-Q 补丁在
   第 14 步单独应用。
10. 应用 Muse 运行时补丁（`fast-runtime`、`dflash-pipeline`、
    `int4-g32-gqa-mma`、`w4a8-runtime`）并运行 `runtime/muse/build.sh`。
11. 应用 `patches/steering/activation-steering.patch` 和
    `patches/sampling/trace-replay-max-len.patch`。
12. 应用 `patches/humming/humming-int8-epilogue-scale.patch`。
13. 应用 `patches/humming/sm75-wint8.patch` 并运行 `runtime/w_int8/build.sh`，
    向默认镜像安装 `vllm_sm75_wint8`（含 `libsm75_wint8.so`）和
    `sm75_wint8.py`。
14. 将 `patches/muse/flashinfer-fp8-verify-tile-q.patch` 应用到 FlashInfer 的
    `scheduler.cuh`，并把 FA2 `batch_prefill.cu` 和 `batch_prefill_paged.cu`
    的 include 指向打过补丁头文件的版本化副本
    （`scheduler_muse_tileq_v1.cuh`）。在 SM75 上，该补丁对打包 query 长度
    65–128、128 维 head 和 1 字节（FP8/FP4）KV 选择 `cta_tile_q=64`；版本化
    include 会使受影响模块的已有主机 JIT 对象失效并重编译。补丁改编自
    `lepoulet1/VLLM-SM75-lepoulet` 提交
    `7851c990bcb4c087ba85b056b4084b5dc32e12e7`（`07-attn-glimmer.patch`，
    Apache-2.0）。`Dockerfile.nemo` 不包含这个默认镜像的 FlashInfer 层。
15. 将 `patches/kv_cache/swa-next-turn-retention.patch` 应用到已安装的
    vLLM 源码。
16. 同一 DFlash 补丁阶段在 `0001`/`0002` 之后应用
    `patches/dflash/0003-plan-ahead.patch`；通过
    `VLLM_DFLASH_PREP_SEQ_LENS=1|2` 显式开启（默认 `0`）。详见
    `docs/non-interactive-launch.md`。
17. 同一 DFlash 补丁阶段还会应用
    `patches/dflash/0004-triton-split-k-non-causal.patch`，允许 Triton 统一
    attention 的 3D split-K 路径处理统一非因果的多 token 查询（例如 DFlash
    验证），但需通过 `VLLM_TRITON_NONCAUSAL_SPLITK=1` 显式开启（默认 `0`）。
    默认情况下其他非因果 Triton 调用方不受影响；split-K 合并可能改变与非
    split 路径的低位 FP16 舍入结果。
18. 默认镜像还会应用 `patches/muse/w4a8-merge-output-gate.patch`。合并逻辑
    需通过 `VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE=1` 显式开启（默认 `0`）：首次
    forward 的 `torch.cat` 在其他权重仍占用旧分配器段时会留下碎片，并减少
    16 GiB T10 档位的 KV cache 预算。在改为加载期直接打包权重布局之前保持
    关闭。
19. 最后将 `patches/sampling/sampler-list-limits.patch` 应用到已安装的 vLLM
    源码。`Dockerfile.nemo` 不包含该补丁。

## SM75 通用 W4/W8 INT8 后端

`runtime/w_int8/` 提供与模型无关的 SM75 算子，支持仿射 W4（nibble 打包）
和有符号 W8 权重及动态逐 token INT8 激活，并附带轻量 vLLM 适配层。默认
SM75 镜像中的 `sm75-wint8.patch` 让符合条件的 FP16 Humming 线性层在
SM75 compressed-tensors 检查点加载时、Phase 1 权重转换之后且 Humming 不透明
布局转换之前，分发到该算子。本集成阶段支持对称 W8（`int-quantized`）和
对称 offset-binary W4（`pack-quantized`），支持逐通道、逐组或逐张量 scale
以及动态逐 token INT8 激活；不支持的 schema 保持上游 Humming 回退行为。

`VLLM_SM75_WINT8_LINEAR=auto`（默认）仅将符合条件的 W4（`pack-quantized`）
层升级到通用算子，避免回退现有 W8A8 Humming 路线；W8（`int-quantized`）层
默认继续走 Humming，只有设置 `VLLM_SM75_WINT8_LINEAR=force` 或显式使用
`--quantization sm75_wint8` 时才启用通用路径。`VLLM_SM75_WINT8_LINEAR=off`
会让 Humming 配置强制走上游 Humming 路径；显式 `--quantization sm75_wint8`
对符合条件的层强制启用通用路径。通用激活量化内核使用逐通道快路径、分块
预取和直接写码。Muse fractional-Q4 检查点保留原有
`libw4a8.so` 融合 W4A8 快速路径；通用算子也通过 Python API 暴露 W4A8。
`Dockerfile.nemo` 不包含默认镜像的 Muse/通用运行时阶段，也不包含第 14 步的
FlashInfer tile-Q 层。

`Dockerfile.nemo` 使用自己的基础镜像复用共享和模型补丁：如果
`patches/nemo/overrides/` 中存在同名共享补丁，则覆盖 `patches/shared/` 中的
版本；同时 `patches/nemo/overrides/` 提供 Nemo/Inkling 覆盖补丁。移动或
重命名补丁时，必须同时更新 `Dockerfile` 和 `Dockerfile.nemo`。Nemo 覆盖副本
`inkling-runtime.patch` 与 Inkling 补丁保持相同的
`VLLM_INKLING_PREFIX_TILE` 行为。

新增补丁时，请原样保留 unified diff 内容（包括上下文空白），放入对应的
`patches/` 分组，并在相应 `RUN` 块中显式挂载；需要访问运行时代码目录之外
补丁的构建脚本应显式接收补丁路径（例如 `MARLIN_EPILOGUE_PATCH` 和
`install-gguf.sh` 的第三个参数）。

## NemoChonk SM75 prefill 运行时

`runtime/nemo/sm75_prefill.py` 实现 Turing 上的 FlashInfer FA2 稀疏 MQA
prefill 路径。`VLLM_NEMO_FLASHINFER_STAGING_MIB`（FP8/FP16 KV 默认 32 MiB，
NVFP4 KV 默认 64 MiB）是单段 FP16 K/V 暂存预算（每个上下文 token 1 KiB）。
上下文未超出预算时整段暂存一次；更长的上下文对 FP8 和 NVFP4 都会拆成有界
分段。每段收集分页 KV 行、运行 FlashInfer 稀疏 MQA 并返回自然对数 LSE，
运行时在 FP32 中按 LSE 合并各段输出。同一 prefill 批次内的多个请求复用
一个暂存缓冲区；某段没有选中页的查询会被跳过。`prefill` 与 `nvfp4` Nemo
补丁将元数据/数据类型/行的判断接入该分段路径，并为不支持的形状保留
Triton 或选中页回退路径。

`runtime/nemo/sm75_indexer.py` 将 `VLLM_NEMO_INDEXER_PREFILL_MAX_TOKENS`
（默认 32,768）作为单 tile 分组 prefill 的上下文阈值。更长上下文会在
131,072-token 分数 tile 上流式计算精确 top-k，使用有界的 4 MiB 分数工作区
和分组查询批次，不再使用单行批次。独立测试
`tests/standalone_tests/nemo_segmented_prefill.py` 覆盖 LSE 合并辅助函数以及
FP16、FP8 和 NVFP4 KV 的分段 prefill 一致性。

## 采样校验

`patches/sampling/trace-replay-max-len.patch` 拒绝长度超过模型最大上下文长度的
trace replay token 列表。默认镜像在 steering 阶段（第 11 步）应用该补丁；
`Dockerfile.nemo` 也在最终阶段应用同一补丁，使 NemoChonk 采样同样具备该保护。
