# SM75 Docker 构建输入

[English](README.md)

本目录保存 SM75 运行时镜像的构建输入。`Dockerfile` 是默认镜像，
`Dockerfile.nemo` 是可选的 NemoChonk 镜像。两者是补丁应用目标、内容和顺序的
唯一权威清单。

## 目录职责

| 路径 | 内容 |
| --- | --- |
| `Dockerfile`、`Dockerfile.nemo` | 镜像阶段和显式补丁顺序。 |
| `patches/shared/` | 按顺序应用到 site-packages 的共享 vLLM 补丁，文件名保留 `0001`–`0019` 顺序。 |
| `patches/humming/` | Humming 内核补丁，包括默认镜像最后的 SM75 INT8 epilogue 修复。 |
| `patches/<model>/` | 各模型补丁：`muse`、`qwen4`、`qwen-flash`、`nemo`、`deepseek-v41`、`inkling`、`marlin` 和 `steering`。`qwen4/dspine2`、`qwen-flash/gguf`、`nemo/overrides` 保留各自子目录分组。 |
| `runtime/<model>/` | 构建时拷入镜像的源码、CUDA 文件、Python 模块和构建脚本。 |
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
   `patches/muse/*.patch`。
10. 应用 Muse 运行时补丁（`fast-runtime`、`dflash-pipeline`、
    `int4-g32-gqa-mma`、`w4a8-runtime`）并运行 `runtime/muse/build.sh`。
11. 应用 `patches/steering/activation-steering.patch`。
12. 最后应用 `patches/humming/humming-int8-epilogue-scale.patch` 作为默认镜像
    的最后一层。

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
