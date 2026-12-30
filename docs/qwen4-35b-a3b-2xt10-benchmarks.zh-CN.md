# Qwen4 35B-A3B 测速参考 · 2 × T10

[English](qwen4-35b-a3b-2xt10-benchmarks.md) · [Profile](../profiles/qwen4-35b-a3b/README.zh-CN.md)

### GDN 预填充的 warp 数

在 fast 模式启动 AutoRound INT4 路线前，可导出 `VLLM_QWEN4_SM75_GDN_WARPS=8`，让 GDN 预填充使用更大的线程块。SM75 调优默认使用 2 个 warp。该设置控制现有 FP32 递推的线程块形状。

post6 实测采用 FP8 目标 KV、FP16 草稿 KV、DFlash2 n=7、单并发并关闭前缀缓存。4K/128 的代码输入预填充从 4,925 升至 5,212 tok/s，中文说明文从 4,905 升至 5,185 tok/s。每种设置交替运行三次并取中位数。post7 扩展中，2、4、8 个 warp 在所测 SM75 预填充形状下的输出、最终状态和检查点逐位一致。

## AutoRound INT4 的实验性 Humming 路线

随仓库发布的 AutoRound 档使用 `QUANTIZATION=compressed-tensors`（W4A16）。作为 opt-in 实验，`--set QUANTIZATION=humming` 可为同一 checkpoint 选择 vLLM 的 Humming 引擎。仅选择 Humming 并不会自动成为 W4A8：未覆盖输入量化配置时，checkpoint 按自身 input schema 运行 Humming W4A16。

| `QUANTIZATION` | `VLLM_HUMMING_INPUT_QUANT_CONFIG` | 实际路线 |
| --- | --- | --- |
| `compressed-tensors`（默认档） | 未设置 | compressed-tensors W4A16 |
| `humming` | 未设置 | Humming W4A16（checkpoint input schema；opt-in，非实测 W4A8 路线） |
| `humming` | `{"dtype":"int8"}` | Humming W4A8（实测 opt-in 路线） |

`VLLM_HUMMING_INPUT_QUANT_CONFIG` 接受 JSON 对象或 JSON 文件路径；`dtype` 是 `a_dtype` 的别名。使用文件路径时，文件必须位于启动器会挂载进容器的路径下（例如 `$HF_HOME` 或只读模型/草稿目录）；`tools/docker_runtime.sh` 不会挂载任意的宿主机路径，包括仓库根目录。只有 `{"dtype":"int8"}` 经过实测；其他 input schema 未验证，必须通过 Humming 兼容性检查。该 opt-in DFlash2 路径要求 SM75（compute capability 7.5）、TP2/PP1、fast 模式、FP8 或 NVFP4 目标 KV、DFlash2 且 `SPECULATIVE_TOKENS <= 7`、启用 P2P/custom all-reduce、使用 `qwen4-35b-a3b/int4_w4a16/2x16G/tp2` 档（或等价覆盖参数），并依赖 #350 的未量化回退初始化修复。不改变任何随仓库发布的档或默认值。

```bash
export VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"int8"}'
./launcher.sh --model-dir /path/to/Qwen4-35B-A3B-W4A16-AutoRound \
  --profile qwen4-35b-a3b/int4_w4a16/2x16G/tp2/dflash2-fp8kv-1x420K-text-image.env \
  --speculative-model /path/to/Qwen4-35B-A3B-DFlash2 \
  --gpu-devices 6,7 --tp-size 2 --pp-size 1 --mode fast --port 18802 \
  --set DISABLE_PREFIX_CACHING=1 --set QUANTIZATION=humming
```

在同一 PCIe switch 的 2 × T10 上，带补丁运行时对默认 compressed-tensors W4A16 路线的配对持久中位数为：

| 场景 | W4A16 基线 | Humming + int8 输入 | 变化 |
| --- | ---: | ---: | ---: |
| 4K/128 prefill（6 次） | 4,921.4 tok/s | 5,505.6 tok/s | +11.9% |
| 4K/128 decode（6 次） | 361.9 tok/s | 355.7 tok/s | -1.7% |
| 32K/512 prefill（3 次） | 4,412.7 tok/s | 4,509.8 tok/s | +2.2% |
| 32K/512 decode（3 次） | 360.8 tok/s | 353.9 tok/s | -1.9% |

两条路线均达到 READY，生成连贯的贪心补全且重复文本一致，每 rank 模型加载约 11.24 GiB。收益有限（4K/128 prefill +12%，32K/512 +2%，decode 约低 2%），开放问题的输出也可能与 W4A16 不同，因此该路线保持严格 opt-in。

## NVFP4 KV 容量与吞吐

以下 FP8 KV 对照和近满窗图文验证来自 v0.3.5-post3 的 Marlin 运行时。

该档使用 TP2、DCP1、FP16 计算、DFlash2 n=7 和 FULL Decode CUDA Graph。主模型长程 QSA 的 K/V 使用 E2M1 数据，每 16 个元素共用一个 E4M3 scale。每个 256 维向量占 144 字节，数据体积比 FP8 小 43.75%。草稿模型的 KV 使用 FP16。

KV 常驻显存，长程 QSA 历史与有界模型状态分别使用独立的池。实测时 Engram 放在主存。208,896 token 窗口包含输入和生成。Launcher 默认每条请求最多 4 张图片，每张图的处理上限为 50,176 像素。可在 **Profile manager → Edit current runtime parameters → Message type** 中修改张数，或使用 `--set MM_IMAGE_LIMIT=N`。

这一 NVFP4 KV 档沿用 Launcher 的全局 **Prefix cache** 设置，默认开启。两种前缀缓存设置下均无法使用磁盘 KV。在双 T10 上，一条 33,000 token 的纯文本请求重复提交时复用了 32,256 token，greedy 输出一致。一条开头包含四张图片的 204,250 token 请求重复提交时复用了 202,752 token，答案一致。另有一条 205,000 token 的纯文本请求重复提交时命中为零，greedy 输出一致，未命中原因尚未确认。两种缓存设置的窗口均为 208,896 token。

同一窗口下，完整 KV 池每卡占 1.03 GiB。使用同样的独立 KV 池和设置，FP8 KV 对照组启动时每卡分配 1.47 GiB。NVFP4 每卡节省 453 MiB（整个 KV 池的 30.1%）。

| 测试 | FP8 KV | NVFP4 KV |
| --- | ---: | ---: |
| 4K/128 | 5,008 / 323 | 5,018 / 309 |
| 32K/512 | 4,215 / 319 | 4,448 / 304 |

吞吐按 prefill / decode 显示，单位为 tok/s。各组使用同一对 PCIe 交换芯片下的 T10、NVFP4 权重、208,896 token 窗口、DFlash2 n=7 和 2,048 token 分块，运行时基于 vLLM v0.34.0。服务开启图文，吞吐测试使用高接受率的单路合成文本续写。4K/128 取三次实测的中位数，32K/512 实测一次。优化后复用了短上下文 QSA 预填充，并减少了分页预填充和解码中的解包指令。

另用一条含 204,004 个输入 token 的图文请求验证长上下文，其中图像占 49 token。两种 KV 精度都正确辨认了图片里的形状颜色，并找到了正文中段的检索码。

```bash
./build.sh
./launcher.sh --profile qwen4-35b-a3b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-text-image.env \
  --gpu-devices 0,1 --tp-size 2 --ple-placement ram \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --speculative-model /path/to/Qwen4-35B-A3B-Dflash2
```

### 实验性路由专家数量

这两个实验 profile 均使用 RadixArk NVFP4 权重、主模型 NVFP4 KV、DFlash2 n=7、draft FP16 KV 和 Token Alpha 校准。在 **Profile manager → Apply profile preset → Experimental profiles** 中选择。

| Profile | 启动 GPU KV tokens | 4K/128 吞吐 | 32K/512 吞吐 | 100K/512 吞吐 |
| --- | ---: | ---: | ---: | ---: |
| 默认 Top-8 | 208,896 | 5,355 / 314 | 4,695 / 307 | 4,389 / 292 |
| [dflash2-nvfp4kv-1x208K-top4-text-image.env](../profiles/qwen4-35b-a3b/experimental/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-top4-text-image.env) | 208,896 | 5,882 / 312 | 5,096 / 308 | 4,749 / 292 |
| [dflash2-nvfp4kv-1x208K-top16-text-image.env](../profiles/qwen4-35b-a3b/experimental/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-top16-text-image.env) | 208,896 | 4,681 / 284 | 4,146 / 274 | 3,893 / 261 |

吞吐为 prefill / decode，单位 tok/s。实测使用 post5、同一组两张 T10 上的 TP2、Humming MoE 和单流合成续写。两组校准测试使用 Top-K 补丁。4K 取三次实测中位数，32K 和 100K 各测一次预热后的请求。[测试详情](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/304)

#### 推理质量测试

五种路由配置在同一组 250 道题上进行了对比，题目包含 AIME25、GSM8K、CRUXEval-O、BIG-Bench Hard 逻辑题、BFCL v4 simple Python 工具调用 JSON和 MMMLU PT-BR。每条请求使用 high reasoning effort、temperature 0.6、top-p 0.95、sampling top-k 20、逐题固定 seed，以及 8,192 token 的生成上限。每种配置对每题采样一次。测试使用与这些 profile 相同的 RadixArk NVFP4 权重、NVFP4 主 KV、TP2、Humming MoE、DFlash2 n=7 和 FP16 draft KV。评分分别采用精确数值答案、Python 字面量、选项或 JSON 函数调用。

| 路由配置 | 正确 | 平均生成 token |
| --- | ---: | ---: |
| Checkpoint Top-8 | 227/250（90.8%） | 866 |
| Top-4 | 204/250（81.6%） | 1,441 |
| Top-4 + Token Alpha | 207/250（82.8%） | 1,112 |
| Top-16 | 229/250（91.6%） | 845 |
| Top-16 + Token Alpha | 228/250（91.2%） | 751 |

相对 checkpoint Top-8，校准 Top-4 的正确率低 8.0 个百分点（配对 95% 置信区间为 −12.4 至 −3.6），校准 Top-16 高 0.4 个百分点（−2.4 至 +3.2）。固定专家数后，校准使 Top-4 正确率变化 +1.2 个百分点（−3.2 至 +5.6），使 Top-16 变化 −0.4 个百分点（−3.6 至 +2.4）。原始实验在 RTX PRO 6000 上使用 SGLang 和 FP8 KV，报告了不同的 210 道题上的更大增益。[测试方法与逐题配对结果](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/304#2t10-reasoning-quality) · [SGLang 原始报告](https://github.com/sgl-project/sglang/issues/57122)

在交互式 launcher 中进入 **Profile manager → Edit current runtime parameters → Qwen4 routed experts**。选好专家数后，可选择 `none` 或 `token_alpha`。选择 **Checkpoint default** 可恢复该 checkpoint 的默认 Top-8，启动前的配置摘要会显示当前选择。

脚本启动时，可使用下面的完整 JSON 配置体验 Top-4 和 Token Alpha 校准。`--set` 会替换整个 `ADDITIONAL_CONFIG_JSON`，因此应把启动时需要的其他选项也放在这个对象中。交互菜单会把 Qwen4 设置合并进已有对象。 [论文](https://arxiv.org/abs/2612.13386)

```bash
--set 'ADDITIONAL_CONFIG_JSON={"qwen4_moe":{"top_k":4,"norm_calibration":"token_alpha"},"gdn_prefill_backend":"flashqla_legacy"}'
```

默认 Top-8 和校准的参考专家数均来自 checkpoint。可设置 `"norm_calibration":"none"`，在相同专家数下对照标准归一化的表现。该选项作用于 SM75 上的 Qwen4 主模型，要求关闭 EPLB 和路由专家 ID 返回。
