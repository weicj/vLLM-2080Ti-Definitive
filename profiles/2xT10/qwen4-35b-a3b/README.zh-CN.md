# Qwen4 35B-A3B · 2xT10

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../README.zh-CN.md)

权重 [AutoRound INT4 W4A16](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound) · [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [草稿隐藏状态参考](https://github.com/incoai/splash/pull/951)

| Profile | 上下文 | 输入 | 启动 KV 容量 (token) | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | ---: | --- | ---: | ---: | ---: |
| [AutoRound INT4](int4/dflash2-fp8kv-1x420K-text-image.env) | 1 × 420,000 | 图文 | 440,086 | 5396.99 / 363.72 | 4237.53 / 356.92 |
| [NVFP4 权重与 NVFP4 KV](nvfp4/dflash2-nvfp4kv-1x208K-text-image.env) | 1 × 208,896 | 图文 | 208,896 | 5334.73 / 312.50 | 4683.23 / 308.00 |

两档均使用 v0.3.5-post4，在同一 PCIe 交换芯片下的 2 × T10 16 GiB 上实测。实测开启 P2P、DFlash2 n=7、FP16 草稿 KV、内存 Engram 和 FULL decode CUDA Graph。AutoRound INT4 使用 FP8 主 KV 和 4,096 token 分块，NVFP4 KV 档使用 2,048 token 分块。

两档均通过图像问答。吞吐采用高接受率的合成文本续写，4K/128 为三次中位数，32K/512 为预热后一次。容量来自启动日志。

此前 v0.3.5 的双路 200K 测试在 0.97 显存利用率下获得 398,437 个启动 KV tokens，低于双路需要的 400,000。

## AutoRound INT4 分片校验与恢复

双 T10 上曾因本地 AutoRound checkpoint 损坏而输出乱码。本地第 2 个权重分片的第 22 层 expert 149 含有非有限 FP16 scale。发布方原版分片的对应 scale 均为有限值。

在仓库根目录指定本地 checkpoint 路径运行校验。

```bash
python3 tools/check_qwen4_autoround.py /path/to/Qwen4-35B-A3B-W4A16-AutoRound
```

工具根据发布方的 SHA-256 校验 4 个主权重分片和 11 个 FP8 Engram 分片。如果校验失败，停止使用该目录的服务，再加上 `--repair` 运行。恢复需要 `curl` 和能暂存校验失败分片的磁盘空间。所有下载的文件通过校验后，工具才会替换 checkpoint 目录中的对应文件。需要使用镜像时可设置 `HF_ENDPOINT`。

```bash
python3 tools/check_qwen4_autoround.py /path/to/Qwen4-35B-A3B-W4A16-AutoRound --repair
```

恢复支持 `996e6ed` 和 `4ffea36` 两个发布版本的索引。两版主权重和 Engram 分片的校验值相同。独立的 MTP 分片与 tokenizer 需另行校验。[AutoRound 发布版本](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound/tree/4ffea364993cef666baef2e9255edf9dbc5bb695)

## NVFP4 KV 容量与吞吐

以下 FP8 KV 对照和近满窗图文验证来自 v0.3.5-post3 的 Marlin 运行时。

该档使用 TP2、DCP1、FP16 计算、DFlash2 n=7 和 FULL Decode CUDA Graph。主模型长程 QSA 的 K/V 使用 E2M1 数据，每 16 个元素共用一个 E4M3 scale。每个 256 维向量占 144 字节，数据体积比 FP8 小 43.75%。草稿模型的 KV 使用 FP16。

KV 常驻显存，长程 QSA 历史与有界模型状态分别使用独立的池。实测时 Engram 放在主存。208,896 token 窗口包含输入和生成。Launcher 默认每条请求最多 4 张图片，每张图的处理上限为 50,176 像素。可在 **Profile manager → Edit current runtime parameters → Message type** 中修改张数，或使用 `--set MM_IMAGE_LIMIT=N`。

可在同一菜单的 **Prefix cache** 中开启 GPU 前缀缓存，也可传入 `--enable-prefix-caching`。这一档默认关闭前缀缓存，因为缓存未命中时 prefill 吞吐会下降。两种前缀缓存设置下均无法使用磁盘 KV。在双 T10 上，一条 33,000 token 的纯文本请求重复提交时复用了 32,256 token，greedy 输出一致。一条开头包含四张图片的 204,250 token 请求重复提交时复用了 202,752 token，答案一致。另有一条 205,000 token 的纯文本请求重复提交时命中为零，greedy 输出一致，未命中原因尚未确认。两种缓存设置的窗口均为 208,896 token。

同一窗口下，完整 KV 池每卡占 1.03 GiB。使用同样的独立 KV 池和设置，FP8 KV 对照组启动时每卡分配 1.47 GiB。NVFP4 每卡节省 453 MiB（整个 KV 池的 30.1%）。

| 测试 | FP8 KV | NVFP4 KV |
| --- | ---: | ---: |
| 4K/128 | 5,008 / 323 | 5,018 / 309 |
| 32K/512 | 4,215 / 319 | 4,448 / 304 |

吞吐按 prefill / decode 显示，单位为 tok/s。各组使用同一对 PCIe 交换芯片下的 T10、NVFP4 权重、208,896 token 窗口、DFlash2 n=7 和 2,048 token 分块，运行时基于 vLLM v0.34.0。服务开启图文，吞吐测试使用高接受率的单路合成文本续写。4K/128 取三次实测的中位数，32K/512 实测一次。优化后复用了短上下文 QSA 预填充，并减少了分页预填充和解码中的解包指令。

另用一条含 204,004 个输入 token 的图文请求验证长上下文，其中图像占 49 token。两种 KV 精度都正确辨认了图片里的形状颜色，并找到了正文中段的检索码。

```bash
./build.sh
./launcher.sh --profile 2xT10/qwen4-35b-a3b/nvfp4/dflash2-nvfp4kv-1x208K-text-image.env \
  --gpu-devices 0,1 --tp-size 2 --ple-placement ram \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --speculative-model /path/to/Qwen4-35B-A3B-Dflash2
```

### 实验性路由专家数量

这两个实验 profile 均使用 RadixArk NVFP4 权重、主模型 NVFP4 KV、DFlash2 n=7、draft FP16 KV 和 Token Alpha 校准。在 **Profile manager → Apply profile preset → Experimental profiles** 中选择。

| Profile | 启动 GPU KV tokens | 4K/128 吞吐 | 32K/512 吞吐 | 100K/512 吞吐 |
| --- | ---: | ---: | ---: | ---: |
| 默认 Top-8 | 208,896 | 5,355 / 314 | 4,695 / 307 | 4,389 / 292 |
| [Top-4 + Token Alpha](../../experimental/qwen4-moe-topk/2xT10/nvfp4/dflash2-nvfp4kv-1x208K-top4-text-image.env) | 208,896 | 5,882 / 312 | 5,096 / 308 | 4,749 / 292 |
| [Top-16 + Token Alpha](../../experimental/qwen4-moe-topk/2xT10/nvfp4/dflash2-nvfp4kv-1x208K-top16-text-image.env) | 208,896 | 4,681 / 284 | 4,146 / 274 | 3,893 / 261 |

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
