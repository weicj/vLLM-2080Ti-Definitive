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

## NVFP4 KV 容量与吞吐

以下 FP8 KV 对照和近满窗图文验证来自 v0.3.5-post3 的 Marlin 运行时。

该档使用 TP2、DCP1、FP16 计算、DFlash2 n=7 和 FULL Decode CUDA Graph。主模型长程 QSA 的 K/V 使用 E2M1 数据，每 16 个元素共用一个 E4M3 scale。每个 256 维向量占 144 字节，数据体积比 FP8 小 43.75%。草稿模型的 KV 使用 FP16。

KV 常驻显存，实测时 Engram 放在主存。每条请求支持一张图片，图像处理上限为 50,176 像素，独立 KV 池使用时关闭前缀缓存。208,896 token 窗口包含输入和生成。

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

在交互式 launcher 中进入 **Profile manager → Edit current runtime parameters → Qwen4 routed experts**。选好专家数后，可选择 `none` 或 `token_alpha`。选择 **Checkpoint default** 可恢复该 checkpoint 的默认 Top-8，启动前的配置摘要会显示当前选择。

脚本启动时，可使用下面的完整 JSON 配置体验 Top-4 和 Token Alpha 校准。`--set` 会替换整个 `ADDITIONAL_CONFIG_JSON`，因此应把启动时需要的其他选项也放在这个对象中。交互菜单会把 Qwen4 设置合并进已有对象。 [论文](https://arxiv.org/abs/2612.13386)

```bash
--set 'ADDITIONAL_CONFIG_JSON={"qwen4_moe":{"top_k":4,"norm_calibration":"token_alpha"},"gdn_prefill_backend":"flashqla_legacy"}'
```

默认 Top-8 和校准的参考专家数均来自 checkpoint。可设置 `"norm_calibration":"none"`，在相同专家数下对照标准归一化的表现。该选项作用于 SM75 上的 Qwen4 主模型，要求关闭 EPLB 和路由专家 ID 返回。
