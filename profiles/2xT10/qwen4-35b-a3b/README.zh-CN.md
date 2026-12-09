# Qwen4 35B-A3B · 2xT10

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../README.zh-CN.md)

权重 [AutoRound INT4 W4A16](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound) · [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [草稿隐藏状态参考](https://github.com/incoai/splash/pull/951)

| Profile | 上下文 | 输入 | 启动 KV 容量 (token) | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | ---: | --- | ---: | ---: | ---: |
| [AutoRound INT4](int4/dflash2-fp8kv-1x420K-text-image.env) | 1 × 420,000 | 图文 | 423,652 | 4985.48 / 360.78 | 4019.91 / 324.88 |
| [NVFP4 权重与 NVFP4 KV](nvfp4/dflash2-nvfp4kv-1x208K-text-image.env) | 1 × 208,896 | 图文 | 208,896 | 5018 / 309 | 4448 / 304 |

实测环境为 2 × T10 16 GiB、同一 PCIe 交换芯片内 P2P，v0.3.5 候选运行时基于官方 vLLM v0.34.0 Docker 镜像。此档使用 DFlash2（n=7）、主模型 FP8 KV、草稿 FP16 KV、Marlin、内存 Engram 和 FULL decode CUDA Graph。Fast 模式的预填充启用 HC 序列并行和优化后的稀疏注意力。Prefill 批次为 4,096 tokens，显存利用率为 0.9685。吞吐取三轮 4K/128 和四轮 32K/512 的中位数。

图像处理器将每张图限制在 1,048,576 像素以内。AutoRound INT4 通过 480 × 480 图像问答。纯文本续写按表中路数并发，4K/128 取三轮中位数，32K/512 测一轮。并发解码统计共同解码窗口内的总吞吐。上下文容量由启动时的 KV 池确认。

双路 200K 候选档在 0.97 显存利用率下获得 398,437 个启动 KV tokens，低于双路需要的 400,000。

## NVFP4 KV 容量与吞吐

该档使用 TP2、DCP1、Marlin、FP16 计算、DFlash2 n=7 和 FULL Decode CUDA Graph。主模型长程 QSA 的 K/V 使用 E2M1 数据，每 16 个元素共用一个 E4M3 scale。每个 256 维向量占 144 字节，数据体积比 FP8 小 43.75%。草稿模型的 KV 使用 FP16。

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
