# Qwen3.8 Flash Next · 8xT10

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../README.zh-CN.md)

T10 单卡 16 GiB。在 Launcher 选择 TP8 × PP1。图文 Profile 采用 DCP=2、PCIe P2P、Marlin W4A16 专家、FP8 E4M3 主模型 KV、DFlash2 七草稿以及每卡 3,200 MiB 的 KV 预算。测试使用 SSD 直读 PLE、2,048 token 预填充分块和 FULL 解码 CUDA Graph，另通过单路图文冒烟。 [NVFP4 权重](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) · [DFlash2 草稿](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6)

此档位于 Launcher 的 **Experimental profiles** 菜单。要保留三路各 240,000 token 的容量，请使用 `--set DISABLE_PREFIX_CACHING=1`。表中数据使用全局 Prefix Cache 关闭时的紧凑 KV 分配。在 v0.3.7-post3 上开启 Prefix Cache 后，同样的 3,200 MiB/卡预算报告 642,352 个 KV token，即 240,000 token 每路时启动估算为 2.68 路。FULL decode CUDA Graph 正常启动，第二条请求使用相同的系统提示，15,630 个输入 token 中命中 15,360 个。

| Profile | 上下文 | 启动 GPU KV token 数 | 测速并发 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| [DFlash2 + FP8 KV，三路图文](../../experimental/qwen38-flash-next/8xT10/nvfp4/dflash2-fp8kv-3x240K-text-image.env) | 3 × 240,000 | 720,000 | 1 | 3080.72 / 257.24 | 2292.20 / 233.78 |
| [DFlash2 + FP8 KV，三路图文](../../experimental/qwen38-flash-next/8xT10/nvfp4/dflash2-fp8kv-3x240K-text-image.env) | 3 × 240,000 | 720,000 | 3 | 2848.51 / 498.36 | 2245.93 / 445.77 |

使用从 v0.3.5-post2 构建的 Docker 镜像复测，基线为 vLLM v0.34.0、CUDA 13.0，启用了 SM75 GDN 和分页 QSA 优化。复测时请在以 fast 模式启动 Launcher 前导出以下变量，并确保 Docker 进程继承这些变量。

```bash
export VLLM_QWEN4_SM75_TUNING=1
export VLLM_QWEN4_SM75_GDN_WARPS=2
export VLLM_QWEN4_SM75_FUSED_FRAGMENTS=1
export VLLM_SM75_QSA_ATTN_CUDA=1
```

启动时 GPU KV 池报告 720,000 token，CPU 和 SSD KV 回落均关闭。吞吐测试使用 Launcher 的纯文本重复序列 `1 2 3 4`，输出均通过逐 token 校验。吞吐单位为 tok/s。三路同时发起时，预填充计至最后一路首 token，解码统计共同解码窗口。每个并发档的 4K/128 取三轮中位数，32K/512 测一轮。
