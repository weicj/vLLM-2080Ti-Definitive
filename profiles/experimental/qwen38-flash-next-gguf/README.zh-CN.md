# Qwen3.8 Flash Next GGUF

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../README.zh-CN.md)

## 4 x T10 16 GiB

GGUF 支持仍处于实验阶段。Profile 使用 TP4 × PP1、DCP=2、FP8 E4M3 KV 和 DFlash2 七草稿。将原始模型的配置和 tokenizer 目录设为 `MODEL_DIR`，下载全部 GGUF 分片，并在交互菜单将 `GGUF_FILE` 指向首分片、`GGUF_MM_PROJ` 指向 BF16 视觉投影。 [UD-Q2_0](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-Q2_0) · [模型配置与 tokenizer](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [DFlash2 草稿](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6) · [ISTA Coder IQ1_M 及视觉投影](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/tree/bba88856f8c3c0c9e40e45f82d05e228b814ac43)

Flash Next GGUF 可在 Launcher 打开前缀缓存，使用常规 KV 分配。四卡 UD-Q2_0 在每卡 1,250 MiB 的 KV 预算下通过 2 × 8,192 token 容量检查。

| Profile | 上下文 | 启动 GPU KV token 数 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [UD-Q2_0 单路图文](4xT10/ud-q2-0/dflash2-fp8kv-1x262K-text-image.env) | 1 × 262,144 | 262,144 | 1 | 1196.30 / 161.95 | 1007.15 / 150.51 |
| [ISTA Coder IQ1_M 三路图文](4xT10/iq1-m-coder/dflash2-fp8kv-3x262K-text-image.env) | 3 × 262,144 | 786,432 | 1 | 1233.53 / 146.46 | 1055.65 / 138.44 |
| ↳ 同一 Profile | 3 × 262,144 | 786,432 | 3 | 1217.15 / 202.51 | 1028.36 / 190.07 |

数据来自带额外 GGUF 算子的 vLLM v0.34.0 SM75 实验镜像，使用 SSD 直读 PLE 和 FULL 解码 CUDA Graph。预填充分块为 2,048 token。IQ1_M 使用独立 KV 页池，每卡 KV 预算为 4,096 MiB。

v0.3.1 发布镜像复核了两档的启动 KV 容量，均通过图文冒烟。吞吐按预填充 / 解码显示，单位为 tok/s。测试使用 Launcher 纯文本续写序列，草稿接受率为 100%。4K/128 取三轮中位数，并发解码统计共同解码窗口内的总吞吐。
