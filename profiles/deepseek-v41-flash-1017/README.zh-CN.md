# DeepSeek V4.1 Flash 1017 Coder GGUF

[English](README.md) · 简体中文

[返回 Profile 指南](../README.zh-CN.md)

## 目录结构

目录树末级目录存放下文表格链接的路线 `.env` 文件；正式路线与 `experimental/` 实验性路线统一位于同一模型目录树中。

```text
profiles/deepseek-v41-flash-1017/
└── experimental/
    └── gguf_iq2_xxs/
        └── 8x16G/
            └── tp8/
```

## 实验性

该模型的全部路线位于 `profiles/deepseek-v41-flash-1017/experimental/`，均设置 `EXPERIMENTAL=1`。

### gguf_iq2_xxs

权重 [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF)

#### 8x16G

在 8xT10 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | ---: | ---: |
| [gguf-iq2xxs-nvfp4kv-2x1048K-text-only.env](experimental/gguf_iq2_xxs/8x16G/tp8/gguf-iq2xxs-nvfp4kv-2x1048K-text-only.env) | NVFP4 / MXFP8 / FP8 | AR（1） | 2 × 1,048,576 | **1,085.71 / 40.31** | **956.38 / 37.86** |
| [gguf-iq2xxs-nvfp4kv-2x1048K-text-only.env](experimental/gguf_iq2_xxs/8x16G/tp8/gguf-iq2xxs-nvfp4kv-2x1048K-text-only.env) | NVFP4 / MXFP8 / FP8 | DSpark/7（1） | 2 × 1,048,576 | **579.32 / 69.98** | **472.32 / 63.90** |
| [gguf-iq2xxs-nvfp4kv-2x1048K-text-only.env](experimental/gguf_iq2_xxs/8x16G/tp8/gguf-iq2xxs-nvfp4kv-2x1048K-text-only.env) | NVFP4 / MXFP8 / FP8 | DSpark/7（2 路合计，MXFP8 舍入修复前） | 2 × 1,048,576 | 598.39 / 78.58 | 479.00 / 72.24 |

实验性 TP8 + EP8 Profile，已验证 2 × 1,048,576 启动容量。使用 NVFP4/MXFP8/FP8 混合 KV 和内存映射 Engram；吞吐单位为 tok/s。

## 说明

### 测速口径

- 基于 vLLM v0.34.0 的 Docker 运行时在启动时分配了 2,183,382 个 GPU KV token，满足两路各 1,048,576 token。压缩 MLA 缓存使用 NVFP4，滑动窗口使用 MXFP8，Lightning Indexer 使用 FP8。该纯文本 Profile 使用 1,408-token 预填充分块、FP16 分组专家 GEMM、分段 CUDA Graph 自回归解码；部分注意力投影和共享专家使用 FP8 Marlin W8A16，路由专家沿用原始 GGUF 码本。
- 单路 4K/128 取同形状热身后三轮中位数，32K/512 热身后测一轮。双路预填充计至最后一路首 token，解码统计共同解码窗口内的总吞吐。表中结果均通过 Launcher 重复序列 `1 2 3 4` 的逐 token 校验。最长测速输入为 32K；Engram 缓存复用程度随输入变化。
- Profile 默认使用 AR。实验性 DSpark `n=7` 配置使用本地打包草稿、开启前缀缓存，每卡分配 2,289 MiB KV，启动池为 2,127,463 个 GPU KV token。DSpark 单路数据在恢复注意力输出分组投影前的 MXFP8 舍入之后测得，两档草稿接受率均为 100%。该轮双路测速在客户端统计阶段中止；表中双路为此前实测，32K/512 草稿接受率为 99.78%。
- 修复后，三组单路和两组双路前缀缓存冷热对照的输出 token 与首 token 候选 logprob 一致。同一 Coder 权重在 vLLM 和 llama.cpp 的中文短篇对照中均出现过复读或情节未完成。

### 准备模型

下载官方配置和 tokenizer，以及 ISTA 的 IQ2_XXS 权重和共用的 IQ4_NL Engram 分片。修改配置需要 Hugging Face CLI 和 `jq`，在仓库根目录执行：

```bash
model_dir="$PWD/models/deepseek-v41-coder"
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  config.json tokenizer.json tokenizer_config.json --local-dir "$model_dir"
hf download ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF \
  --include 'IQ2_XXS/*.gguf' 'DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf' \
  --local-dir "$model_dir"
stem="$model_dir/IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS"
if [ ! -e "$stem-00006-of-00006.gguf" ]; then
  ln -s ../DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf "$stem-00006-of-00006.gguf"
fi
jq 'del(.quantization_config) | .text_config |= (
  del(.quantization_config) | .n_routed_experts = 192 |
  .num_nextn_predict_layers = 0 | .sm75_sparse_mla = true
)' "$model_dir/config.json" > "$model_dir/config.sm75.json" &&
  mv "$model_dir/config.sm75.json" "$model_dir/config.json"
```

运行 `./build.sh`，再打开 `./launcher.sh`。选择下载的模型目录和上表 Profile，然后选中八张 T10，设置 TP8 × PP1。
