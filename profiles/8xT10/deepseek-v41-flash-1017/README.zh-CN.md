# DeepSeek V4.1 Flash 1017 Coder

[English](README.md) | 简体中文

实验性的原生 vLLM 路线在 8 张 T10 上使用 TP8 + EP8。它读取 ISTA GSQ-RCO Coder IQ2_XXS 六分片权重，使用 SM75 稀疏 MLA 和 NVFP4/FP8 混合 KV 布局，并以内存映射方式读取 Engram 表。 [ISTA 权重](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF)

| Profile | 上下文 | 并发 | 状态 |
| --- | ---: | ---: | --- |
| [IQ2_XXS，2 × 1,048K](gguf-iq2xxs-nvfp4kv-2x1048K-text-only.env) | 2 × 1,048,576 | 2 | 实验档，已验证启动 |

基于 vLLM v0.34.0 的 Docker 运行时在启动时分配了 2,183,382 个 GPU KV token，通过两路各 1,048,576 token 的容量检查。压缩 MLA 使用 NVFP4，滑动窗口使用 MXFP8，Lightning Indexer 使用 FP8。该纯文本 Profile 使用 1,408 token 分块预填充、FP16 分组专家 GEMM 和分段 CUDA Graph 自回归解码。部分注意力投影和共享专家使用 FP8 Marlin W8A16。路由专家沿用 GGUF 码本。

| 路线与测速并发 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: |
| AR，1 | **1,085.71 / 40.31** | **956.38 / 37.86** |
| DSpark `n=7`，1 | **579.32 / 69.98** | **472.32 / 63.90** |
| DSpark `n=7`，2 路合计（MXFP8 舍入修复前） | 598.39 / 78.58 | 479.00 / 72.24 |

吞吐单位为 tok/s。单路 4K/128 取同形状热身后三轮中位数，32K/512 热身后测一轮。双路预填充计至最后一路首 token，解码统计共同解码窗口内的总吞吐。表中结果均通过 Launcher 重复序列 `1 2 3 4` 的逐 token 校验。最长测速输入为 32K，双路 1M 来自启动容量检查。Engram 缓存复用程度随输入变化。

Profile 默认使用 AR。DSpark `n=7` 实验配置使用本地打包的草稿，开启前缀缓存，每卡分配 2,289 MiB KV，启动池为 2,127,463 个 GPU KV token。表中 DSpark 单路数据来自恢复注意力输出分组投影前的 MXFP8 舍入之后，两档草稿接受率均为 100%。该轮双路测速在客户端统计阶段中止，表中双路为此前实测，32K/512 草稿接受率为 99.78%。

修复后，三组单路和两组双路前缀缓存冷热对照的输出 token 与首 token 候选 logprob 一致。同一 Coder 权重在 vLLM 和 llama.cpp 的中文短篇对照中均出现过复读或情节未完成。 [性能审计](../../../docs/deepseek-v41-sm75-performance-audit.zh-CN.md)

下载官方配置和 tokenizer，以及 ISTA 的 IQ2_XXS 权重和共用的 IQ4_NL Engram 分片。修改配置需要 jq。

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
