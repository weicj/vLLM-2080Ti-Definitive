# DeepSeek V4.1 Flash 1017 Coder

English | [简体中文](README.zh-CN.md)

The experimental native vLLM route uses TP8 + EP8 on eight T10 GPUs. It reads the six-shard ISTA GSQ-RCO Coder IQ2_XXS checkpoint, uses SM75 sparse MLA with a mixed NVFP4/FP8 cache layout, and keeps the Engram table memory-mapped. [ISTA checkpoint](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF)

| Profile | Context | Sequences | Status |
| --- | ---: | ---: | --- |
| [IQ2_XXS, 2 × 1,048K](gguf-iq2xxs-nvfp4kv-2x1048K-text-only.env) | 2 × 1,048,576 | 2 | experimental, validated startup |

The vLLM v0.34.0 Docker runtime allocated 2,183,382 GPU KV tokens at startup, enough for two sequences of 1,048,576 tokens each. The compressed MLA cache uses NVFP4, the sliding window uses MXFP8, and the Lightning Indexer uses FP8. This text-only profile uses a 1,408-token prefill chunk with grouped FP16 expert GEMMs and piecewise CUDA Graph for autoregressive decode. Selected attention and shared-expert projections run through FP8 Marlin W8A16. Routed experts use the original GGUF codebooks.

| Route and benchmark concurrency | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: |
| AR, 1 | **1,085.71 / 40.31** | **956.38 / 37.86** |
| DSpark `n=7`, 1 | **579.32 / 69.98** | **472.32 / 63.90** |
| DSpark `n=7`, 2 aggregate (before the MXFP8 rounding fix) | 598.39 / 78.58 | 479.00 / 72.24 |

Throughput is in tok/s. Single-stream 4K/128 reports the median of three runs after a same-shape warmup, and 32K/512 reports one run after warmup. Two-stream prefill ends at the last first token, and decode reports aggregate throughput over the shared decode window. All reported runs passed the Launcher's token-by-token check on the repeated `1 2 3 4` sequence. The longest benchmark prompt was 32K. The 2 × 1M figure comes from the startup capacity check. Engram cache reuse varies by input.

The profile defaults to AR. The experimental DSpark `n=7` setup uses a locally packed draft, prefix caching, and 2,289 MiB of KV per GPU, with 2,127,463 GPU KV tokens at startup. The single-stream DSpark runs followed the restoration of MXFP8 rounding before the grouped attention output projection, and both reached 100% draft acceptance. The two-stream rerun stopped during client-side reporting. The earlier two-stream result shown above reached 99.78% acceptance at 32K/512.

After the fix, three single-stream and two concurrent prefix-cache comparisons matched output token IDs and first-token top logprobs between cold and warm requests. With the same Coder checkpoint, both vLLM and llama.cpp produced examples of repetition or incomplete plots in Chinese short fiction. [Performance audit (Chinese)](../../../docs/deepseek-v41-sm75-performance-audit.zh-CN.md)

Download the official model configuration and tokenizer, plus the ISTA IQ2_XXS weights and its shared IQ4_NL Engram shard. Run these commands from the repository root with the Hugging Face CLI and jq installed.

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

Run `./build.sh`, then open `./launcher.sh`. Select the downloaded model directory, the profile above, and all eight T10 GPUs with TP8 × PP1.
