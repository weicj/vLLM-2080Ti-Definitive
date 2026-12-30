# Prefill 吞吐门禁

`tools/prefill_gate.py` 是一个独立、低依赖的长提示词 prefill 验证工具，适用于
OpenAI 兼容端点。它补足 `tools/paired_quality_gate.py` 的定位：后者关注配对
解码任务，本工具关注有效 prefill 吞吐、prompt 计算计数和长上下文检索。

## 测量内容

每次运行会：

1. 用本地 tokenizer 构造指定 token 长度的新提示词，并可在指定深度插入随机
   needle。
2. 发起一次流式请求，记录首 token 时间（TTFT）、总耗时、服务端 usage 和生成
   文本。
3. 以 `prompt_tokens / TTFT` 计算客户端观测到的有效 prefill 吞吐。引擎内部的
   prefill 计时可能不含 HTTP、排队和首 token 开销，因此内部数字可能更高。
4. 可选读取请求前后的 `vllm:prefill_computed_tokens_total`，确认其增量与
   prompt token 数一致。
5. 可选检查回答中是否出现 needle 文本。

默认每次运行都带唯一请求 nonce，避免前缀缓存把长提示词变成缓存命中；只有在
明确要测缓存行为时才使用 `--no-unique`。

## 用法

```bash
python3 tools/prefill_gate.py \
  --url http://127.0.0.1:8000/v1 \
  --model Qwen4-35B-A3B-NVFP4 \
  --tokenizer /path/to/Qwen4-35B-A3B-NVFP4 \
  --lengths 4096,32768,131072 \
  --max-tokens 16 \
  --check-prefill-metric \
  --min-prefill-tok-s 1000 \
  --out /tmp/qwen4-prefill
```

工具会写出 `<out>.json`、`<out>.csv`，并在终端打印逐次结果。`--format json`
会把完整报告输出到 stdout。只测吞吐可用 `--no-needle`；服务端不接受
`stream_options` 时用 `--no-stream-usage`，此时请同时提供 `--tokenizer` 或
`--prompt-tokens`。

显式提示词模式：

```bash
python3 tools/prefill_gate.py \
  --url http://127.0.0.1:8000/v1 \
  --model my-model \
  --prompt "Read the document and answer the final question." \
  --prompt-tokens 4096
```

没有 needle 问题时使用 `--no-needle`。启用 `--needle` 时，回答中必须出现随机
生成的 code（或通过 `--needle-code` 指定），推理流中的 reasoning 文本也计入
检查。

## 指标交叉检查

启用 `--check-prefill-metric` 时，`vllm:prefill_computed_tokens_total` 必须存在，
请求期间必须增长，并且增量与 prompt token 数的偏差不超过
`--metric-tolerance-pct`（默认 `5%`）。请在空闲端点上运行；并发请求会改变
前后采样的差值。非 vLLM 服务或没有指标的端点使用 `--metrics-url off`（除非
显式要求检查，否则默认跳过）。

## 退出码

- `0`：全部通过。
- `1`：门禁失败（needle 未命中、prefill 速率低于 `--min-prefill-tok-s`，或
  prefill 指标不匹配）。
- `2`：参数或配置错误（例如 `--lengths` 没有提供 `--tokenizer`）。
- `3`：请求或传输失败。
