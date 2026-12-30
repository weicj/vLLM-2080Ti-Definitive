# Qwen4 SM75 runtime guards

## FP16 main KV routing (launcher + QSA)

`Qwen4Exp` QSA supports `auto` (BF16 on BF16 models, FP16 on SM75 half models),
explicit `float16`/`fp16`, FP8 E4M3 and NVFP4 main KV. `launcher.sh`
normalizes Qwen4 `KV_CACHE_DTYPE=float16`/`fp16` (including the `MODE=safe`
FP16 oracle) to vLLM's `auto` form so the effective env and `--kv-cache-dtype`
argument are resolvable and accepted by QSA; unknown dtypes still fail during
validation. `docker/sm75/patches/qwen4/fp16-kv.patch` adds the explicit
`float16`/`fp16` aliases to the QSA backend and implementation allow-lists.
Other model families are unaffected.
