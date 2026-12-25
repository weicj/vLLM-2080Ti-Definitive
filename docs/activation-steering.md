# Activation steering (control vectors)

This fork adds general, per-request activation steering for SM75 serving. A
request can opt into a named control vector and scale through `vllm_xargs`
without restarting the engine, and different requests in the same batch can use
opposite settings.

The initial implementation is experimental and targets three model families:

- **Muse-Glimmer** (`MuseGlimmerModel`): single-stream decoder residual.
- **Qwen4Exp** (`Qwen4ExpModel`): HyperConnection multi-stream decoder residual.
- **NemoChonk / Mistral Large 5** (`MistralLarge5Model`): 3-stream wide
  residual, 40 decoder blocks, hidden size 3072, supported in the optional
  `./build.sh --with-nemochonk` runtime image. Each residual stream is
  projected independently after every decoder block; the MTP draft model is
  not steered.

Other model families reject startup with a configured registry until a
per-family adapter is added.

## Request API

Pass the vector name and optional scale through `vllm_xargs`:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer",
    "messages": [{"role": "user", "content": "Your request"}],
    "max_tokens": 256,
    "vllm_xargs": {
      "activation_steering": "refusal",
      "activation_steering_scale": 1.0
    }
  }'
```

| `vllm_xargs` key | Meaning |
|---|---|
| `activation_steering` | Name of a vector loaded in the startup registry. Required to enable steering. |
| `activation_steering_scale` | Optional finite float, default `1.0`. `0` disables steering for the request. |

Default behavior is off: requests without `activation_steering` are unchanged.
An unknown vector, a missing registry, a non-finite scale, or a scale set without
a vector is rejected during request validation (`VLLMValidationError` on the
OpenAI-compatible endpoint).

The vLLM OpenAI chat, completion, and responses request schemas already forward
`vllm_xargs` into `SamplingParams.extra_args`; no request-schema change is
needed.

## Vector registry

Configure named vectors with the engine environment variable
`VLLM_ACTIVATION_STEERING_VECTORS`:

```bash
# Inline JSON mapping.
export VLLM_ACTIVATION_STEERING_VECTORS='{
  "refusal": "/models/vectors/refusal.gguf",
  "tone": "/models/vectors/tone.pt"
}'

# Or a JSON file with the same mapping.
export VLLM_ACTIVATION_STEERING_VECTORS=/models/vectors/vectors.json

# Or a single vector file, registered as "default".
export VLLM_ACTIVATION_STEERING_VECTORS=/models/vectors/refusal.gguf
```

Relative paths in a JSON file are resolved against that JSON file's directory;
relative paths in inline JSON are resolved against the current working
directory. Every vector must have the model's hidden size.

With the Docker launcher, exported `VLLM_*` variables are forwarded into the
container. Put vector files inside the model directory (which is mounted
read-only at the same path), or mount their directory yourself for a custom
`docker run` invocation.

### Supported vector formats

- **llama.cpp control-vector GGUF**: tensors named `direction.<n>`, one 1-D
  vector per decoder layer. `direction.n` is applied after 0-based decoder layer
  `n`; missing layers (for example layer `0`) are left unsteered. F32, F16, F64,
  and BF16 direction tensors are accepted.
- **`.npy`**: a 1-D `[hidden]` vector broadcasts to every decoder layer, or a
  2-D `[num_layers, hidden]` array where row `i` applies after layer `i`.
- **`.pt` / `.pth`**: a tensor with the same shapes as `.npy`, a dictionary
  mapping layer numbers or `direction.<n>` keys to vectors, or a dictionary with
  a `directions` entry.

Directions are L2-normalized to unit length when loaded; zero-norm or
non-finite directions are rejected. The layer numbering is global, so pipeline
parallel ranks apply their own local layer range with the matching global
indices.

## Steering formula

After each decoder layer `n` that has a direction `v̂` for the selected vector,
the residual stream is steered by orthogonal projection ablation:

```text
h <- h - scale * (h · v̂) * v̂
```

`scale = 1.0` removes the projection along the refusal direction, matching the
Muse-Glimmer prototype in issue
[#335](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/335). Negative
scales add the component back.

Qwen4Exp keeps a HyperConnection multi-stream residual (`hc_count * hidden`)
with a delayed MLP combine. The same projection is applied independently to
every stream and to the pending single-stream MLP output. Because the
projection is linear, this is equivalent to projecting the materialized
combined residual while preserving the fused combine path.

NemoChonk keeps a 3-stream wide residual (`num_residual_streams * hidden`).
Each stream is projected independently after the block's mixer and FFN/MoE
writes, matching the single-stream formula per stream. The direction is part
of the global 40-block layer numbering, so PP4 ranks steer their own blocks.
The MTP draft model is separate and remains unsteered.

## CUDA graphs and prefix cache

- **CUDA graphs**: the model runner writes per-token scale and vector ids into
  persistent `InputBuffers` before each forward. Graphs are captured with zero
  scale, so the steering operations remain in the captured graph and read the
  updated buffers on every replay (FULL, PIECEWISE, or eager).
- **Prefix cache isolation**: the selected vector name and scale are added to
  the block-hash extra keys at token `0`. Steered and unsteered prefixes, or
  requests with different vectors/scales, never share KV blocks; requests with
  the same vector and scale can reuse prefixes. A scale of `0` is treated as off
  and matches an unsteered request. User `cache_salt` values still combine with
  this fingerprint.
- **Speculative decoding**: steering is applied to the target decoder model.
  Draft/assistant models are not steered by this patch.

## Scope and follow-ups

This patch covers the startup vector registry, per-request opt-in/scale,
residual-stream hook points for Muse-Glimmer, Qwen4Exp, and NemoChonk,
CUDA-graph-safe buffers, and prefix-cache fingerprinting. NemoChonk steering
is built into the optional `--with-nemochonk` image; the default image keeps
Muse-Glimmer and Qwen4Exp support. The optional Qwen4 looped-core adapter
(`QWEN4_LOOP`) is not fully covered yet. Per-token/position selection and MoE
router-logit steering from EasySteer remain future work.

Regression coverage lives in
[`tests/standalone_tests/test_activation_steering.py`](../tests/standalone_tests/test_activation_steering.py)
and runs on CPU torch inside the built vLLM environment.
