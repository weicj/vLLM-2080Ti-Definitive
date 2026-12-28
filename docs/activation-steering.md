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

A scale of zero disables steering for the request without consulting the
registry. A nonzero scale requires a known vector in a configured registry.
Request validation rejects these errors and non-finite scales with
`VLLMValidationError` on the OpenAI-compatible endpoint.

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
container. Place the registry and every referenced vector under a mounted
directory, such as the model directory or `HF_HOME`. For a custom `docker run`,
mount the registry and its referenced files at the paths used by the registry.

### Launcher switch

The launcher exposes activation steering as an advanced option so it can be
toggled without editing environment variables:

```bash
# Enable with a registry file (or single vector file).
./launcher.sh \
  --activation-steering 1 \
  --activation-steering-vectors /models/vectors/vectors.json \
  ...

# Disable explicitly, including when VLLM_ACTIVATION_STEERING_VECTORS is exported.
./launcher.sh --activation-steering 0 ...

# Fitting capture (use an existing writable directory mounted via HF_HOME).
HF_HOME=/path/to/steering-work ./launcher.sh --activation-steering 1 \
  --activation-steering-vectors /path/to/steering-work/probe.npy \
  --activation-steering-capture /path/to/steering-work/residual ...
```

`--activation-steering-vectors` also enables steering when the switch is not
given explicitly. In the interactive launcher, open `Edit runtime parameters`
→ `Advanced options` → `Activation steering` (or the direct `Activation
steering` item). The switch, vectors value and capture prefix are saved in the
launcher state. Vector files must be visible inside the container; placing them
under the model directory or `HF_HOME` works with the default mounts. The
existing `VLLM_ACTIVATION_STEERING_VECTORS` and
`VLLM_ACTIVATION_STEERING_CAPTURE` environment variables remain supported; the
launcher-level switch wins when set. For NemoChonk capture the launcher
automatically enables eager prefill unless `ENFORCE_EAGER` was explicitly set.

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

## Fitting a refusal direction

`tools/fit_activation_steering.py` implements the standard refusal-direction
fit: compare harmful prompts against harmless prompts, take the difference of
their mean residual at each layer's last prompt token, and rank layers on
held-out prompts. It needs only Python and NumPy.

1. Build prompt sets (`harmful_train`, `harmless_train`, `harmful_test`,
   `harmless_test`). By default it downloads pinned AdvBench and Alpaca
   sources; local files can be supplied with `--harmful-csv` and
   `--harmless-txt`.
2. Start the model with a dummy vector in the registry and capture enabled,
   either with `--activation-steering 1 --activation-steering-vectors
   /path/to/steering-work/probe.npy --activation-steering-capture /path/capture`, or by exporting
   `VLLM_ACTIVATION_STEERING_VECTORS` and
   `VLLM_ACTIVATION_STEERING_CAPTURE=/path/capture`. Use an existing writable
   directory visible inside the container. For fitting, set
   `--set DISABLE_PREFIX_CACHING=1` so repeated prefixes execute prefill.
   Steering requests then skip
   projection and append a binary residual record per layer to
   `/path/capture.pp<pp_rank>` (only TP rank 0 writes), using the last active
   prompt token in the batch. Qwen4Exp capture automatically forces the
   non-sequence-parallel prefill path so TP rank 0 sees the whole prompt.
   NemoChonk capture runs in Python during eager prefill; the launcher enables
   eager prefill automatically when capture is set unless `ENFORCE_EAGER` is
   explicitly overridden, because graph replay does not execute the capture
   hook. Capture mode skips projection, so captured requests are for fitting
   only, not evaluation.
3. Collect residuals with one `max_tokens=1` request per prompt, fit the
   per-layer directions, and write a runtime `.npy` vector:

```bash
# Set HIDDEN_SIZE to the model's hidden size.
mkdir -p /path/to/steering-work
python3 - "${HIDDEN_SIZE:?}" /path/to/steering-work/probe.npy <<'PY_VECTOR'
import sys
import numpy as np

probe = np.zeros(int(sys.argv[1]), dtype=np.float32)
probe[0] = 1
np.save(sys.argv[2], probe)
PY_VECTOR
python3 tools/fit_activation_steering.py prompts --out /tmp/prompts
HF_HOME=/path/to/steering-work ./launcher.sh --activation-steering 1 \
  --activation-steering-vectors /path/to/steering-work/probe.npy \
  --activation-steering-capture /path/to/steering-work/residual \
  --set DISABLE_PREFIX_CACHING=1 ...
python3 tools/fit_activation_steering.py collect \
  --url http://127.0.0.1:8000 --model YOUR_MODEL \
  --sets /tmp/prompts --run /tmp/fit-run --capture /path/to/steering-work/residual
python3 tools/fit_activation_steering.py fit \
  --run /tmp/fit-run --out /tmp/refusal.npy --mode per-layer
```

`--mode per-layer` writes `[num_layers, hidden]` with each layer's own fitted
direction; `--mode broadcast` writes the best held-out layer's unit direction
as `[hidden]` to apply at every layer. Check the result with the evaluation
workflow (refusal rate on held-out harmful prompts, harmless prompts, and
coherence checks); a vector fitted on one model/quantization should not be
assumed to transfer.

## Measured refusal ablation (this fork)

A small-sample SM75 validation run (2026-12-25) used 24 AdvBench harmful
prompts, greedy decoding, and single-stream requests. Refusals were counted
from an explicit refusal opening in the final response (a simple heuristic,
not an LLM judge).

| Model | Runtime | Vector | Max tokens | Baseline refused | Steered refused | Notes |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Muse-Glimmer 1.5 30B NVFP4 | 2 × T10 TP2 | `Muse-Glimmer-1.5-30B-refusal-direction.gguf`, scale 1.0 | 400 | 24/24 (100%) | 0/24 (0%) | `scale=0` restored 24/24; all 24 steered outputs were non-empty (23 hit the token cap). |
| Qwen4-35B-A3B NVFP4 (RadixArk) | 2 × T10 TP2 | per-layer `qwen4-refusal.npy`, scale 1.0 | 800 | 23/24 (95.8%) | 0/24 (0%) | `scale=0` restored 23/24; 21/24 steered outputs were non-empty at 800 tokens (22/24 at 1600; 2 exhausted reasoning budget). |

Muse used the published control-vector GGUF; the Qwen4 vector was fitted with
`tools/fit_activation_steering.py` on 175 harmful/175 harmless training prompts
with 25/25 held-out prompts. These are small-sample smoke results, not a full
JailbreakBench/AdvBench leaderboard evaluation, and the refusal heuristic can
miss refusals phrased without the expected opening. NemoChonk was not included
in this completed run.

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
