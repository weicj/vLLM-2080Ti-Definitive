#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work/model" "$work/draft"
echo '{"model_type":"muse_glimmer","architectures":["MuseGlimmerForConditionalGeneration"]}' >"$work/model/config.json"
echo '{"model_type":"qwen3","architectures":["DFlash2DraftModel"]}' >"$work/draft/config.json"
unset VLLM_DOCKER_IMAGE SM75_MUSE_LONG_QK SM75_MUSE_SWA_TAIL
review() {
  local size=$1 devices=$2 tp=$3
  "$root/launcher.sh" --print-config --mode fast --model-dir "$work/model" \
    --speculative-model "$work/draft" --gpu-devices "$devices" --tp-size "$tp" --pp-size 1 \
    --profile "experimental/muse-glimmer-1.5-30b/2xT10/nvfp4/dflash2-fp16kv-1x${size}K-text-only.env"
}
for size in 16 262; do
  review "$size" 0,1 2 >"$work/summary"
  python3 - "$work/summary" "$size" <<'PY'
import json,shlex,sys
command=shlex.split(open(sys.argv[1]).read().strip().splitlines()[-1])
def option(k):
    return command[command.index(k)+1]
assert any('-muse-vllm' in item for item in command)
assert 'SM75_MUSE_TP2=1' in command and 'SM75_MUSE_LONG_QK=off' in command
assert 'SM75_MUSE_SWA_TAIL=0' in command and 'VLLM_KV_CACHE_LAYOUT=BLNHC' in command
assert option('--quantization')=='modelopt_mixed'
assert option('--reasoning-parser')=='muse_glimmer'
assert option('--kv-cache-dtype')=='float16'
assert json.loads(option('--limit-mm-per-prompt'))==dict(image=0,video=0)
assert json.loads(option('--compilation-config'))['cudagraph_mode']=='FULL_DECODE_ONLY'
spec=json.loads(option('--speculative-config'))
assert spec['method']=='dflash' and spec['num_speculative_tokens']==7
assert spec['draft_tensor_parallel_size']==2 and spec['attention_backend']=='TRITON_ATTN'
assert '--language-model-only' not in command
context,chunk,mib=(16384,5120,1280) if sys.argv[2]=='16' else (262144,5184,2240)
assert int(option('--max-model-len'))==context
assert int(option('--max-num-batched-tokens'))==chunk
assert int(option('--kv-cache-memory-bytes'))==mib*1024**2
PY
done
if review 16 0 1 >"$work/bad" 2>&1; then exit 1; fi
grep -q 'Muse Glimmer' "$work/bad"
if SM75_MUSE_LONG_QK=invalid review 262 0,1 2 >"$work/bad" 2>&1; then exit 1; fi
grep -q SM75_MUSE_LONG_QK "$work/bad"
SM75_MUSE_LONG_QK=fp16 SM75_MUSE_SWA_TAIL=1 review 262 0,1 2 >"$work/opt-in"
grep -q SM75_MUSE_LONG_QK=fp16 "$work/opt-in"
grep -q SM75_MUSE_SWA_TAIL=1 "$work/opt-in"
echo 'PASS: Muse print-config and invalid route checks'
