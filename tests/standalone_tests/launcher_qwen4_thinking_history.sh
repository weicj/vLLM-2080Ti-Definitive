#!/usr/bin/env bash
# Verify the launcher and instance presets without weights, Docker or a GPU.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
mkdir "$tmp/model" "$tmp/draft" "$tmp/bin"
echo '{"model_type":"qwen4_moe","architectures":["Qwen4MoeForConditionalGeneration"],"max_position_embeddings":1048576}' >"$tmp/model/config.json"
echo '{"model_type":"qwen3","architectures":["DFlash2DraftModel"]}' >"$tmp/draft/config.json"
printf '#!/bin/sh\necho 7.5\necho 7.5\n' >"$tmp/bin/nvidia-smi"
chmod +x "$tmp/bin/nvidia-smi"
launch() {
  env -i PATH="$tmp/bin:$PATH" HOME="$tmp" LOG_DIR="$tmp/logs" \
    LAUNCHER_INSTANCE_PRESET_DIR="$tmp/presets" bash "$root/launcher.sh" "$@"
}
route=(--model-dir "$tmp/model" --speculative-model "$tmp/draft" --gpu-devices 0,1
  --profile qwen4-35b-a3b/int4_w4a16/2x16G/tp2/dflash2-fp8kv-1x420K-text-image.env)
launch "${route[@]}" --print-config >"$tmp/config"
grep -q 'history=native' "$tmp/config"
launch "${route[@]}" --qwen4-thinking-history adaptive --save-instance-preset history
launch --instance-preset history --print-config >"$tmp/config"
grep -q 'history=adaptive' "$tmp/config"
for policy in native off last adaptive; do
  launch --instance-preset history --set "QWEN4_THINKING_HISTORY=$policy" \
    --set 'DEFAULT_CHAT_TEMPLATE_KWARGS={"enable_thinking":true}' --print-config >"$tmp/config"
  grep -q "Reasoning default:.*thinking on.*history=$policy" "$tmp/config"
done
if launch "${route[@]}" --qwen4-thinking-history invalid --print-config >"$tmp/config" 2>&1; then
  echo "Invalid history policy unexpectedly accepted" >&2
  exit 1
fi
grep -q 'QWEN4_THINKING_HISTORY must be' "$tmp/config"
echo launcher_qwen4_thinking_history_ok
