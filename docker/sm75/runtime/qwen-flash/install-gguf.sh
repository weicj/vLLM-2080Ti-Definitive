#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/gguf" && pwd)
site=$1
wheel=$2
patch_dir=${3:?provide the GGUF patch directory}

python3 -m pip install --no-index --no-deps "$wheel"
pkg="$site/vllm_gguf_plugin"
install -m 0644 "$source_dir"/{gguf_flash_next,gguf_qwen4exp_loader}.py "$pkg/"
install -m 0644 "$source_dir"/{gguf_grouped_prefill,gguf_q2_compact,gguf_device_prefill,gguf_turbomind_prefill}.py "$pkg/quantization/"
install -m 0644 "$source_dir/gguf_expert_cache.py" "$pkg/quantization/"
for name in gguf_plugin_core gguf_expert_uva gguf_moe_inactive_routes gguf_grouped_prefill \
            gguf_q8_mmq_tail gguf_expert_staging gguf_compact_q2 gguf_plugin_fp16_prefill \
            gguf_expert_cache; do
  patch --directory="$site" --strip=1 --batch --forward --fuzz=0 < "$patch_dir/$name.patch"
done
