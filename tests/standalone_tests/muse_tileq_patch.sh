#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
patch_file="$ROOT/docker/sm75/patches/muse/flashinfer-fp8-verify-tile-q.patch"
dockerfile="$ROOT/docker/sm75/Dockerfile"

assert_contains() {
  local file=$1 needle=$2
  grep -Fq -- "$needle" "$file" || {
    printf '%s: missing %q\n' "$file" "$needle" >&2
    return 1
  }
}

[[ -f "$patch_file" ]] || {
  printf 'missing %s\n' "$patch_file" >&2
  exit 1
}

assert_contains "$patch_file" 'flashinfer/data/include/flashinfer/attention/scheduler.cuh'
assert_contains "$patch_file" 'inline uint32_t MuseTileQ('
assert_contains "$patch_file" 'packed_qo_len > 64 && packed_qo_len <= 128 && head_dim == 128 &&'
assert_contains "$patch_file" '(head_dim_qk == 0 || head_dim_qk == 128) && kv_dtype_bytes == 1'
assert_contains "$patch_file" 'return 64;'
assert_contains "$patch_file" 'return FA2DetermineCtaTileQ(packed_qo_len, head_dim, head_dim_qk, kv_dtype_bytes);'
assert_contains "$patch_file" 'lepoulet1/VLLM-SM75-lepoulet'
assert_contains "$patch_file" '7851c990bcb4c087ba85b056b4084b5dc32e12e7'
assert_contains "$patch_file" 'Apache-2.0'
assert_contains "$patch_file" 'flashinfer/data/csrc/batch_prefill.cu'
assert_contains "$patch_file" 'flashinfer/data/csrc/batch_prefill_paged.cu'

[[ $(grep -Fc -- 'cta_tile_q = MuseTileQ(' "$patch_file") -eq 3 ]] || {
  printf '%s: expected three MuseTileQ planner call sites\n' "$patch_file" >&2
  exit 1
}
[[ $(grep -Fc -- 'scheduler_muse_tileq_v1.cuh' "$patch_file") -eq 2 ]] || {
  printf '%s: expected versioned scheduler include in both FA2 host sources\n' "$patch_file" >&2
  exit 1
}

assert_contains "$dockerfile" 'patches/muse/flashinfer-fp8-verify-tile-q.patch'
assert_contains "$dockerfile" 'cp "$site/flashinfer/data/include/flashinfer/attention/scheduler.cuh"'
assert_contains "$dockerfile" 'scheduler_muse_tileq_v1.cuh'
assert_contains "$dockerfile" 'grep -q '\''MuseTileQ'\'''
assert_contains "$dockerfile" '7851c990bcb4c087ba85b056b4084b5dc32e12e7'

printf 'muse_tileq_patch: ok\n'
