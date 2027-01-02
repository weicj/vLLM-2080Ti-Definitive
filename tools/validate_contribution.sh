#!/usr/bin/env bash
set -euo pipefail

base_sha=${BASE_SHA:-}
head_sha=${HEAD_SHA:-HEAD}
if [[ -n "$base_sha" ]] && git cat-file -e "$base_sha^{commit}" 2>/dev/null && git cat-file -e "$head_sha^{commit}" 2>/dev/null; then
  mapfile -t changed < <(git diff --name-only "$base_sha" "$head_sha")
else
  mapfile -t changed < <(git diff --name-only HEAD^ HEAD)
fi

if ((${#changed[@]} == 0)); then
  echo "No changed files detected."
  exit 0
fi

for path in "${changed[@]}"; do
  case "$path" in
    .cache/*|.gpu_probe/*|.venv/*|build/*|build-logs/*|dist/*|logs/*|run-logs/*|triton-cache/*|*.log|*.pid|*.safetensors|*.bin|*.pt|*.pth|*.ckpt|*.gguf)
      echo "Repository artifact must not be committed: $path" >&2
      exit 1
      ;;
  esac
done

if [[ -n "$base_sha" ]] && git cat-file -e "$base_sha^{commit}" 2>/dev/null; then
  git diff --check "$base_sha" "$head_sha"
else
  git diff --check HEAD^ HEAD
fi

for path in "${changed[@]}"; do
  case "$path" in
    *.sh) bash -n "$path" ;;
    *.py) python3 -m py_compile "$path" ;;
  esac
done

if printf '%s\n' "${changed[@]}" | grep -q '^profiles/'; then
  bash tools/validate_profiles.sh
  if [[ -x tests/standalone_tests/launcher_profile_schema.sh ]]; then
    bash tests/standalone_tests/launcher_profile_schema.sh
  fi
fi

echo "Contribution checks passed."
