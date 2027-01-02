#!/usr/bin/env bash
set -euo pipefail

base_sha=${BASE_SHA:-}
head_sha=${HEAD_SHA:-HEAD}
base_branch=${BASE_BRANCH:-}
pr_author=${PR_AUTHOR:-}
maintainer_logins=${MAINTAINER_LOGINS:-weicj}
if [[ -n "$base_sha" ]] && git cat-file -e "$base_sha^{commit}" 2>/dev/null && git cat-file -e "$head_sha^{commit}" 2>/dev/null; then
  mapfile -t changed < <(git diff --name-only "$base_sha" "$head_sha")
else
  mapfile -t changed < <(git diff --name-only HEAD^ HEAD)
fi

if ((${#changed[@]} == 0)); then
  echo "No changed files detected."
  exit 0
fi

if [[ "$base_branch" == "main" ]]; then
  maintainer=0
  IFS=',' read -r -a allowed_maintainers <<< "$maintainer_logins"
  for login in "${allowed_maintainers[@]}"; do
    if [[ "$pr_author" == "$login" ]]; then
      maintainer=1
      break
    fi
  done
  if ((maintainer == 0)); then
    echo "Ordinary contributor pull requests must target dev. Only a configured maintainer may target main." >&2
    exit 1
  fi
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

if printf '%s\n' "${changed[@]}" | grep -Eq '^(build\.sh|launcher\.sh|tools/runtime_image\.py|tools/launcher_console_data\.py|tools/launcher_console\.py|tests/standalone_tests/test_runtime_image_fingerprint\.py)$'; then
  python3 tests/standalone_tests/test_runtime_image_fingerprint.py
fi

echo "Contribution checks passed."
