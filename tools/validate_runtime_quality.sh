#!/usr/bin/env bash
set -euo pipefail

base_sha=${BASE_SHA:-}
head_sha=${HEAD_SHA:-HEAD}
base_branch=${BASE_BRANCH:-dev}
pr_body=${PR_BODY:-}
pr_labels=${PR_LABELS:-}
if [[ -n "$base_sha" ]] && git cat-file -e "$base_sha^{commit}" 2>/dev/null && git cat-file -e "$head_sha^{commit}" 2>/dev/null; then
  mapfile -t changed < <(git diff --name-only "$base_sha" "$head_sha")
else
  mapfile -t changed < <(git diff --name-only HEAD^ HEAD)
fi

runtime=0
profile=0
for path in "${changed[@]}"; do
  case "$path" in
    profiles/*)
      runtime=1
      profile=1
      ;;
    vllm/*|csrc/*|docker/sm75/*|launcher.sh|build.sh|\
    tools/profile_request.py|tools/validate_profiles.sh|tools/benchmark_*)
      runtime=1
      ;;
  esac
done

if ((runtime == 0)); then
  echo "No runtime or Profile change. Quality evidence gate is not applicable."
  exit 0
fi

required=(
  '### Quality validation'
  '### Evidence'
  'Base commit or image'
  'Candidate commit or image'
  'Hardware and topology'
  'Commands'
  'Results'
)
for marker in "${required[@]}"; do
  if ! grep -Fqi -- "$marker" <<<"$pr_body"; then
    echo "PR body is missing required quality evidence field: $marker" >&2
    exit 1
  fi
done

checks=(
  'Correctness or regression tests passed'
  'Target hardware smoke test passed'
  'Baseline and candidate use the same environment'
  'Capacity and memory behavior were checked'
  'Performance results include repeated runs'
)
for check in "${checks[@]}"; do
  if ! grep -Eiq -- '- \[[xX]\].*'"$check" <<<"$pr_body"; then
    echo "Runtime quality checklist item is not checked: $check" >&2
    exit 1
  fi
done

if ((profile == 1)); then
  profile_models=$(printf '%s\n' "${changed[@]}" | awk -F/ '$1 == "profiles" && $2 != "templates" && NF >= 3 {print $2}' | sort -u)
  for model in $profile_models; do
    if ! printf '%s\n' "${changed[@]}" | grep -Fxq "profiles/$model/README.md" || \
       ! printf '%s\n' "${changed[@]}" | grep -Fxq "profiles/$model/README.zh-CN.md"; then
      echo "Profile changes must update both language README files for $model." >&2
      exit 1
    fi
  done
fi

if [[ "$base_branch" == "main" ]] && ! grep -Eq '(^|,)runtime-validated(,|$)' <<<"$pr_labels"; then
  echo "Runtime changes targeting main require the runtime-validated label." >&2
  exit 1
fi

echo "Runtime quality evidence fields and promotion checks passed. Hardware evidence remains subject to maintainer review."
