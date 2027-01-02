#!/usr/bin/env bash
set -euo pipefail

main_ref=${MAIN_REF:-origin/main}
dev_ref=${DEV_REF:-HEAD}
version_file=${VERSION_FILE:-VERSION}

if ! git rev-parse --verify "$main_ref^{commit}" >/dev/null 2>&1; then
  echo "Main reference is unavailable: $main_ref" >&2
  exit 1
fi
if ! git rev-parse --verify "$dev_ref^{commit}" >/dev/null 2>&1; then
  echo "Dev reference is unavailable: $dev_ref" >&2
  exit 1
fi

version=$(tr -d '[:space:]' < "$version_file")
if [[ ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+-dev([0-9]+)$ ]]; then
  echo "Development VERSION must use <release>-dev<N>: $version" >&2
  exit 1
fi
actual=${BASH_REMATCH[1]}
expected=$(git rev-list --count "$main_ref..$dev_ref")

if ((10#$actual != expected)); then
  echo "Development VERSION distance mismatch: VERSION=$actual, main..dev=$expected" >&2
  exit 1
fi

echo "Development VERSION distance is consistent: $version ($expected commits ahead of main)."
