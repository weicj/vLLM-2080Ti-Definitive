#!/usr/bin/env bash
set -euo pipefail

root=$(git rev-parse --show-toplevel)
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
cd "$tmp"
git init -q -b dev
git config user.name test
git config user.email test@example.invalid
link=https://github.com/weicj/vLLM-2080Ti-Definitive/tree/dev
printf '0.3.10\n' > VERSION
printf 'Stable: [v0.3.10] | [Dev](%s)\n' "$link" > README.md
printf '[开发版](%s)\n' "$link" > README.zh-CN.md
git add .
git commit -qm base
git update-ref refs/remotes/origin/main HEAD

prepare() {
  python3 -I "$root/tools/update_dev_version.py"
}
verify() {
  bash "$root/tools/validate_dev_version.sh"
  grep -Fq "Dev: [v$(cat VERSION)]($link)" README.md
  grep -Fq "开发版：[v$(cat VERSION)]($link)" README.zh-CN.md
  grep -Fq 'Stable: [v0.3.10]' README.md
  prepare
  git diff --exit-code
}

prepare
git commit -qam initialize
[[ $(cat VERSION) == 0.3.11-dev1 ]]
verify
git commit --allow-empty -qm squash
prepare
git commit -qam sync
[[ $(cat VERSION) == 0.3.11-dev3 ]]
verify

git switch -qc topic
git commit --allow-empty -qm first
git commit --allow-empty -qm second
git switch -q dev
git merge -q --no-ff -m merge topic
git commit --allow-empty -qm another
prepare
git commit -qam sync
[[ $(cat VERSION) == 0.3.11-dev8 ]]
verify

# A release contains all previous dev commits. Start the next line automatically.
git switch -qc release
echo 0.3.11 > VERSION
git commit -qam release
git update-ref refs/remotes/origin/main HEAD
git switch -q dev
prepare
git commit -qam rollover
[[ $(cat VERSION) == 0.3.12-dev1 ]]
verify

# A post-release keeps the same next patch number.
git switch -q release
echo 0.3.11-post2 > VERSION
git commit -qam post
git update-ref refs/remotes/origin/main HEAD
git switch -q dev
verify

printf 'no dev link\n' > README.zh-CN.md
git commit -qam 'broken link'
if prepare; then exit 1; fi
git diff --exit-code
git update-ref refs/remotes/origin/main HEAD
if prepare; then exit 1; fi
git diff --exit-code
