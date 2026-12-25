#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_RELEASE_FILE=${PROJECT_RELEASE_FILE:-"$ROOT/PROJECT_RELEASE.env"}
# shellcheck source=/dev/null
source "$PROJECT_RELEASE_FILE"

REMOTE_REPO=${REMOTE_REPO:-https://github.com/weicj/vLLM-2080Ti-Definitive.git}
REMOTE_RELEASE_API=${REMOTE_RELEASE_API:-https://api.github.com/repos/weicj/vLLM-2080Ti-Definitive/releases?per_page=100}
UPDATE_PROMPT_TIMEOUT_SECONDS=${UPDATE_PROMPT_TIMEOUT_SECONDS:-10}
UPDATE_BUILD_PROMPT_TIMEOUT_SECONDS=${UPDATE_BUILD_PROMPT_TIMEOUT_SECONDS:-10}
UPDATE_DOWNLOAD_TIMEOUT_SECONDS=${UPDATE_DOWNLOAD_TIMEOUT_SECONDS:-60}
CHECK_ONLY=${CHECK_ONLY:-0}
JSON_OUTPUT=${JSON_OUTPUT:-0}
UPDATE_BUILD=${UPDATE_BUILD:-}
ASSUME_YES=${ASSUME_YES:-0}

# Runtime state and site-specific profiles survive a release refresh.
PRESERVE_PATHS=(
  ".cache"
  ".venv"
  ".deps"
  "build-logs"
  "run-logs"
  "results"
  "torchinductor-cache"
  "triton-cache"
  ".omx"
  "backups"
  "profiles/local"
)

prompt_yes_no_timeout() {
  local prompt=$1 timeout_seconds=${2:-10} default_answer=${3:-y} answer=""
  if [[ "${ASSUME_YES:-0}" == "1" || "${YES:-0}" == "1" || ! -t 0 ]]; then
    printf '%s\n' "$default_answer"
    return 0
  fi
  printf '%s ' "$prompt" >&2
  if read -r -t "$timeout_seconds" answer; then
    case "$answer" in
      n|N|no|NO) printf 'n\n' ;;
      *) printf '%s\n' "$default_answer" ;;
    esac
  else
    printf '%s\n' "$default_answer"
  fi
}

latest_remote_release() {
  python3 - "$REMOTE_RELEASE_API" <<'PY'
import json
import re
import sys
import urllib.request

try:
    with urllib.request.urlopen(sys.argv[1], timeout=10) as response:
        releases = json.load(response)
except (OSError, ValueError) as exc:
    raise SystemExit(f"Cannot check releases: {exc}") from exc

if isinstance(releases, dict):
    releases = [releases]
versions = []
for release in releases:
    tag = release.get("tag_name", "").strip()
    match = re.fullmatch(r"v0\.3\.(\d+)(?:[.-]post(\d+))?", tag)
    if match and not release.get("draft") and not release.get("prerelease"):
        patch, post = match.groups()
        versions.append(
            (
                int(patch),
                int(post) if post is not None else -1,
                tag[1:],
                release,
            )
        )
if versions:
    _patch, _post, version, release = max(versions, key=lambda item: (item[0], item[1]))
    print(
        json.dumps(
            {
                "version": version,
                "name": str(release.get("name") or ""),
                "notes": str(release.get("body") or ""),
                "url": str(release.get("html_url") or ""),
            },
            ensure_ascii=False,
        )
    )
else:
    print("{}")
PY
}

release_field() {
  python3 - "$1" "$2" <<'PY'
import json
import sys

try:
    payload = json.loads(sys.argv[1])
except ValueError:
    payload = {}
if not isinstance(payload, dict):
    payload = {}
print(str(payload.get(sys.argv[2], "") or ""))
PY
}

read_local_version() {
  tr -d '[:space:]' < "$ROOT/VERSION"
}

is_remote_newer() {
  local local_version=$1 remote_version=$2
  if [[ "${local_version%.dev*}" == "$remote_version" && "$local_version" == *.dev* ]]; then
    return 0
  fi
  local_version=${local_version/-post/.post}
  remote_version=${remote_version/-post/.post}
  [[ -n "$remote_version" && "$remote_version" != "$local_version" ]] || return 1
  [[ "$(printf '%s\n%s\n' "$local_version" "$remote_version" | sort -V | tail -n 1)" == "$remote_version" ]]
}

download_archive() (
  local version=$1 tmpdir archive_path strip_root
  tmpdir=$(mktemp -d)
  trap "rm -rf -- $(printf '%q' "$tmpdir")" EXIT
  archive_path="$tmpdir/src.tar.gz"
  strip_root="$tmpdir/source"
  mkdir -p "$strip_root"

  if command -v curl >/dev/null 2>&1; then
    curl -L --fail --max-time "$UPDATE_DOWNLOAD_TIMEOUT_SECONDS" \
      -o "$archive_path" "${REMOTE_REPO%.git}/archive/refs/tags/v${version}.tar.gz"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$archive_path" --timeout="$UPDATE_DOWNLOAD_TIMEOUT_SECONDS" \
      "${REMOTE_REPO%.git}/archive/refs/tags/v${version}.tar.gz"
  else
    echo "Neither curl nor wget was found." >&2
    return 1
  fi
  tar -xzf "$archive_path" -C "$strip_root" --strip-components=1
  if [[ ! -f "$strip_root/VERSION" || "$(tr -d '[:space:]' <"$strip_root/VERSION")" != "$version" || ! -f "$strip_root/build.sh" ]]; then
    echo "Release archive contents do not match v$version." >&2
    return 1
  fi

  local path
  # Overlay release files. Keep local checkpoints and runtime state in place,
  # including large caches and environments.
  for path in "${PRESERVE_PATHS[@]}"; do
    rm -rf -- "$strip_root/$path"
  done
  cp -a "$strip_root"/. "$ROOT"/

  # The image build applies every patch in this directory. Drop patches the
  # new release removed so they cannot be replayed on a newer upstream image.
  for path in "$ROOT"/docker/sm75/patches/*.patch; do
    [[ -f "$path" ]] || continue
    [[ -f "$strip_root/${path#"$ROOT"/}" ]] || rm -- "$path"
  done
)

main() {
  local arg
  while (($#)); do
    arg=$1
    shift
    case "$arg" in
      --check)
        CHECK_ONLY=1
        ;;
      --json)
        JSON_OUTPUT=1
        ;;
      --yes|-y)
        ASSUME_YES=1
        ;;
      --build)
        UPDATE_BUILD=1
        ;;
      --no-build)
        UPDATE_BUILD=0
        ;;
      --help|-h)
        cat <<'EOF'
Usage: ./update.sh [--check] [--json] [--yes] [--build|--no-build]

  --check      Report local/remote version and Git status without updating.
  --json       With --check, print a machine-readable JSON object.
  --yes, -y    Accept update/build prompts (also ASSUME_YES=1).
  --build      Build after updating; with no update, rebuild the current tree.
  --no-build   Update source files only.
EOF
        return 0
        ;;
      *)
        echo "Unknown update.sh option: $arg" >&2
        return 2
        ;;
    esac
  done

  echo "$PROJECT_NAME v$FORK_RELEASE update helper"
  local local_version remote_version before after
  local mode="archive" branch="" commit="" upstream="" dirty=0 git_behind=0 available=0 can_update=1
  local remote_error="" checked_local="" remote_payload=""
  local release_name="" release_notes="" release_url=""
  local_version=$(read_local_version)
  if [[ -e "$ROOT/.git" ]]; then
    mode="git"
    branch=$(git -C "$ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || true)
    commit=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || true)
    upstream=$(git -C "$ROOT" rev-parse --abbrev-ref '@{upstream}' 2>/dev/null || true)
    if [[ -n "$(git -C "$ROOT" status --porcelain --untracked-files=no 2>/dev/null)" ]]; then
      dirty=1
    fi
    if [[ -n "$upstream" ]]; then
      git_behind=$(git -C "$ROOT" rev-list --count "HEAD..@{upstream}" 2>/dev/null || echo 0)
    fi
    if [[ -z "$upstream" ]]; then
      can_update=0
    elif [[ "$dirty" == 1 ]]; then
      can_update=0
    fi
    if [[ "${git_behind:-0}" =~ ^[0-9]+$ ]] && (( git_behind > 0 )); then
      available=1
    fi
  fi
  if [[ "$mode" == "archive" || "$CHECK_ONLY" == 1 ]]; then
    if remote_payload=$(latest_remote_release 2>&1); then
      remote_version=$(release_field "$remote_payload" version)
      release_name=$(release_field "$remote_payload" name)
      release_notes=$(release_field "$remote_payload" notes)
      release_url=$(release_field "$remote_payload" url)
    else
      remote_error=$remote_payload
      remote_version=""
    fi
  fi
  if [[ "$mode" == "archive" ]]; then
    if [[ -n "$remote_version" ]] && is_remote_newer "$local_version" "$remote_version"; then
      available=1
    fi
  elif [[ "$CHECK_ONLY" == 1 && -n "$remote_version" ]] && is_remote_newer "$local_version" "$remote_version"; then
    available=1
  fi

  report_check() {
    if [[ "$JSON_OUTPUT" == 1 ]]; then
      python3 - "$mode" "$local_version" "$remote_version" "$available" "$can_update" \
        "$branch" "$commit" "$dirty" "$upstream" "$git_behind" "$remote_error" "$ROOT" \
        "$PROJECT_NAME" "$release_name" "$release_notes" "$release_url" <<'PY'
import json
import sys

(mode, local_version, remote_version, available, can_update, branch, commit,
 dirty, upstream, git_behind, error, root, project, release_name, release_notes,
 release_url) = sys.argv[1:]
print(json.dumps({
    "mode": mode,
    "project": project,
    "root": root,
    "local_version": local_version,
    "remote_version": remote_version,
    "available": available == "1",
    "can_update": can_update == "1",
    "branch": branch,
    "commit": commit,
    "dirty": dirty == "1",
    "upstream": upstream,
    "git_behind": int(git_behind or 0),
    "error": error,
    "release_name": release_name,
    "release_notes": release_notes,
    "release_url": release_url,
}, ensure_ascii=False))
PY
      return 0
    fi
    echo "Mode:           $mode"
    echo "Local version:  ${local_version:-unknown}"
    echo "Remote version: ${remote_version:-unavailable}"
    if [[ "$mode" == "git" ]]; then
      echo "Git branch:     ${branch:-detached}"
      echo "Git commit:     ${commit:-unknown}"
      echo "Git upstream:   ${upstream:-none}"
      echo "Git dirty:      $([[ "$dirty" == 1 ]] && echo yes || echo no)"
      echo "Git behind:     ${git_behind:-0}"
    fi
    if [[ -n "$remote_error" ]]; then
      echo "Check error:    $remote_error"
    fi
    if [[ -n "$release_name" ]]; then
      echo "Release name:   $release_name"
    fi
    if [[ -n "$release_url" ]]; then
      echo "Release URL:    $release_url"
    fi
    if [[ "$available" == 1 ]]; then
      echo "Status:         update available"
      if [[ -n "$release_notes" ]]; then
        echo "Release notes:"
        printf '%s\n' "$release_notes"
      fi
    else
      echo "Status:         already up to date"
    fi
    if [[ "$can_update" != 1 ]]; then
      if [[ "$mode" == "git" && "$dirty" == 1 ]]; then
        echo "Update blocked: commit or stash tracked changes first."
      elif [[ "$mode" == "git" && -z "$upstream" ]]; then
        echo "Update blocked: this checkout needs a tracking branch."
      fi
    fi
  }

  if [[ "$CHECK_ONLY" == "1" ]]; then
    report_check
    if [[ -n "$remote_error" ]]; then
      return 1
    fi
    return 0
  fi

  if [[ -e "$ROOT/.git" ]]; then
    if ! git -C "$ROOT" rev-parse --abbrev-ref '@{upstream}' >/dev/null 2>&1; then
      echo "This checkout needs a tracking branch for ./update.sh." >&2
      return 1
    fi
    if [[ -n "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ]]; then
      echo "Commit or stash tracked changes before updating this checkout." >&2
      return 1
    fi
    before=$(git -C "$ROOT" rev-parse HEAD)
    [[ "$(prompt_yes_no_timeout "Update from the tracking branch? [Y/n]:" "$UPDATE_PROMPT_TIMEOUT_SECONDS" y)" != n ]] || return 0
    git -C "$ROOT" pull --ff-only
    after=$(git -C "$ROOT" rev-parse HEAD)
    if [[ "$before" == "$after" && "${UPDATE_BUILD:-}" != 1 ]]; then
      echo "Already up to date."
      return 0
    fi
    local do_build=0
    case "${UPDATE_BUILD:-}" in
      1|y|yes|true) do_build=1 ;;
      0|n|no|false) do_build=0 ;;
      *)
        if [[ "$(prompt_yes_no_timeout "Build now? [Y/n]:" "$UPDATE_BUILD_PROMPT_TIMEOUT_SECONDS" y)" != n ]]; then
          do_build=1
        fi
        ;;
    esac
    if [[ "$do_build" == 1 ]]; then
      exec bash "$ROOT/build.sh"
    fi
    return 0
  fi
  if [[ -n "$remote_error" ]]; then
    echo "$remote_error" >&2
    return 1
  fi
  echo "Local version:  ${local_version:-unknown}"
  echo "Remote version: ${remote_version:-unavailable}"

  if [[ -z "$remote_version" ]]; then
    echo "No stable 0.3.x release is available."
    return 0
  fi

  if ! is_remote_newer "$local_version" "$remote_version"; then
    echo "Already up to date."
    if [[ "${UPDATE_BUILD:-}" == 1 ]]; then
      exec bash "$ROOT/build.sh"
    fi
    return 0
  fi

  echo "New release available: v$remote_version"
  [[ "$(prompt_yes_no_timeout "Update now? [Y/n]:" "$UPDATE_PROMPT_TIMEOUT_SECONDS" y)" != n ]] || return 0
  echo "Updating from release archive v$remote_version..."
  download_archive "$remote_version"
  echo "Update complete. Current version: $(read_local_version)"

  local do_build=0
  case "${UPDATE_BUILD:-}" in
    1|y|yes|true) do_build=1 ;;
    0|n|no|false) do_build=0 ;;
    *)
      if [[ "$(prompt_yes_no_timeout "Build now? [Y/n]:" "$UPDATE_BUILD_PROMPT_TIMEOUT_SECONDS" y)" != n ]]; then
        do_build=1
      fi
      ;;
  esac
  if [[ "$do_build" == 1 ]]; then
    exec bash "$ROOT/build.sh"
  fi
}

main "$@"
