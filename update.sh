#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_RELEASE_FILE=${PROJECT_RELEASE_FILE:-"$ROOT/PROJECT_RELEASE.env"}
# shellcheck source=/dev/null
source "$PROJECT_RELEASE_FILE"

REMOTE_REPO=${REMOTE_REPO:-https://github.com/weicj/vLLM-2080Ti-Definitive.git}
REMOTE_RELEASE_API=${REMOTE_RELEASE_API:-https://api.github.com/repos/weicj/vLLM-2080Ti-Definitive/releases?per_page=100}
UPDATE_CHANNEL=${UPDATE_CHANNEL:-stable}
UPDATE_DEV_REF=${UPDATE_DEV_REF:-0.3.x}
REMOTE_DEV_VERSION_URL=${REMOTE_DEV_VERSION_URL:-https://raw.githubusercontent.com/weicj/vLLM-2080Ti-Definitive/${UPDATE_DEV_REF}/VERSION}
REMOTE_DEV_COMMIT_API=${REMOTE_DEV_COMMIT_API:-https://api.github.com/repos/weicj/vLLM-2080Ti-Definitive/commits?sha=${UPDATE_DEV_REF}&per_page=8}
REMOTE_DEV_BRANCH_URL=${REMOTE_DEV_BRANCH_URL:-${REMOTE_REPO%.git}/tree/${UPDATE_DEV_REF}}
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

latest_remote_dev() {
  python3 - "$UPDATE_DEV_REF" "$REMOTE_DEV_VERSION_URL" "$REMOTE_DEV_COMMIT_API" "$REMOTE_DEV_BRANCH_URL" <<'PY'
import json
import sys
import urllib.request

branch, version_url, commit_api, branch_url = sys.argv[1:]


def fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "vllm-2080ti-update"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.read().decode("utf-8", "replace")


try:
    version = fetch(version_url).strip().splitlines()[0].strip()
except (OSError, ValueError, IndexError) as exc:
    raise SystemExit(f"Cannot check development branch: {exc}") from exc
if not version:
    raise SystemExit("Cannot check development branch: VERSION is empty")

notes = [f"Branch: {branch}"]
try:
    payload = json.loads(fetch(commit_api))
except (OSError, ValueError):
    payload = None
items = [item for item in payload if isinstance(item, dict)] if isinstance(payload, list) else (
    [payload] if isinstance(payload, dict) else []
)
if items:
    latest = items[0]
    commit = latest.get("commit") if isinstance(latest.get("commit"), dict) else {}
    author = commit.get("author") if isinstance(commit.get("author"), dict) else {}
    sha = str(latest.get("sha") or "")
    date = str(author.get("date") or "")
    if sha or date:
        notes.append(f"Latest commit: {sha[:12]}{' · ' + date if date else ''}".rstrip())
    subjects = []
    for item in items[:8]:
        item_commit = item.get("commit") if isinstance(item.get("commit"), dict) else {}
        message = str(item_commit.get("message") or "").strip()
        if not message:
            continue
        short = str(item.get("sha") or "")[:7]
        subjects.append(f"- {short} {message.splitlines()[0]}".strip())
    if subjects:
        notes.append("Recent commits:")
        notes.extend(subjects)

print(
    json.dumps(
        {
            "version": version,
            "name": f"{branch} development build",
            "notes": "\n".join(notes),
            "url": branch_url,
            "ref": branch,
        },
        ensure_ascii=False,
    )
)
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
  local version=$1 channel=${2:-stable} tmpdir archive_path strip_root
  local archive_url
  tmpdir=$(mktemp -d)
  trap "rm -rf -- $(printf '%q' "$tmpdir")" EXIT
  archive_path="$tmpdir/src.tar.gz"
  strip_root="$tmpdir/source"
  mkdir -p "$strip_root"
  if [[ "$channel" == "dev" ]]; then
    archive_url="${REMOTE_REPO%.git}/archive/refs/heads/${UPDATE_DEV_REF}.tar.gz"
  else
    archive_url="${REMOTE_REPO%.git}/archive/refs/tags/v${version}.tar.gz"
  fi

  if command -v curl >/dev/null 2>&1; then
    curl -L --fail --max-time "$UPDATE_DOWNLOAD_TIMEOUT_SECONDS" -o "$archive_path" "$archive_url"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$archive_path" --timeout="$UPDATE_DOWNLOAD_TIMEOUT_SECONDS" "$archive_url"
  else
    echo "Neither curl nor wget was found." >&2
    return 1
  fi
  tar -xzf "$archive_path" -C "$strip_root" --strip-components=1
  if [[ "$channel" == "dev" ]]; then
    if [[ ! -f "$strip_root/VERSION" || "$(tr -d '[:space:]' <"$strip_root/VERSION")" != "$version" || ! -f "$strip_root/build.sh" ]]; then
      echo "Development archive contents do not match v$version from branch $UPDATE_DEV_REF." >&2
      return 1
    fi
  elif [[ ! -f "$strip_root/VERSION" || "$(tr -d '[:space:]' <"$strip_root/VERSION")" != "$version" || ! -f "$strip_root/build.sh" ]]; then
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

  # Drop patches the new release removed so they cannot be replayed on a
  # newer upstream image.
  while IFS= read -r -d '' path; do
    [[ -f "$strip_root/${path#"$ROOT"/}" ]] || rm -- "$path"
  done < <(find "$ROOT/docker/sm75" -type f -name '*.patch' -print0)
)

main() {
  local arg channel="$UPDATE_CHANNEL"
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
      --channel)
        if (($# == 0)); then
          echo "--channel requires stable or dev." >&2
          return 2
        fi
        channel=$1
        shift
        ;;
      --stable)
        channel=stable
        ;;
      --dev)
        channel=dev
        ;;
      --help|-h)
        cat <<'EOF'
Usage: ./update.sh [--channel stable|dev] [--check] [--json] [--yes] [--build|--no-build]

  --channel CH  Update channel: stable (default, latest official release) or
                dev (repository mainline branch, default 0.3.x; override with
                UPDATE_DEV_REF).
  --stable      Shorthand for --channel stable.
  --dev         Shorthand for --channel dev.
  --check       Report local/remote version and Git status without updating.
  --json        With --check, print a machine-readable JSON object.
  --yes, -y     Accept update/build prompts (also ASSUME_YES=1).
  --build       Build after updating; with no update, rebuild the current tree.
  --no-build    Update source files only.
EOF
        return 0
        ;;
      *)
        echo "Unknown update.sh option: $arg" >&2
        return 2
        ;;
      esac
  done
  case "$channel" in
    stable|dev) ;;
    *)
      echo "Unknown update channel: $channel (expected stable or dev)." >&2
      return 2
      ;;
  esac

  echo "$PROJECT_NAME v$FORK_RELEASE update helper"
  local local_version remote_version before after
  local mode="archive" branch="" commit="" upstream="" dirty=0 git_behind=0 available=0 can_update=1
  local remote_name=""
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
      remote_name="${upstream%%/*}"
      git_behind=$(git -C "$ROOT" rev-list --count "HEAD..@{upstream}" 2>/dev/null || echo 0)
    fi
    if [[ -z "$remote_name" ]]; then
      if git -C "$ROOT" remote get-url origin >/dev/null 2>&1; then
        remote_name="origin"
      else
        remote_name=$(git -C "$ROOT" remote 2>/dev/null | head -n 1 || true)
      fi
    fi
    if [[ -z "$remote_name" || "$dirty" == 1 ]]; then
      can_update=0
    fi
  fi
  if [[ "$channel" == "dev" ]]; then
    if remote_payload=$(latest_remote_dev 2>&1); then
      remote_version=$(release_field "$remote_payload" version)
      release_name=$(release_field "$remote_payload" name)
      release_notes=$(release_field "$remote_payload" notes)
      release_url=$(release_field "$remote_payload" url)
    else
      remote_error=$remote_payload
      remote_version=""
    fi
  else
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
  if [[ -n "$remote_version" ]] && is_remote_newer "$local_version" "$remote_version"; then
    available=1
  elif [[ "$mode" == "git" && "$channel" == "dev" && "${git_behind:-0}" =~ ^[0-9]+$ ]] && (( git_behind > 0 )); then
    available=1
  fi

  report_check() {
    if [[ "$JSON_OUTPUT" == 1 ]]; then
      python3 - "$mode" "$local_version" "$remote_version" "$available" "$can_update" \
        "$branch" "$commit" "$dirty" "$upstream" "$git_behind" "$remote_error" "$ROOT" \
        "$PROJECT_NAME" "$release_name" "$release_notes" "$release_url" "$channel" \
        "$UPDATE_DEV_REF" "$remote_name" <<'PY'
import json
import sys

(mode, local_version, remote_version, available, can_update, branch, commit,
 dirty, upstream, git_behind, error, root, project, release_name, release_notes,
 release_url, channel, dev_ref, remote_name) = sys.argv[1:]
print(json.dumps({
    "mode": mode,
    "channel": channel,
    "dev_ref": dev_ref if channel == "dev" else "",
    "project": project,
    "root": root,
    "local_version": local_version,
    "remote_version": remote_version,
    "available": available == "1",
    "can_update": can_update == "1",
    "branch": branch,
    "commit": commit,
    "dirty": dirty == "1",
    "remote": remote_name,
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
    if [[ "$channel" == "dev" ]]; then
      echo "Channel:        dev ($UPDATE_DEV_REF)"
    else
      echo "Channel:        stable"
    fi
    echo "Local version:  ${local_version:-unknown}"
    echo "Remote version: ${remote_version:-unavailable}"
    if [[ "$mode" == "git" ]]; then
      echo "Git branch:     ${branch:-detached}"
      echo "Git commit:     ${commit:-unknown}"
      echo "Git remote:     ${remote_name:-none}"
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
      elif [[ "$mode" == "git" && -z "$remote_name" ]]; then
        echo "Update blocked: this checkout needs a git remote."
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
    if [[ -n "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ]]; then
      echo "Commit or stash tracked changes before updating this checkout." >&2
      return 1
    fi
    if [[ -z "$remote_name" ]]; then
      echo "This checkout needs a git remote for ./update.sh." >&2
      return 1
    fi
    if [[ -n "$remote_error" ]]; then
      echo "$remote_error" >&2
      return 1
    fi
    if [[ -z "$remote_version" ]]; then
      if [[ "$channel" == "dev" ]]; then
        echo "No development version is available on branch $UPDATE_DEV_REF."
      else
        echo "No stable 0.3.x release is available."
      fi
      return 0
    fi
    if [[ "$available" != 1 ]]; then
      echo "Already up to date."
      if [[ "${UPDATE_BUILD:-}" == 1 ]]; then
        exec bash "$ROOT/build.sh"
      fi
      return 0
    fi
    before=$(git -C "$ROOT" rev-parse HEAD)
    if [[ "$channel" == "dev" ]]; then
      echo "New development version available: v$remote_version ($UPDATE_DEV_REF)"
      [[ "$(prompt_yes_no_timeout "Update checkout to development branch $UPDATE_DEV_REF? [Y/n]:" "$UPDATE_PROMPT_TIMEOUT_SECONDS" y)" != n ]] || return 0
      git -C "$ROOT" fetch "$remote_name" "$UPDATE_DEV_REF"
      if git -C "$ROOT" show-ref --verify --quiet "refs/heads/$UPDATE_DEV_REF"; then
        git -C "$ROOT" checkout "$UPDATE_DEV_REF"
        git -C "$ROOT" merge --ff-only FETCH_HEAD
      else
        git -C "$ROOT" checkout -b "$UPDATE_DEV_REF" FETCH_HEAD
      fi
    else
      echo "New stable release available: v$remote_version"
      [[ "$(prompt_yes_no_timeout "Switch to stable release v$remote_version? [Y/n]:" "$UPDATE_PROMPT_TIMEOUT_SECONDS" y)" != n ]] || return 0
      git -C "$ROOT" fetch --tags "$remote_name"
      if ! git -C "$ROOT" rev-parse -q --verify "refs/tags/v$remote_version" >/dev/null; then
        echo "Cannot find release tag v$remote_version on remote $remote_name." >&2
        return 1
      fi
      git -C "$ROOT" -c advice.detachedHead=false checkout "v$remote_version"
    fi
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
  if [[ "$channel" == "dev" ]]; then
    echo "Channel:        dev ($UPDATE_DEV_REF)"
  else
    echo "Channel:        stable"
  fi

  if [[ -z "$remote_version" ]]; then
    if [[ "$channel" == "dev" ]]; then
      echo "No development version is available on branch $UPDATE_DEV_REF."
    else
      echo "No stable 0.3.x release is available."
    fi
    return 0
  fi

  if ! is_remote_newer "$local_version" "$remote_version"; then
    echo "Already up to date."
    if [[ "${UPDATE_BUILD:-}" == 1 ]]; then
      exec bash "$ROOT/build.sh"
    fi
    return 0
  fi

  if [[ "$channel" == "dev" ]]; then
    echo "New development version available: v$remote_version ($UPDATE_DEV_REF)"
    [[ "$(prompt_yes_no_timeout "Update to development branch $UPDATE_DEV_REF? [Y/n]:" "$UPDATE_PROMPT_TIMEOUT_SECONDS" y)" != n ]] || return 0
    echo "Updating from development archive $UPDATE_DEV_REF..."
    download_archive "$remote_version" dev
  else
    echo "New release available: v$remote_version"
    [[ "$(prompt_yes_no_timeout "Update now? [Y/n]:" "$UPDATE_PROMPT_TIMEOUT_SECONDS" y)" != n ]] || return 0
    echo "Updating from release archive v$remote_version..."
    download_archive "$remote_version" stable
  fi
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
