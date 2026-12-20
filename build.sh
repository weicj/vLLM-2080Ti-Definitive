#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"

PROJECT_RELEASE_FILE=${PROJECT_RELEASE_FILE:-"$ROOT/PROJECT_RELEASE.env"}
# shellcheck source=/dev/null
source "$PROJECT_RELEASE_FILE"

BUILD_NEMO=0
BUILD_MUSE=0
if [[ "${1:-}" == "--with-nemochonk" ]]; then
  BUILD_NEMO=1
  shift
elif [[ "${1:-}" == "--with-muse" ]]; then
  BUILD_MUSE=1
  shift
fi
if (( $# != 0 )); then
  echo "Usage: $0 [--with-nemochonk|--with-muse]" >&2
  exit 2
fi

LOG_DIR=${BUILD_LOG_DIR:-"$ROOT/build-logs"}
mkdir -p "$LOG_DIR"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG_FILE="$LOG_DIR/build-$STAMP.log"
exec > >(tee -a "$LOG_FILE") 2>&1

fail() {
  echo "BUILD FAILED: $*" >&2
  echo "Log: $LOG_FILE" >&2
  exit 1
}

# shellcheck source=tools/docker_runtime.sh
source "$ROOT/tools/docker_runtime.sh"
# The SM75 Dockerfiles use RUN --mount for patch and source stages.
export DOCKER_BUILDKIT=${DOCKER_BUILDKIT:-1}

command -v "$VLLM_DOCKER_COMMAND" >/dev/null || fail "Docker is required for the container build."
"$VLLM_DOCKER_COMMAND" info >/dev/null || fail "Docker daemon is unavailable."
if (( BUILD_NEMO )); then
  dockerfile="$ROOT/docker/sm75/Dockerfile.nemo"
  base_override=${VLLM_NEMO_DOCKER_BASE_IMAGE:-}
  docker_base=${base_override:-$NEMO_DOCKER_BASE_IMAGE}
  upstream_version=${VLLM_NEMO_DOCKER_VLLM_VERSION:-$NEMO_DOCKER_VLLM_VERSION}
  fork_image=${VLLM_NEMO_DOCKER_IMAGE:-$NEMO_DOCKER_IMAGE}
elif (( BUILD_MUSE )); then
  dockerfile="$ROOT/docker/sm75/Dockerfile"
  base_override=${VLLM_MUSE_DOCKER_BASE_IMAGE:-${VLLM_DOCKER_BASE_IMAGE:-}}
  docker_base=${VLLM_MUSE_DOCKER_BASE_IMAGE:-${VLLM_DOCKER_BASE_IMAGE:-$DOCKER_BASE_IMAGE}}
  upstream_version=${VLLM_MUSE_DOCKER_VLLM_VERSION:-$MUSE_DOCKER_VLLM_VERSION}
  fork_image=${VLLM_MUSE_DOCKER_IMAGE:-$MUSE_DOCKER_IMAGE}
else
  dockerfile="$ROOT/docker/sm75/Dockerfile"
  base_override=${VLLM_DOCKER_BASE_IMAGE:-}
  docker_base=${base_override:-$DOCKER_BASE_IMAGE}
  upstream_version=$DOCKER_VLLM_VERSION
  fork_image=${VLLM_DOCKER_IMAGE:-vllm-2080ti:${FORK_RELEASE}-vllm${DOCKER_VLLM_VERSION}}
fi
if [[ -n "${VLLM_DOCKER_MIRROR:-}" ]]; then
  [[ -z "$base_override" ]] || fail "Set either VLLM_DOCKER_MIRROR or a base image override for this target."
  [[ "$VLLM_DOCKER_MIRROR" =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*(:[0-9]+)?$ ]] ||
    fail "VLLM_DOCKER_MIRROR must be a registry hostname with an optional port."
  docker_base="$VLLM_DOCKER_MIRROR/vllm/vllm-openai@${docker_base##*@}"
  "$VLLM_DOCKER_COMMAND" pull --platform linux/amd64 "$docker_base" ||
    fail "Could not pull the official image digest from $VLLM_DOCKER_MIRROR."
fi
build_target=default
(( BUILD_NEMO )) && build_target=nemochonk
(( BUILD_MUSE )) && build_target=muse
printf '%s\n' "$PROJECT_NAME v$FORK_RELEASE" "Build target: $build_target" "Official base: $docker_base" "Runtime image: $fork_image"
docker_context=$(mktemp -d)
trap 'rm -rf -- "$docker_context"' EXIT
mkdir -p "$docker_context/docker" "$docker_context/tools"
cp -a docker/sm75 "$docker_context/docker/"
cp -a tools/flashqla_sm75_patches "$docker_context/tools/"
cp LICENSE "$docker_context/"
stage_args=()
(( BUILD_MUSE )) && stage_args+=(--target muse-runtime)
"$VLLM_DOCKER_COMMAND" build \
  "${stage_args[@]}" --platform linux/amd64 --file "$dockerfile" \
  --build-arg "BASE_IMAGE=$docker_base" --build-arg "UPSTREAM_VERSION=$upstream_version" \
  --build-arg "FORK_RELEASE=$FORK_RELEASE" --build-arg "MAX_JOBS=${MAX_JOBS:-2}" \
  --tag "$fork_image" "$docker_context" || fail "Container build failed."
printf '%s\n' "Build complete. Start with ./launcher.sh"
