#!/usr/bin/env bash
set -euo pipefail
exec python3 -I "$(dirname -- "${BASH_SOURCE[0]}")/update_dev_version.py" --check
