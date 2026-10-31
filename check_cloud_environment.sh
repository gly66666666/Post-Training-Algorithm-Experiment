#!/usr/bin/env bash
# Offline capability check only. Never installs packages or downloads model weights.
set -Eeuo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$TASK_ROOT"
TASK_BOOTSTRAP="${BOOTSTRAP_PYTHON:-python}"
if ! command -v "$TASK_BOOTSTRAP" >/dev/null 2>&1; then TASK_BOOTSTRAP=python3; fi
exec "$TASK_BOOTSTRAP" -u scripts/environment_reuse.py "$@"
