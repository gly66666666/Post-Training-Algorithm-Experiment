#!/usr/bin/env bash
# Default expanded CMRC + DRCD workflow. Use --pilot for the historical mini pipeline.
set -Eeuo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ "${1:-}" != "--pilot" ]]; then
  exec bash "$TASK_ROOT/start_reading_cloud.sh" "$@"
fi
shift
if [[ ! -f "$TASK_ROOT/scripts/run_cloud.sh" ]]; then
  printf '[failed] Full project not found next to this launcher: %s\n' "$TASK_ROOT" >&2
  printf 'Extract the complete archive into /hy-tmp, then run its project/start_cloud_cn.sh.\n' >&2
  exit 2
fi
TASK_PYTHON="${BOOTSTRAP_PYTHON:-python}"
if ! command -v "$TASK_PYTHON" >/dev/null 2>&1; then
  if [[ -z "${BOOTSTRAP_PYTHON:-}" ]] && command -v python3 >/dev/null 2>&1; then
    TASK_PYTHON=python3
  else
    printf '[failed] Bootstrap Python not found: %s\n' "$TASK_PYTHON" >&2
    exit 2
  fi
fi
# Use the image Python even if the destination venv was already activated.
BOOTSTRAP_PYTHON="$("$TASK_PYTHON" -c 'import sys; print(getattr(sys, "_base_executable", None) or sys.executable)')"
export BOOTSTRAP_PYTHON
exec bash "$TASK_ROOT/scripts/run_cloud.sh" --setup --with-dpo "$@"
