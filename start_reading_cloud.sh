#!/usr/bin/env bash
# Full CMRC + DRCD session; one environment, SFT + DPO controls + evaluation + backup.
set -Eeuo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$TASK_ROOT"
for TASK_FILE in scripts/run_reading_session.py scripts/prepare_reading_zh.py scripts/reading_checks.py scripts/report_reading_session.py configs/reading_session.json data/reading_zh_hans_v2/manifest.json requirements.reading.txt; do
  if [[ ! -f "$TASK_FILE" ]]; then printf '[failed] Missing %s; extract the complete reading source ZIP.\n' "$TASK_FILE" >&2; exit 2; fi
done
TASK_BOOTSTRAP="${BOOTSTRAP_PYTHON:-python}"
if ! command -v "$TASK_BOOTSTRAP" >/dev/null 2>&1; then TASK_BOOTSTRAP=python3; fi
TASK_IMAGE_PYTHON="$("$TASK_BOOTSTRAP" -c 'import sys; print(getattr(sys, "_base_executable", None) or sys.executable)')"
exec "$TASK_IMAGE_PYTHON" -u scripts/run_reading_session.py "$@"
