#!/usr/bin/env bash
# Reuses a capability-checked environment; quality failures preserve evidence.
set -Eeuo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$TASK_ROOT"
for TASK_FILE in scripts/run_quality_session.py scripts/quality_contracts.py scripts/diagnose_reading.py scripts/preflight_quality.py scripts/environment_reuse.py scripts/check_training_environment.py configs/quality_session.json; do
  if [[ ! -f "$TASK_FILE" ]]; then printf '[failed] Missing %s; extract the complete quality source bundle.\n' "$TASK_FILE" >&2; exit 3; fi
done
TASK_BOOTSTRAP="${BOOTSTRAP_PYTHON:-python}"
if ! command -v "$TASK_BOOTSTRAP" >/dev/null 2>&1; then TASK_BOOTSTRAP=python3; fi
TASK_IMAGE_PYTHON="$("$TASK_BOOTSTRAP" -c 'import sys; print(sys.executable)')"
set +e
"$TASK_IMAGE_PYTHON" -u scripts/run_quality_session.py "$@"
TASK_CODE=$?
case "$TASK_CODE" in
  0) printf '\n[done] Checks or requested stages finished. Inspect session-state.json and backup receipt.\n';;
  2) printf '\n[quality-failed] Later stages skipped. Evidence and backups preserved; do not repeat unchanged training.\n';;
  3) printf '\n[runtime-failed] Inspect runs/*/*.log and session-state.json. Same command can resume complete checkpoints.\n';;
  4) printf '\n[backup-incomplete] Preserve the server files. Inspect backup-receipt.json; do not delete training outputs.\n';;
  *) printf '\n[failed] Exit %s. Preserve outputs and inspect the last log.\n' "$TASK_CODE";;
esac
printf '[notice] This script does not stop billing or shut down the rented instance.\n'
exit "$TASK_CODE"
