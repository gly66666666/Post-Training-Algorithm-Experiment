#!/usr/bin/env bash
# Default: expanded CMRC + DRCD. Use --pilot for the frozen small-data workflow.
set -Eeuo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
for TASK_FILE in scripts/run_next_session.py scripts/eval_suite.py scripts/observed_entry.py \
  scripts/experiment_telemetry.py scripts/backup_run.py scripts/restore_experiment.py \
  scripts/prepare_next_session.py scripts/report_next_session.py scripts/build_preference_candidates.py \
  scripts/training_runtime.py scripts/data_contracts.py scripts/run_cloud_pipeline.py \
  scripts/01_sft.py scripts/05_dpo.py scripts/06_eval_mini.py scripts/chat_contract.py \
  scripts/common.py scripts/dpo_compat.py scripts/training_setup.py \
  configs/next_session.json configs/eval_answer_review.json requirements.train.cu124.txt requirements.analysis.txt; do
  if [[ ! -f "$TASK_ROOT/$TASK_FILE" ]]; then
    printf '[failed] Incomplete project: %s/%s. Extract the FULL source bundle.\n' "$TASK_ROOT" "$TASK_FILE" >&2
    exit 2
  fi
done
cd "$TASK_ROOT"
TASK_BOOTSTRAP="${BOOTSTRAP_PYTHON:-python}"
if ! command -v "$TASK_BOOTSTRAP" >/dev/null 2>&1; then TASK_BOOTSTRAP=python3; fi
TASK_IMAGE_PYTHON="$("$TASK_BOOTSTRAP" -c 'import sys; print(getattr(sys, "_base_executable", None) or sys.executable)')"
if [[ "${1:-}" == "--pilot" ]]; then
  shift
  exec "$TASK_IMAGE_PYTHON" -u scripts/run_next_session.py "$@"
fi
exec "$TASK_IMAGE_PYTHON" -u scripts/run_reading_session.py "$@"
