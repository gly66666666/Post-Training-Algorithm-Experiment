#!/usr/bin/env bash
set -Eeuo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
for TASK_FILE in scripts/run_cloud_pipeline.py scripts/training_runtime.py scripts/cloud_checks.py requirements.train.cu124.txt; do
  if [[ ! -f "$TASK_ROOT/$TASK_FILE" ]]; then
    printf '[failed] Incomplete project at %s; missing %s\n' "$TASK_ROOT" "$TASK_FILE" >&2
    printf 'Extract the FULL project archive into /hy-tmp and run /hy-tmp/Post-Training-Algorithm-Experiment/start_cloud_cn.sh.\n' >&2
    exit 2
  fi
done
cd "$TASK_ROOT"
TASK_BOOTSTRAP_PYTHON="${BOOTSTRAP_PYTHON:-python}"
exec "$TASK_BOOTSTRAP_PYTHON" -u "$TASK_ROOT/scripts/run_cloud_pipeline.py" "$@"
