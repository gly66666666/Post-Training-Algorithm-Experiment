#!/usr/bin/env bash
set -Eeuo pipefail
SFT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$SFT_ROOT"
exec "${BOOTSTRAP_PYTHON:-python3}" -u scripts/run_sft_study.py "$@"
