#!/usr/bin/env bash
# Extract 13-d codec-MV (TemporalSpec) features for one source ($ITEM).
# Sees $DATA_DIR, $ITEM, $OUT, $TASK_ID (exported by slurmboard).
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD/third_party/vidaudit:${PYTHONPATH:-}"
python experiments/extract_mv_features.py
