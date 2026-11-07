#!/usr/bin/env bash
# Extract 13-d codec-MV features for a SHARD of one source ($SRC, $NSHARDS). Sees
# $DATA_DIR, $TASK_ID, $OUT (exported). NSHARDS must equal the array size.
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD/third_party/vidaudit:${PYTHONPATH:-}"
python experiments/extract_mv_shard.py
