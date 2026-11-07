#!/usr/bin/env bash
# Re-extract 13-d codec-MV features from canonical clips. Sees $DATA_DIR,$TASK_ID,$OUT;
# reads $MANIFEST,$NSHARDS from the job command. PyAV bundles its own ffmpeg libs.
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD/third_party/mv-extractor:$PWD/third_party/vidaudit:${PYTHONPATH:-}"
python experiments/extract_mv_canonical.py
