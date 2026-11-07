#!/usr/bin/env bash
# Build the matched Pair1 clip manifest (mp4 + MV .npy). Single task. Sees $DATA_DIR, $OUT.
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD/third_party/vidaudit:${PYTHONPATH:-}"
python experiments/build_manifest.py
