#!/usr/bin/env bash
# P1 canonical re-encode of a manifest shard. Sees $DATA_DIR, $TASK_ID, $OUT; reads
# $MANIFEST, $NSHARDS from the job --command. Needs the ffmpeg CLI (env add ffmpeg).
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD/third_party/mv-extractor:$PWD/third_party/vidaudit:${PYTHONPATH:-}"
source experiments/_ffmpeg_setup.sh   # working (static) ffmpeg on PATH; glibc-safe on cluster
python experiments/canonicalize.py
