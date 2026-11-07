#!/usr/bin/env bash
# CLIP features over canonical AIGVDBench clips (E7 deep leg). NSHARDS must equal --count.
# Sees $TASK_ID, $OUT, $DATA_DIR from slurmboard.
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD/third_party/vidaudit:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$DATA_DIR/hf_cache}"
export TORCH_HOME="${TORCH_HOME:-$DATA_DIR/torch_cache}"
export HF_HUB_DISABLE_TELEMETRY=1
mkdir -p "$HF_HOME" "$TORCH_HOME"
python experiments/extract_aigvd_clip.py
