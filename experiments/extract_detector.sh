#!/usr/bin/env bash
# Extract a VidAudit detector's features over a manifest shard.
# DETECTOR, NSHARDS, KIND, WEIGHTS, MANIFEST come from the job --command env; the job
# also sees $TASK_ID, $OUT. NSHARDS MUST equal the array size (rows[TASK_ID::NSHARDS]).
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD/third_party/vidaudit:${PYTHONPATH:-}"
# Persist model backbones on shared storage so a re-run reuses them and (if the compute
# node has no outbound internet) they can be pre-staged from a node that does.
export HF_HOME="${HF_HOME:-$DATA_DIR/hf_cache}"
export TORCH_HOME="${TORCH_HOME:-$DATA_DIR/torch_cache}"
export HF_HUB_DISABLE_TELEMETRY=1
mkdir -p "$HF_HOME" "$TORCH_HOME"
python experiments/extract_detector.py
