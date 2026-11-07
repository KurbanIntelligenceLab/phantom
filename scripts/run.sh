#!/usr/bin/env bash
# Run one task of one run from configs/runs.tsv on this machine:  bash scripts/run.sh <run> [task]
# Each run lists its task count and the resources one task needs (GPUs, CPUs, memory, time). To run a whole run,
# submit tasks 0..tasks-1 with your scheduler, e.g. a Slurm array that calls this script with $SLURM_ARRAY_TASK_ID.
# DATA_DIR must point to the folder that holds the benchmarks and the trained models (see README, Data).
set -euo pipefail
cd "$(dirname "$0")/.."
RUN="${1:?usage: bash scripts/run.sh <run> [task]}"
LINE="$(awk -F'\t' -v r="$RUN" 'NR > 1 && $1 == r' configs/runs.tsv)"
[ -n "$LINE" ] || { echo "no run named $RUN in configs/runs.tsv" >&2; exit 1; }
EXT="$(printf '%s' "$LINE" | cut -f7)"
CMD="$(printf '%s' "$LINE" | cut -f8-)"
export TASK_ID="${2:-0}"
export DATA_DIR="${DATA_DIR:?set DATA_DIR to your data folder}"
export OUT="results/$RUN/sh_$(printf '%04d' "$TASK_ID").$EXT"
export PYTHONPATH="$PWD/src:$PWD/third_party/vidaudit:$PWD/third_party/mv-extractor:${PYTHONPATH:-}"
mkdir -p "results/$RUN" logs
echo "run=$RUN task=$TASK_ID out=$OUT"
eval "$CMD"
