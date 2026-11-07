#!/usr/bin/env bash
# STREAM-MV's motion vectors of a clip and its Square evasion, for a figure (experiments/stream_mv_field.py).
set -euo pipefail
source experiments/pr_env.sh
python experiments/stream_mv_field.py
