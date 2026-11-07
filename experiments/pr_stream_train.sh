#!/usr/bin/env bash
# STREAM stage 2: per-fold training (MODEL=stream|stream_mv) + held-out scores (experiments/pr_stream_train.py).
set -euo pipefail
source experiments/pr_env.sh
python experiments/pr_stream_train.py
