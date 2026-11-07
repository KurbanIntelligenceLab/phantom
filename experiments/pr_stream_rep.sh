#!/usr/bin/env bash
# STREAM stage 1: bitstream representations of every clip (experiments/pr_stream_rep.py).
set -euo pipefail
source experiments/pr_env.sh
python experiments/pr_stream_rep.py
