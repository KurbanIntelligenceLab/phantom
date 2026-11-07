#!/usr/bin/env bash
# Merge readout shards of several jobs (experiments/merge_readouts.py).
set -euo pipefail
source experiments/pr_env.sh
python experiments/merge_readouts.py
