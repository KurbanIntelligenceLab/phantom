#!/usr/bin/env bash
# Fig. 2 (bottom) on real data: 2-D slices of the realized score (experiments/pr_landscape.py).
set -euo pipefail
source experiments/pr_env.sh
python experiments/pr_landscape.py
