#!/usr/bin/env bash
# X15: accumulation vs sampling at matched proposals (experiments/pr_accum.py).
set -euo pipefail
source experiments/pr_env.sh
python experiments/pr_accum.py
