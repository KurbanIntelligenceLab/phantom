#!/usr/bin/env bash
# Qualitative figures: render clean / first-order / zeroth-order versions (experiments/pr_render.py).
set -euo pipefail
source experiments/pr_env.sh
python experiments/pr_render.py
