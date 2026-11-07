#!/usr/bin/env bash
# Train the learned end-to-end MV-CNN surrogate (experiments/pr_sscore_train.py).
set -euo pipefail
source experiments/pr_env.sh
python experiments/pr_sscore_train.py
