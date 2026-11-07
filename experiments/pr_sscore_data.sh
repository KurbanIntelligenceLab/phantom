#!/usr/bin/env bash
# Training data for learned MV-CNN surrogates (experiments/pr_sscore_data.py).
set -euo pipefail
source experiments/pr_env.sh
python experiments/pr_sscore_data.py
