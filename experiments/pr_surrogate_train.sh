#!/usr/bin/env bash
set -euo pipefail
source experiments/pr_env.sh
python experiments/pr_surrogate_train.py
