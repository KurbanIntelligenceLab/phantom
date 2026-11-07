#!/usr/bin/env bash
# MV-MobileNet stage 2: one model per dataset and fold, feature rows of that fold (see the .py docstring).
set -euo pipefail
source experiments/pr_env.sh
python experiments/mvmobile_train.py
