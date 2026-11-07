#!/usr/bin/env bash
# MV-MobileNet stage 1: motion fields with reference directions for every clip (see the .py docstring).
set -euo pipefail
source experiments/pr_env.sh
python experiments/mv_fields.py
