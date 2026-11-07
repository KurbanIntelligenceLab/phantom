#!/usr/bin/env bash
# X6 (mechanism II): score dispersion and flip rate under random realizable perturbations, PIPE.
set -euo pipefail
source experiments/pr_env.sh
python experiments/pr_dispersion.py
