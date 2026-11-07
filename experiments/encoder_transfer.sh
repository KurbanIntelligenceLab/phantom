#!/usr/bin/env bash
# Review R1-W2: re-score stored canonical-setting evasions under the 30 encoder settings (see the .py docstring).
set -euo pipefail
source experiments/pr_env.sh
python experiments/encoder_transfer.py
