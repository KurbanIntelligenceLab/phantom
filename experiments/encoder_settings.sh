#!/usr/bin/env bash
# E1/E3 of the USENIX plan: detectors under encoder settings outside the canonical stage (see the .py docstring).
set -euo pipefail
source experiments/pr_env.sh
python experiments/encoder_settings.py
