#!/usr/bin/env bash
# Thumbnails of the clips behind the score slices (experiments/pr_thumbs.py).
set -euo pipefail
source experiments/pr_env.sh
python experiments/pr_thumbs.py
