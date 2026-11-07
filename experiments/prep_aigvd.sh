#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD/third_party/mv-extractor:$PWD/third_party/vidaudit:${PYTHONPATH:-}"
source experiments/_ffmpeg_setup.sh
python experiments/prep_aigvd.py
