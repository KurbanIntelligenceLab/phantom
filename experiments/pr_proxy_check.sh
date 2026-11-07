#!/usr/bin/env bash
# Proxy sign/scale sanity check against the codec motion field (experiments/pr_proxy_check.py).
set -euo pipefail
source experiments/pr_env.sh
python experiments/pr_proxy_check.py
