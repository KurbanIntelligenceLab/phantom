#!/usr/bin/env bash
# E1 replica row: readouts of the attacker's replica (see the .py docstring).
set -euo pipefail
source experiments/pr_env.sh
python experiments/replica_readouts.py
