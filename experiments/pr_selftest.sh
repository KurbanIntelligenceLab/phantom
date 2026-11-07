#!/usr/bin/env bash
# The full phantom test suite on a compute node, including the tests that load detector weights
# (official-detector equivalence, RAFT known answer, gradient paths). One CSV row per test -> $OUT.
set -euo pipefail
source experiments/pr_env.sh
export PHANTOM_MODEL_TESTS=1 PHANTOM_TEST_DEVICE="${PHANTOM_TEST_DEVICE:-cpu}"
echo "EXP=pr_selftest phantom=$(python -c 'import phantom; print(phantom.__version__)') device=$PHANTOM_TEST_DEVICE host=$(hostname)"
python -m phantom.tests.run_tests --csv "$OUT"
