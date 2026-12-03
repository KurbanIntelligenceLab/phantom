#!/usr/bin/env bash
# Rebuild every number and the plotted figures of the paper from the per-clip results in results/ and
# results_csv/merged/ (figures that show video frames need the benchmark clips, which are not redistributed).
# CPU only, a few minutes on a laptop. Messages of each step go to logs/reproduce.log.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
mkdir -p logs
LOG=logs/reproduce.log
: > "$LOG"
run() { "$PY" "$@" >> "$LOG" 2>&1 || { echo "failed: $*  (see $LOG)"; exit 1; }; }

echo "[1/4] per-detector summaries -> results_csv/"
for c in main strict adv; do run analysis/pr_x1.py "$c"; done
run analysis/pr_spearhead.py
run analysis/threat_model.py
for s in clean x5 x6 x8 x10 x3 x4 x14 strata lottery; do run analysis/pr_stats.py "$s"; done
echo "[2/4] every value of the paper -> paper/results.tex"
run analysis/pr_fill.py
echo "[3/4] figures -> paper/fig/"
for f in real_figs spear_figs threat_figs law_forest; do run "paper/figsrc/$f.py"; done
echo "[4/4] headline numbers"
"$PY" scripts/headline.py
