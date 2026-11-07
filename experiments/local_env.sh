# Environment for anything run on the LOCAL machine (light tests, glue scripts):
# `source experiments/local_env.sh` from the project root. Every temp file and cache goes under
# .tmp/ on the project volume (excluded from `sync push`), never onto the system disk; model
# hubs are offline, so nothing is downloaded locally. Model-dependent tests run on the cluster
# (job pr_selftest), not here.
export PYTHONPATH="$PWD/src:$PWD/third_party/vidaudit:${PYTHONPATH:-}"
export TMPDIR="$PWD/.tmp/tmp"
export XDG_CACHE_HOME="$PWD/.tmp/cache"
export MPLCONFIGDIR="$PWD/.tmp/cache/matplotlib"
export HF_HOME="$PWD/.tmp/cache/huggingface"
export TORCH_HOME="$PWD/.tmp/cache/torch"
export HF_HUB_OFFLINE=1
export PYTHONNOUSERSITE=1      # never import from ~/.local: only the project env
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
