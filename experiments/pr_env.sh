# Shared environment for every pr_* job script: `source experiments/pr_env.sh`.
# Puts the harness and the vendored libraries on PYTHONPATH, points model caches at the
# shared data directory, and puts a portable static ffmpeg on PATH.
export PYTHONPATH="$PWD/src:$PWD/third_party/vidaudit:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$DATA_DIR/hf_cache}"
export TORCH_HOME="${TORCH_HOME:-$DATA_DIR/torch_cache}"
export HF_HUB_DISABLE_TELEMETRY=1
mkdir -p "$HF_HOME" "$TORCH_HOME"
source experiments/_ffmpeg_setup.sh
