# Shared: put a WORKING ffmpeg on PATH. Source this from any ffmpeg-using job script.
# The conda ffmpeg links libsystemd/pulseaudio and needs glibc >= 2.32, which cluster
# lacks (`GLIBC_2.32 not found`), so it runs on cluster but dies on cluster. imageio-ffmpeg
# ships a static, portable binary (with libx264) that runs on any node. Prefer it; fall
# back to conda ffmpeg only if it actually runs.
_ff_static=$(python -c 'import imageio_ffmpeg,sys; sys.stdout.write(imageio_ffmpeg.get_ffmpeg_exe())' 2>/dev/null || true)
if [ -n "${_ff_static:-}" ] && "$_ff_static" -version >/dev/null 2>&1; then
  _ffdir="${TMPDIR:-/tmp}/ffbin_$$"
  mkdir -p "$_ffdir"
  ln -sf "$_ff_static" "$_ffdir/ffmpeg"
  export PATH="$_ffdir:$PATH"
fi
if ! ffmpeg -version >/dev/null 2>&1; then
  echo "FATAL: no working ffmpeg on this node (conda ffmpeg glibc-incompatible; imageio-ffmpeg fallback unavailable)"
  exit 1
fi
echo "ffmpeg in use: $(command -v ffmpeg) ($(ffmpeg -version 2>/dev/null | head -1))"
