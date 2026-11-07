"""Optional canonical H.264 re-encode, run before extraction.

Motion vectors are bitstream-level, so to standardize them (resolution, GOP,
frame rate, codec) you must re-encode the clip first and read the MVs from the
re-encoded stream. Decode-time pixel resizing does not touch the stored vectors.

This mirrors the reference pipeline's canonical step: a fixed libx264 recipe with
an EXACT rescale, e.g. ``scale=512:512``. That rescale forces the output to the
target width and height and does not preserve aspect ratio (it is the square,
aspect-distorting form the paper uses, not an aspect-preserving fit). The target
resolution is always caller-supplied; nothing here hardcodes 512.

Shells out to the system ``ffmpeg`` (the reference pipeline uses the FFmpeg CLI);
PyAV's bundled library is not a CLI, so ``--reencode`` needs ffmpeg on PATH.
"""
from __future__ import annotations

import shutil
import subprocess


def parse_resolution(s):
    """Parse ``'512x512'`` or ``'512'`` (square) into a ``(width, height)`` tuple.

    Raises ``ValueError`` on non-positive or unparseable input.
    """
    text = str(s).lower().strip().replace("*", "x").replace("×", "x")
    parts = text.split("x") if "x" in text else [text, text]
    if len(parts) != 2:
        raise ValueError(f"resolution must be WxH or a single side, got {s!r}")
    w, h = int(parts[0]), int(parts[1])
    if w < 1 or h < 1:
        raise ValueError(f"resolution must be positive, got {s!r}")
    return (w, h)


def ffmpeg_available() -> bool:
    """True if an ``ffmpeg`` CLI is on PATH."""
    return shutil.which("ffmpeg") is not None


def canonical_cmd(src, dst, resolution=None, crf: int = 23, gop: int = 12,
                  fps: float = 8.0, profile: str = "main"):
    """Build the canonical libx264 re-encode argv.

    Defaults reproduce the reference pipeline (CRF 23, GOP 12, 8 fps, main profile,
    no audio); override any of them for other datasets. ``resolution=(W, H)`` adds an
    exact ``scale=W:H`` (aspect-distorting); ``fps<=0`` keeps the source rate.
    """
    # Argument order mirrors the reference command:
    #   -c:v libx264 -crf 23 -g 12 -profile:v main -r 8 -an -vf scale=W:H
    cmd = ["ffmpeg", "-loglevel", "error", "-nostdin", "-y", "-i", str(src),
           "-c:v", "libx264", "-crf", str(crf), "-g", str(gop),
           "-profile:v", str(profile)]
    if fps and fps > 0:
        cmd += ["-r", str(int(fps)) if float(fps).is_integer() else str(fps)]
    cmd += ["-an"]
    if resolution is not None:
        cmd += ["-vf", f"scale={int(resolution[0])}:{int(resolution[1])}"]
    return cmd + [str(dst)]


def reencode(src, dst, timeout: float = 600.0, **kwargs) -> str:
    """Run the canonical re-encode ``src`` -> ``dst``; return ``dst``.

    ``kwargs`` are forwarded to :func:`canonical_cmd` (resolution, crf, gop, fps,
    profile). Raises ``RuntimeError`` if ffmpeg is missing or the encode fails.
    """
    if not ffmpeg_available():
        raise RuntimeError("ffmpeg not found on PATH; --reencode needs the ffmpeg CLI")
    proc = subprocess.run(canonical_cmd(src, dst, **kwargs),
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, timeout=timeout)
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-4:])
        raise RuntimeError(f"canonical re-encode failed for {src}:\n{tail}")
    return dst
