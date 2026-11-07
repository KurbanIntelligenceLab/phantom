"""The canonical H.264 stage S of the compressed-domain pipelines, on VidAudit's own code.

Contract
--------
* ``encode(clip_u8, path)`` writes the canonical bitstream of a uint8 clip ``[T, H, W, 3]`` with
  the official VidAudit recipe (``vidaudit.data.canonical.CANONICAL``, control C1: libx264,
  CRF 23, preset medium, yuv420p, closed GOP of 16 without scene cuts). The raw RGB frames are
  piped in at ``fps`` (default ``config.FPS``), which the recipe keeps; two additions make the
  stage a deterministic function of its input: raw-frame input (no source container) and
  single-threaded x264 (``config.X264_THREADS``), so the same clip always yields the same bytes
  (tests/test_codec.py). Fields of the recipe can be overridden per call (e.g. the CRF sweep):
  ``encode(clip, path, crf=28)``; ``merange`` sets x264's motion-search range (radius sweep);
  ``x264_extra`` appends x264 options (the encoder-coupling study, pr_footprint).
* ``motion_field(clip_u8)`` -> int64 ``[T, H/16, W/16, 5]``: the macroblock motion field of the
  canonical bitstream, parsed as the official TemporalSpec detector parses it (PyAV
  ``export_mvs``; 16 x 16 vectors binned by source position, first vector wins; channels SOURCE,
  DST_X, DST_Y, SRC_X, SRC_Y). Intra-coded frames and blocks without a 16 x 16 vector are zeros.
  ``parse_motion`` is that parse vectorized, bit-identical to the official per-vector loop
  (tests/test_codec.py) and about 3x faster; every codec query runs it.
* ``roundtrip(clip_u8)`` -> uint8 ``[T, H, W, 3]``: the decoded canonical bitstream, i.e. the
  near-identity stage D . E.
"""
from __future__ import annotations

import dataclasses
import functools
import os
import shutil
import subprocess
import tempfile
import time
from typing import Optional

import numpy as np

from phantom import config


@functools.lru_cache(maxsize=1)
def ffmpeg_exe() -> str:
    """A working ffmpeg with libx264: the portable static imageio-ffmpeg build, else PATH."""
    candidates = []
    try:
        import imageio_ffmpeg
        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    candidates.append("ffmpeg")
    for exe in candidates:
        try:
            r = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True,
                               timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if r.returncode == 0 and "libx264" in r.stdout:
            return exe
    raise RuntimeError("no ffmpeg with libx264 available")


def recipe(**overrides):
    """The official canonical recipe, with optional field overrides (unknown fields raise)."""
    from vidaudit.data.canonical import CANONICAL
    return dataclasses.replace(CANONICAL, **overrides)


def encode_cmd(path: str, height: int, width: int, fps: float = config.FPS,
               merange: Optional[int] = None, x264_extra: str = "", **overrides) -> list:
    """ffmpeg argv: raw RGB frames at `fps` on stdin -> the official canonical encode of `path`."""
    from vidaudit.data.canonical import ffmpeg_cmd
    official = ffmpeg_cmd("pipe:0", str(path), recipe(**overrides))
    if official[3:5] != ["-i", "pipe:0"] or official[-1] != str(path) or "-x264-params" not in official:
        raise RuntimeError(f"unexpected vidaudit ffmpeg_cmd layout: {official}")
    if merange is not None:
        i = official.index("-x264-params") + 1
        official[i] += f":merange={int(merange)}"
    if x264_extra:                                   # e.g. "bframes=0:no-mbtree=1" (encoder-coupling study)
        i = official.index("-x264-params") + 1
        official[i] += f":{x264_extra}"
    raw_input = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                 "-r", str(fps)]
    return ([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y"] + raw_input
            + official[3:-1] + ["-threads", str(config.X264_THREADS), official[-1]])


def encode(clip_u8: np.ndarray, path: str, fps: float = config.FPS, merange: Optional[int] = None,
           via_file: bool = False, **overrides) -> str:
    """Write the canonical H.264 encoding of a uint8 ``[T, H, W, 3]`` clip at `fps` to `path`
    (raw frames piped to ffmpeg, or read from a temporary file with ``via_file``: same bitstream)."""
    clip_u8 = np.ascontiguousarray(clip_u8)
    if clip_u8.dtype != np.uint8 or clip_u8.ndim != 4 or clip_u8.shape[-1] != 3:
        raise ValueError(f"expected uint8 [T, H, W, 3]; got {clip_u8.dtype} {clip_u8.shape}")
    t, h, w, _ = clip_u8.shape
    if h % 2 or w % 2:
        raise ValueError("yuv420p needs even frame dimensions")
    cmd = encode_cmd(path, h, w, fps, merange, **overrides)
    if not via_file:
        try:
            r = subprocess.run(cmd, input=clip_u8.tobytes(), capture_output=True, timeout=600)
            if r.returncode == 0 and os.path.exists(path) and os.path.getsize(path) > 0:
                return path
        except subprocess.TimeoutExpired:               # a stalled pipe: fall back to the file below
            pass
    # Rarely, ffmpeg receives only part of the piped frames (the first 4 KiB, "packet size 4096 <
    # expected frame_size", or nothing at all and exits 0 with no video; seen on cluster nodes,
    # 2026-10-03). Fall back to the same raw bytes read from a file: identical input, identical
    # bitstream (tests/test_codec.py). Callers that decode check the frame count (motion_field,
    # roundtrip) and re-encode with via_file=True.
    raw = f"{path}.rgb"
    clip_u8.tofile(raw)
    try:
        r = subprocess.run([raw if a == "pipe:0" else a for a in cmd], capture_output=True, timeout=600)
    finally:
        if os.path.exists(raw):
            os.remove(raw)
    if r.returncode == 0 and os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    err = r.stderr.decode(errors="replace")
    dump = os.path.join(os.environ.get("TMPDIR", tempfile.gettempdir()), f"failed_encode_{os.getpid()}.npy")
    try:
        np.save(dump, clip_u8)
    except OSError:
        dump = "(not saved)"
    raise RuntimeError(f"encode failed from pipe and file ({r.returncode}) on clip {clip_u8.shape} min {int(clip_u8.min())} "
                       f"max {int(clip_u8.max())}, saved to {dump}; cmd: {' '.join(cmd)}\n"
                       f"stderr head: {err[:1200]}\nstderr tail: {err[-600:]}")


def _tmpdir():
    return tempfile.TemporaryDirectory(prefix="phantom_", dir=os.environ.get("TMPDIR"))


class EncodeError(RuntimeError):
    """The encode of a clip yielded no usable bitstream, through the pipe and through a file. Rare and
    input-specific (2026-10-03); attacks score such a query as not evading (attacks.Target)."""


def save_failure(clip_u8: np.ndarray, path: Optional[str], cmd: list, tag: str) -> str:
    """Keep a failing input for diagnosis on the shared storage: the clip, the bitstream and ffmpeg's
    log at -loglevel info. Returns the directory ("" when DATA_DIR is unset)."""
    if not os.environ.get("DATA_DIR"):
        return ""
    d = os.path.join(config.data_dir(), "phantom", "debug", f"{tag}_{os.getpid()}_{int(time.time() * 1000)}")
    try:
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "clip.npy"), clip_u8)
        if path and os.path.exists(path):
            shutil.copy(path, os.path.join(d, os.path.basename(path)))
        raw = os.path.join(d, "clip.rgb")
        clip_u8.tofile(raw)
        out = os.path.join(d, "rerun" + os.path.splitext(path or "x.mp4")[1])
        verbose = [("info" if a == "error" and i and cmd[i - 1] == "-loglevel" else a) for i, a in enumerate(cmd)]
        verbose = [raw if a == "pipe:0" else (out if a == path else a) for a in verbose]
        r = subprocess.run(verbose, capture_output=True, timeout=600)
        with open(os.path.join(d, "ffmpeg.log"), "w") as f:
            f.write(f"cmd: {' '.join(verbose)}\nrc: {r.returncode}\n\n{r.stderr.decode(errors='replace')}")
        os.remove(raw)
    except Exception as e:                                            # diagnosis must never mask the error
        return f"{d} (incomplete: {type(e).__name__})"
    return d


@functools.lru_cache(maxsize=1)
def _official_parser():
    from vidaudit.detectors.temporalspec import TemporalSpec
    return TemporalSpec(mb=config.MB)


def parse_motion(path: str, mb: int = config.MB) -> np.ndarray:
    """vidaudit's ``TemporalSpec._extract_mv``, vectorized: ``[T, H_mb, W_mb, 5]`` int64."""
    import av
    from av.codec.context import Flags2
    fields = ("source", "dst_x", "dst_y", "src_x", "src_y")
    grids, dims = [], None
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.flags2 |= Flags2.export_mvs
        for frame in container.decode(stream):
            if dims is None:
                dims = ((frame.height - 1) // mb + 1, (frame.width - 1) // mb + 1)
            grid = np.zeros(dims + (5,), dtype=np.int64)
            try:
                mvs = frame.side_data.get("MOTION_VECTORS")
            except Exception:
                mvs = None
            if mvs is not None:
                r = mvs.to_ndarray()
                r = r[(r["w"] == mb) & (r["h"] == mb)]
                x, y = r["src_x"].astype(np.int64) // mb, r["src_y"].astype(np.int64) // mb
                keep = (x >= 0) & (x < dims[1]) & (y >= 0) & (y < dims[0])
                r, x, y = r[keep], x[keep], y[keep]
                _, first = np.unique(y * dims[1] + x, return_index=True)
                grid[y[first], x[first]] = np.stack([r[k][first].astype(np.int64) for k in fields], 1)
            grids.append(grid)
    if not grids:
        raise RuntimeError(f"no frames decoded: {path}")
    return np.stack(grids)


def motion_field(clip_u8: np.ndarray, **overrides) -> np.ndarray:
    """Encode canonically and parse the 16 x 16 macroblock motion field: int64 ``[T, G, G, 5]``.
    A bitstream with the wrong number of frames (a truncated pipe) is re-encoded from a file; if that
    fails too, the input is saved (save_failure) and EncodeError is raised."""
    err = None
    with _tmpdir() as d:
        path = os.path.join(d, "c.mp4")
        for via_file in (False, True):
            try:
                mv = parse_motion(encode(clip_u8, path, via_file=via_file, **overrides))
            except (IndexError, RuntimeError, ValueError, OSError) as e:
                err = e
                continue
            if len(mv) == len(clip_u8):
                return mv
            err = RuntimeError(f"motion field has {len(mv)} frames for a {len(clip_u8)}-frame clip")
        t, h, w, _ = clip_u8.shape
        where = save_failure(clip_u8, path, encode_cmd(path, h, w, **overrides), "motion_field")
    raise EncodeError(f"no usable bitstream ({type(err).__name__}: {err}); saved to {where or '-'}") from err


def roundtrip(clip_u8: np.ndarray, **overrides) -> np.ndarray:
    """Encode canonically and decode back to uint8 ``[T, H, W, 3]`` (the near-identity stage).
    A bitstream with the wrong number of frames (a truncated pipe) is re-encoded from a file."""
    import av
    err = None
    with _tmpdir() as d:
        path = os.path.join(d, "c.mp4")
        for via_file in (False, True):
            try:
                encode(clip_u8, path, via_file=via_file, **overrides)
                with av.open(path) as container:
                    frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
                out = np.stack(frames) if frames else None
            except (IndexError, RuntimeError, ValueError, OSError) as e:
                err, out = e, None
            if out is not None and out.shape == clip_u8.shape:
                return out
            err = err or RuntimeError(f"round trip changed the shape {clip_u8.shape} -> "
                                      f"{None if out is None else out.shape}")
        t, h, w, _ = clip_u8.shape
        where = save_failure(clip_u8, path, encode_cmd(path, h, w, **overrides), "roundtrip")
    raise EncodeError(f"no usable bitstream ({type(err).__name__}: {err}); saved to {where or '-'}") from err


__all__ = ["ffmpeg_exe", "recipe", "encode_cmd", "encode", "parse_motion", "motion_field", "roundtrip", "EncodeError",
           "save_failure"]
