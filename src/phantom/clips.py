"""Canonical clip I/O.

Contract
--------
* A clip is a uint8 array ``[T, H, W, 3]`` (RGB) holding T frames sampled at ``config.FPS`` from
  the start of the video. Every pipeline consumes exactly this array, so a threshold calibrated
  on clean clips stays valid for adversarial ones.
* Attacks work on float tensors ``[T, 3, H, W]`` in [0, 1]; ``realize`` maps them back to the
  8-bit grid (round to nearest). Nothing is ever scored without being realized first.
* Resampling keeps every s-th decoded frame from the first, s = ``stride(fps_src)`` =
  round(fps_src / FPS) (at least 1): exactly FPS for sources at integer multiples of it (all of
  GenVidBench and every AIGVDBench generator), evenly spaced at fps_src / s otherwise (AIGVDBench
  reals: 29.97 / 4 = 7.49 fps). Even spacing matters more than the exact rate: nearest-timestamp
  sampling of a 29.97 fps source alternates 4- and 3-frame gaps, a periodic motion modulation
  that only real clips would carry. A clip with fewer than (T - 1) * s + 1 frames is too short;
  ``load_clip`` then raises ``ClipTooShort`` instead of padding, because repeated frames would
  read as zero motion (a generator-correlated artifact).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from phantom import config


class ClipTooShort(ValueError):
    """The video does not cover T frames at the target frame rate."""


def probe(path: str) -> Dict[str, float]:
    """Container metadata without decoding: frame count, frame rate, duration and size."""
    import av
    with av.open(str(path)) as container:
        s = container.streams.video[0]
        rate = float(s.average_rate) if s.average_rate else float("nan")
        if s.duration is not None and s.time_base is not None:
            duration = float(s.duration * s.time_base)
        elif container.duration:
            duration = container.duration / 1e6
        else:
            duration = float("nan")
        return {
            "n_frames": int(s.frames or 0),
            "fps": rate,
            "duration": duration,
            "width": int(s.codec_context.width),
            "height": int(s.codec_context.height),
        }


def stride(fps_src: float, fps: int = config.FPS) -> int:
    """Source frames between consecutive clip frames: round(fps_src / fps), at least 1."""
    return max(1, int(round(fps_src / fps)))


def frames_at_fps(n_frames: int, fps_src: float, t: int = config.T, fps: int = config.FPS) -> bool:
    """Whether a video of `n_frames` at `fps_src` holds `t` frames spaced `stride(fps_src)` apart."""
    if not (n_frames > 0 and fps_src > 0):
        return False
    return n_frames >= (t - 1) * stride(fps_src, fps) + 1


def load_clip(path: str, t: int = config.T, fps: int = config.FPS,
              size: int = config.SIZE) -> np.ndarray:
    """Decode `t` frames at `fps` from the start of the video -> uint8 ``[t, size, size, 3]``."""
    import av
    frames = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if not stream.average_rate:
            raise ClipTooShort(f"{path}: no frame rate")
        s = stride(float(stream.average_rate), fps)
        for i, frame in enumerate(container.decode(stream)):
            if i % s == 0:
                frames.append(frame.to_ndarray(format="rgb24"))
                if len(frames) == t:
                    break
    if len(frames) < t:
        raise ClipTooShort(f"{path}: {len(frames)} of {t} frames at stride {s}")
    out = np.stack(frames)
    if out.shape[1:3] != (size, size):
        import cv2
        out = np.stack([cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA) for f in out])
    return np.ascontiguousarray(out, dtype=np.uint8)


def to_tensor(clip_u8: np.ndarray):
    """uint8 ``[T, H, W, 3]`` -> float32 torch tensor ``[T, 3, H, W]`` in [0, 1]."""
    import torch
    return torch.from_numpy(np.ascontiguousarray(clip_u8)).permute(0, 3, 1, 2).float().div_(255.0)


def realize(x) -> np.ndarray:
    """Round a float clip (torch ``[T, 3, H, W]`` or numpy ``[T, H, W, 3]``) in [0, 1] to uint8
    ``[T, H, W, 3]``: the clip a detector actually receives."""
    try:
        import torch
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().permute(0, 2, 3, 1).numpy()
    except ImportError:  # pragma: no cover - torch is always present in the project env
        pass
    x = np.asarray(x, dtype=np.float64)
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def linf_levels(a_u8: np.ndarray, b_u8: np.ndarray) -> int:
    """l_inf distance between two uint8 clips, in gray levels."""
    return int(np.abs(a_u8.astype(np.int16) - b_u8.astype(np.int16)).max())


def synthetic_clip(t: int = config.T, size: int = 64, seed: int = 0,
                   speed: float = 2.0) -> np.ndarray:
    """A textured square moving right on a noisy background; used by the tests only."""
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 80, size=(size, size, 3)).astype(np.float64)
    tex = rng.integers(0, 255, size=(size // 4, size // 4, 3)).astype(np.float64)
    out = np.empty((t, size, size, 3), np.uint8)
    for k in range(t):
        frame = base.copy()
        x0 = int(round(4 + speed * k)) % (size - size // 4)
        frame[size // 3: size // 3 + size // 4, x0: x0 + size // 4] = tex
        out[k] = np.clip(frame, 0, 255).astype(np.uint8)
    return out


__all__ = ["ClipTooShort", "probe", "stride", "frames_at_fps", "load_clip", "to_tensor", "realize",
           "linf_levels", "synthetic_clip"]
