"""Clip I/O: probing, 8 fps resampling, the too-short guard, and the realization rule."""
from __future__ import annotations

import os
import tempfile

import numpy as np
import torch

from phantom import clips, codec


def _write(c, fps, d):
    return codec.encode(c, os.path.join(d, f"v{fps}.mp4"), fps=fps)


def test_probe_and_resample_from_higher_frame_rate():
    c = clips.synthetic_clip(t=36, size=64, seed=0, speed=1.0)   # 1.5 s at 24 fps
    with tempfile.TemporaryDirectory() as d:
        p = _write(c, 24, d)
        m = clips.probe(p)
        assert m["n_frames"] == 36 and abs(m["fps"] - 24) < 1e-6
        assert clips.frames_at_fps(m["n_frames"], m["fps"], t=12, fps=8)
        out = clips.load_clip(p, t=12, fps=8, size=64)
        assert out.shape == (12, 64, 64, 3) and out.dtype == np.uint8
        # 8 fps out of 24 fps: every third source frame (compare with the decoded source)
        import av
        with av.open(p) as cont:
            src = np.stack([f.to_ndarray(format="rgb24") for f in cont.decode(video=0)])
        assert np.array_equal(out, src[0:36:3])


def test_ntsc_rate_is_sampled_evenly():
    """29.97 fps: every 4th frame (7.49 fps, even gaps), never alternating 4- and 3-frame gaps."""
    import av
    c = clips.synthetic_clip(t=45, size=64, seed=3, speed=1.0)
    with tempfile.TemporaryDirectory() as d:
        p = codec.encode(c, os.path.join(d, "ntsc.mp4"), fps="30000/1001")
        m = clips.probe(p)
        assert clips.stride(m["fps"]) == 4 and clips.frames_at_fps(45, m["fps"], t=11)
        assert not clips.frames_at_fps(40, m["fps"], t=11)
        with av.open(p) as cont:
            src = np.stack([f.to_ndarray(format="rgb24") for f in cont.decode(video=0)])
        assert np.array_equal(clips.load_clip(p, t=11, size=64), src[0:41:4])


def test_too_short_is_rejected_not_padded():
    c = clips.synthetic_clip(t=8, size=64, seed=1)
    with tempfile.TemporaryDirectory() as d:
        p = _write(c, 8, d)
        assert not clips.frames_at_fps(8, 8.0, t=12, fps=8)
        try:
            clips.load_clip(p, t=12, fps=8, size=64)
        except clips.ClipTooShort:
            return
    raise AssertionError("a too-short clip was padded instead of rejected")


def test_realize_roundtrip_and_eight_bit_floor():
    rng = np.random.default_rng(2)
    u8 = rng.integers(0, 256, size=(4, 16, 16, 3), dtype=np.uint8)
    x = clips.to_tensor(u8)
    assert np.array_equal(clips.realize(x), u8)
    # any perturbation below half a gray level is rounded away (Prop. 1 of the paper)
    delta = (torch.rand_like(x) * 2 - 1) * (0.499 / 255)
    assert np.array_equal(clips.realize(torch.clamp(x + delta, 0, 1)), u8)
    # a full gray level is not
    assert clips.linf_levels(clips.realize(torch.clamp(x + 1 / 255, 0, 1)), u8) == 1
