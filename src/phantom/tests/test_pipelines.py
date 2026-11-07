"""The pipelines are the official VidAudit detectors, and their gradient paths track them.

Loads the CLIP ViT-B/32, DINOv2 ViT-S/14 and RAFT-Large weights (vidaudit downloads them on first
use), so it runs only in the pr_selftest cluster job (PHANTOM_MODEL_TESTS=1). The device is
PHANTOM_TEST_DEVICE (default cpu).
"""
from __future__ import annotations

import os
import subprocess
import tempfile

import numpy as np
import torch

from phantom import clips, codec, config, pipelines

NEEDS_MODELS = True
SIZE = 512
_cache = {}


def _pipe(name):
    if name not in _cache:
        _cache[name] = pipelines.get(name, device=os.environ.get("PHANTOM_TEST_DEVICE", "cpu"))
    return _cache[name]


def _clip(seed=0, speed=8.0):
    return clips.synthetic_clip(size=SIZE, seed=seed, speed=speed)


def _pan_clip(seed=0):
    """A random texture panning by a different 2..14 px per frame: motion in every region and a
    non-constant speed profile, so the 13 motion statistics are well conditioned (constant speed
    leaves every region series flat and the statistics at the mercy of flow noise)."""
    rng = np.random.default_rng(seed)
    offsets = np.concatenate([[0], np.cumsum(rng.integers(2, 15, size=config.T - 1))])
    canvas = rng.integers(0, 256, size=(SIZE, SIZE + int(offsets[-1]), 3), dtype=np.uint8)
    return np.stack([canvas[:, o:o + SIZE] for o in offsets])


def _official_clip(u8, d):
    """A vidaudit Clip whose mp4 decodes to exactly `u8` (lossless FFV1, planar RGB)."""
    import av
    from vidaudit.detectors.base import Clip
    path = os.path.join(d, "lossless.mkv")
    t, h, w, _ = u8.shape
    subprocess.run([codec.ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "8",
                    "-i", "pipe:0", "-c:v", "ffv1", "-pix_fmt", "gbrp", path],
                   input=np.ascontiguousarray(u8).tobytes(), check=True, capture_output=True)
    with av.open(path) as c:
        back = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
    assert np.array_equal(back, u8), "lossless file must decode to the clip"
    return Clip(video_id="t", path=path, source="test", is_real=0)


def test_adapters_reproduce_the_official_detectors():
    u8 = _clip()
    with tempfile.TemporaryDirectory() as d:
        clip = _official_clip(u8, d)
        for name in ("clip_lp", "restrav"):
            pipe = _pipe(name)
            ours, official = pipe.realized(u8), np.asarray(pipe.det.features(clip), float)
            assert ours.shape == official.shape == (pipe.dim,), name
            assert np.allclose(ours, official, rtol=1e-5, atol=1e-6), \
                f"{name}: max |diff| {np.abs(ours - official).max():.3g}"
        canonical = codec.encode(u8, os.path.join(d, "canonical.mp4"))
        clip.path = canonical
        pipe = _pipe("codec_mv")
        assert np.array_equal(pipe.realized(u8), pipe.det.features(clip)), "codec_mv"


def test_raft_flow_known_answer():
    """A square moving 8 px/frame at 512 px moves 4 px/frame at RAFT's 256 px."""
    pipe = _pipe("flow_ts")
    u8 = _clip(seed=1, speed=8.0)
    x = torch.from_numpy(pipe.prepare(u8)).permute(0, 3, 1, 2).to(pipe.device)
    with torch.no_grad():
        flow = pipe.block_flow(x).cpu()                 # [T - 1, 2, 32, 32], 256 px units
    for k in range(len(u8) - 1):
        a, b = 4 + 8 * k, 4 + 8 * (k + 1)               # square's left edge in frames k, k + 1
        c0, c1 = -(-b // 16), (a + SIZE // 4) // 16      # grid columns inside the square in both
        inner = flow[k, :, 12:17, c0:c1]
        assert abs(float(inner[0].median()) - 4.0) < 0.4 and abs(float(inner[1].median())) < 0.4, \
            f"pair {k}: inner flow {inner.mean((1, 2)).tolist()}"
        assert float(flow[k, :, :8].abs().median()) < 0.2, f"pair {k}: static background moved"


def test_differentiable_paths_track_the_realized_features():
    """The float resize stands in for the detectors' uint8 resize; the gap is that rounding."""
    from phantom.pipelines import _resize_float
    u8 = _pan_clip(seed=2)
    x = clips.to_tensor(u8).unsqueeze(0).to(_pipe("clip_lp").device)
    for name, tol in (("clip_lp", 0.02), ("restrav", 0.05), ("flow_ts", 0.10)):
        pipe = _pipe(name)
        with torch.no_grad():
            diff = pipe.differentiable(x)[0].double().cpu().numpy()
        real = pipe.realized(u8)
        rel = np.linalg.norm(diff - real) / np.linalg.norm(real)
        print(f"  {name}: relative gap {rel:.4f}")
        assert rel < tol, f"{name}: differentiable vs realized relative gap {rel:.3g}"
    pipe = _pipe("flow_ts")
    with torch.no_grad():
        f_real = pipe.block_flow(torch.from_numpy(pipe.prepare(u8)).permute(0, 3, 1, 2).to(pipe.device))
        f_diff = pipe.block_flow(_resize_float(x[0].float(), pipe.det.size, "bilinear", False))
    rel = float((f_real - f_diff).norm() / f_real.norm())
    print(f"  flow_ts block flow: relative gap {rel:.4f}")
    assert rel < 0.05, f"flow_ts: block-flow relative gap {rel:.3g}"


def test_gradients_reach_the_pixels():
    u8 = clips.synthetic_clip(size=128, seed=3, speed=2.0)
    for name in ("clip_lp", "restrav", "flow_ts", "clip_h264"):
        pipe = _pipe(name)
        x = clips.to_tensor(u8).unsqueeze(0).to(pipe.device).requires_grad_(True)
        w = torch.randn(pipe.dim, dtype=torch.float64, generator=torch.Generator().manual_seed(0)).to(pipe.device)
        (torch.nan_to_num(pipe.differentiable(x).double()) @ w).sum().backward()
        g = x.grad
        assert torch.isfinite(g).all() and float(g.abs().max()) > 0, f"{name}: no usable gradient"


def test_codec_pipeline_needs_a_surrogate():
    pipe = _pipe("codec_mv")
    try:
        pipe.differentiable(torch.zeros(1, 12, 3, 64, 64))
    except RuntimeError:
        return
    raise AssertionError("the codec stage must not pretend to be differentiable")
