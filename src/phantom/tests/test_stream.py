"""STREAM port (phantom.stream): the release's sampling, the MPEG-4 stage, the CoViAR accumulation, and
the straight-through gradient path of pipelines.Stream. Cross-checked once against the release's own
Python and a pixel loop of its C loader (.tmp/stream_check/check.py, 2026-10-03)."""
from __future__ import annotations

import os
import tempfile

import numpy as np

from phantom import stream


def _translating_clip(step=(3, 2), size=256, t=11, seed=0):
    import cv2
    rng = np.random.default_rng(seed)
    pad = size + 24 + max(step) * t
    base = cv2.GaussianBlur((rng.random((pad, pad, 3)) * 255).astype(np.uint8), (0, 0), 2)
    return np.stack([base[20 + step[1] * k: 20 + step[1] * k + size, 20 + step[0] * k: 20 + step[0] * k + size]
                     for k in range(t)])


def test_sampling_matches_the_release_for_the_canonical_length():
    assert stream.test_positions(11) == [2, 3, 4, 5, 6, 7, 8, 9]
    assert stream.needed_frames(11) == list(range(1, 10))
    assert [stream.seg_range(11, s) for s in range(8)] == [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 10)]
    assert stream.gop_pos(12) == (0, 11) and stream.gop_pos(13) == (1, 1)


def test_encode_is_deterministic_with_one_gop_of_p_frames():
    clip = _translating_clip()
    with tempfile.TemporaryDirectory() as d:
        a = open(stream.encode(clip, os.path.join(d, "a.m4v")), "rb").read()
        b = open(stream.encode(clip, os.path.join(d, "b.m4v")), "rb").read()
        assert a == b
        _, motion, kinds = stream.decode(os.path.join(d, "a.m4v"))
    assert kinds == ["I"] + ["P"] * 10
    assert motion[0] is None and all(m is not None and (m["source"] == -1).all() for m in motion[1:])


def test_accumulated_motion_recovers_a_translation():
    clip = _translating_clip(step=(3, 2))
    bgr, src, has = stream.decoded(clip)
    _, mv, res = stream.representation(bgr, src, has, 9)
    inner = mv[48:-48, 48:-48]
    assert np.median(inner[..., 0]) == -27 and np.median(inner[..., 1]) == -18     # x - src, content moves left/up
    assert np.median(np.abs(res[48:-48, 48:-48])) <= 4


def test_straight_through_path_matches_the_realized_score():
    import torch
    from phantom import clips, pipelines
    clip = _translating_clip(size=256)
    pipe = pipelines.get("stream", device="cpu")
    torch.manual_seed(0)
    pipe.model = stream.net("stream", pretrained=False).eval()
    for p in pipe.model.parameters():
        p.requires_grad_(False)
    x = clips.to_tensor(clip)[None].requires_grad_(True)
    d = pipe.differentiable(x)
    d.sum().backward()
    r = pipe.realized(clip)[0]
    assert abs(float(d) - r) < 2e-3 * max(1.0, abs(r))
    assert float((x.grad != 0).float().mean()) > 0.3
