"""The torch TemporalSpec port must equal the official extractor and have correct gradients.

WINDOWS covers the frame windows in use: None (TemporalSpec detector default, every frame with
motion) and T - 1 (RAFT detector), plus the 7-frame window of earlier rounds.
"""
from __future__ import annotations

import numpy as np
import torch

from phantom import config, temporalspec as ts

TOL = 1e-9
WINDOWS = (None, config.T - 1, 7)


def _codec_like(rng, t=12, g=32, zero_frames=(0,), p_zero=0.4, scale=8):
    """A codec-shaped int motion array: block grid positions, sparse integer displacements."""
    mv = np.zeros((t, g, g, 5), dtype=np.int64)
    ys, xs = np.meshgrid(np.arange(g) * 16 + 8, np.arange(g) * 16 + 8, indexing="ij")
    for k in range(t):
        if k in zero_frames:
            continue
        d = rng.integers(-scale, scale + 1, size=(g, g, 2))
        d[rng.random((g, g)) < p_zero] = 0
        mv[k, ..., 0] = rng.choice([-1, 1], size=(g, g))
        mv[k, ..., 3], mv[k, ..., 4] = xs, ys
        mv[k, ..., 1], mv[k, ..., 2] = xs + d[..., 0], ys + d[..., 1]
    return mv


def _compare(mv, target_frames=None):
    ref = ts.features(mv, target_frames)
    dx, dy = ts.displacements(mv)
    got = ts.features_torch(torch.from_numpy(dx), torch.from_numpy(dy), target_frames)
    if ref is None or got is None:
        assert ref is None and got is None, f"None mismatch: ref={ref is None} torch={got is None}"
        return None
    got = got.detach().numpy()
    bad = ~np.isclose(ref, got, rtol=TOL, atol=TOL, equal_nan=True)
    assert not bad.any(), "mismatch: " + ", ".join(
        f"{n}: ref={r!r} torch={g!r}" for n, r, g, b in zip(ts.FEATURE_NAMES, ref, got, bad) if b)
    return ref


def test_matches_reference_on_codec_like_fields():
    rng = np.random.default_rng(0)
    n_ok = 0
    for trial in range(40):
        mv = _codec_like(rng, zero_frames=(0, 6) if trial % 3 == 0 else (0,),
                         p_zero=rng.uniform(0.0, 0.9), scale=int(rng.integers(1, 20)))
        n_ok += _compare(mv, WINDOWS[trial % len(WINDOWS)]) is not None
    assert n_ok >= 20, f"too few non-degenerate cases exercised ({n_ok})"


def test_matches_reference_on_flow_fields():
    rng = np.random.default_rng(1)
    for trial in range(21):
        t = 11
        base = rng.normal(0, 2, size=(1, 32, 32))
        drift = np.cumsum(rng.normal(0, 0.5, size=(t, 1, 1)), axis=0)
        dx = base + drift + rng.normal(0, 0.3, size=(t, 32, 32))
        dy = rng.normal(0, 1, size=(t, 32, 32))
        assert _compare(ts.mv_from_flow(dx, dy), WINDOWS[trial % len(WINDOWS)]) is not None


def test_degenerate_branches():
    rng = np.random.default_rng(2)
    # fewer than 7 frames with motion -> None in both, for every window
    for window in WINDOWS:
        assert _compare(_codec_like(rng, zero_frames=(0, 2, 4, 6, 8, 10)), window) is None
    # 10 frames with motion: enough for the default window, not for 11
    mv = _codec_like(rng, zero_frames=(0, 5))
    assert _compare(mv, None) is not None and _compare(mv, 11) is None
    # identical motion everywhere and always: every region series is constant -> None
    const = np.ones((12, 32, 32))
    assert _compare(ts.mv_from_flow(const, const)) is None
    # a linear ramp in time: zero acceleration -> kurtosis and skew are exactly 0
    ramp = np.broadcast_to(np.arange(1, 13, dtype=float)[:, None, None], (12, 32, 32)).copy()
    ramp += np.random.default_rng(3).normal(0, 1e-3, size=(1, 32, 32))  # distinct regions
    v = _compare(ts.mv_from_flow(ramp, np.zeros_like(ramp)))
    assert v is not None
    names = list(ts.FEATURE_NAMES)
    assert abs(v[names.index("accel_kurtosis_median")]) < 1e-6
    # half of the regions constant: those regions drop out, the rest still aggregate
    half = np.random.default_rng(4).normal(0, 1, size=(12, 32, 32))
    half[:, :16] = 1.0
    _compare(ts.mv_from_flow(half, np.zeros_like(half)))


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(5)
    dx0 = rng.normal(0, 2, size=(12, 32, 32))
    dy0 = rng.normal(0, 2, size=(12, 32, 32))
    w = torch.from_numpy(rng.normal(size=ts.N_FEATURES))

    for window in WINDOWS:
        def score(dx):
            f = ts.features_torch(dx, torch.from_numpy(dy0), window)
            return (torch.nan_to_num(f) * w).sum()

        x = torch.from_numpy(dx0).requires_grad_(True)
        score(x).backward()
        assert torch.isfinite(x.grad).all(), f"non-finite gradient (window {window})"
        direction = torch.from_numpy(rng.normal(size=dx0.shape))
        direction /= direction.norm()
        h = 1e-6
        with torch.no_grad():
            fd = (score(x + h * direction) - score(x - h * direction)) / (2 * h)
        ad = (x.grad * direction).sum()
        assert abs(float(fd - ad)) <= 1e-4 * max(1.0, abs(float(fd))), \
            f"window {window}: autograd {float(ad)} vs fd {float(fd)}"


def test_zero_motion_blocks_have_finite_gradient():
    dx = torch.zeros(12, 32, 32, dtype=torch.float64)
    dx[:, ::2] = torch.linspace(0.5, 3, 12, dtype=torch.float64)[:, None, None]
    dx[:, ::3] += torch.rand(12, 1, 32, dtype=torch.float64)
    dx.requires_grad_(True)
    f = ts.features_torch(dx, torch.zeros_like(dx))
    assert f is not None
    torch.nan_to_num(f).sum().backward()
    assert torch.isfinite(dx.grad).all()
