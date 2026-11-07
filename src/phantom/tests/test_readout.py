"""Readout scoring and the fixed-FPR operating point."""
from __future__ import annotations

import numpy as np
import torch

from phantom.readout import Readout, threshold_at_fpr


def _brute(real, fpr):
    best = np.nextafter(real.max(), np.inf)
    for t in np.unique(real):
        if np.mean(real >= t) <= fpr + 1e-12:
            best = min(best, t)
    return best


def test_threshold_matches_brute_force_with_ties():
    rng = np.random.default_rng(0)
    for n in (20, 100, 2000):
        real = np.round(rng.normal(size=n), 1)            # many ties
        for fpr in (0.0, 0.01, 0.05, 0.2):
            t = threshold_at_fpr(real, fpr)
            assert t == _brute(real, fpr)
            assert np.mean(real >= t) <= fpr + 1e-12


def test_numpy_and_torch_scores_agree_with_nan_imputation():
    rng = np.random.default_rng(1)
    F = rng.normal(size=(200, 13))
    y = (rng.random(200) < 0.5).astype(int)
    F[y == 1] += 0.5
    F[::7, 3] = np.nan
    r = Readout.fit(F, y)
    s_np = r.score(F)
    s_t = r.score_torch(torch.from_numpy(F)).numpy()
    assert np.allclose(s_np, s_t, atol=1e-12)
    assert np.isfinite(s_np).all()
    r2 = Readout.from_dict(r.to_dict())
    assert np.allclose(r2.score(F), s_np)


def test_affine_collapse_equals_the_official_readout():
    from vidaudit.audit.protocol import build_readout
    rng = np.random.default_rng(2)
    F = rng.normal(size=(300, 40)) * rng.uniform(0.1, 10, size=40) + rng.normal(size=40)
    y = (rng.random(300) < 0.4).astype(int)
    F[y == 1, :5] += 0.7
    F[::5, 7] = np.nan
    G = rng.normal(size=(50, 40))
    G[::3, 7] = np.nan
    for reducer in ("none", "pca"):
        pipe = build_readout(F.shape[1], reducer=reducer).fit(F, y)
        r = Readout.fit(F, y, reducer=reducer)
        ref = pipe.decision_function(G)
        assert np.allclose(r.score(G), ref, rtol=1e-9, atol=1e-9), reducer


def test_or_readout_flags_iff_either_channel_and_meets_fpr():
    from phantom.readout import OrReadout, load_readout, or_thresholds
    rng = np.random.default_rng(3)
    n = 2000
    fa, fb = rng.normal(size=(n, 3)), rng.normal(size=(n, 4))
    y = (rng.random(n) < 0.5).astype(int)
    fa[y == 1] += 0.6
    fb[y == 1] += 0.4
    ra, rb = Readout.fit(fa, y), Readout.fit(fb, y)
    real_a, real_b = ra.score(fa[y == 0]), rb.score(fb[y == 0])
    ta, tb = or_thresholds(real_a, real_b, 0.05)
    r = OrReadout([ra, rb], [3, 4], [ta, tb], [float(real_a.std()), float(real_b.std())])
    f = np.concatenate([fa, fb], axis=1)
    s = r.score(f)
    either = (ra.score(fa) >= ta) | (rb.score(fb) >= tb)
    assert np.array_equal(s >= 0, either)
    assert np.mean(s[y == 0] >= 0) <= 0.05 and np.mean(s[y == 0] >= 0) > 0.03
    assert np.allclose(r.score_torch(torch.from_numpy(f)).numpy(), s, atol=1e-12)
    r2 = load_readout(r.to_dict())
    assert np.allclose(r2.score(f), s) and isinstance(load_readout(ra.to_dict()), Readout)
