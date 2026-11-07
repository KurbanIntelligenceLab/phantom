"""The 13 TemporalSpec statistics of a block motion field.

Contract
--------
* ``features(mv, target_frames)`` is the official VidAudit extractor used for every realized
  score: exactly ``vidaudit.features.feature_vector`` on a motion array ``[T, G, G, 5]`` (VidAudit
  layout SOURCE, DST_X, DST_Y, SRC_X, SRC_Y) -> float64 ``[13]`` in ``FEATURE_NAMES`` order, or
  None. ``target_frames=None`` (the TemporalSpec detector's default) uses every frame that carries
  motion and needs at least 7; an integer K (the RAFT detector uses T - 1) needs K such frames
  and keeps the first K.
* ``features_torch(dx, dy, target_frames)`` re-implements the same computation in torch on the
  block displacements ``[T, G, G]`` so that gradients reach the motion field (Flow-TS's exact
  gradient, the soft-motion-search surrogate S3). On identical inputs it matches the official
  extractor to 1e-9 (tests/test_temporalspec.py). Selection steps (frames with motion, valid
  regions, positive ACF lags), the ACF first zero crossing and the zero-motion fraction are
  piecewise constant and carry no gradient, as in any autograd implementation of these statistics.
* ``mv_from_flow(dx, dy)`` packs a dense block displacement field into the same layout, so optical
  flow goes through the same extractor as codec motion vectors.

Only the regime used by the harness is ported: series shorter than 32 frames, hence Burg AR
spectra of order min(6, T // 3) (the extractor switches to Welch for 32 frames or more).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

try:  # keep the names and constants in lockstep with the official implementation
    from vidaudit.features import FEATURE_NAMES
    from vidaudit.features import mv as _ref
except ImportError as e:  # pragma: no cover - vidaudit is vendored in third_party/vidaudit
    raise ImportError("phantom.temporalspec needs third_party/vidaudit on PYTHONPATH") from e

N_FEATURES = len(FEATURE_NAMES)


# ---------------------------------------------------------------------------------------------
# official extractor (numpy)
# ---------------------------------------------------------------------------------------------
def features(mv: np.ndarray, target_frames: Optional[int] = None) -> Optional[np.ndarray]:
    """Official TemporalSpec vector of a motion array ``[T, G, G, 5]``, or None."""
    if not _ref.HAS_SPECTRUM:
        raise RuntimeError("the extractor needs the `spectrum` package (Burg spectra)")
    from vidaudit.features import feature_vector
    v = feature_vector(np.asarray(mv), target_frames=target_frames)
    return None if v is None else np.asarray(v, dtype=np.float64)


def mv_from_flow(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Pack block displacements ``[T, G, G]`` into the motion-array layout ``[T, G, G, 5]``."""
    dx, dy = np.asarray(dx, np.float64), np.asarray(dy, np.float64)
    out = np.zeros(dx.shape + (5,), dtype=np.float64)
    out[..., 0] = 1.0           # SOURCE marker (past reference)
    out[..., 1], out[..., 2] = dx, dy
    return out


def displacements(mv: np.ndarray):
    """Block displacements (dx, dy) of a motion array, as the official extractor computes them."""
    return _ref._compute_dx_dy(np.asarray(mv))


# ---------------------------------------------------------------------------------------------
# torch port
# ---------------------------------------------------------------------------------------------
def _safe_sqrt(x):
    import torch
    pos = x > 0
    return torch.where(pos, torch.sqrt(torch.where(pos, x, torch.ones_like(x))), torch.zeros_like(x))


def _burg(x, order: int):
    """Burg AR coefficients a_1..a_order of a real series (spectrum.arburg); None if rho <= 0."""
    import torch
    n = x.numel()
    rho = (x * x).sum() / n
    den = rho * 2.0 * n
    ef, eb = x, x
    temp = torch.ones((), dtype=x.dtype, device=x.device)
    a = None
    for k in range(order):
        num = (ef[k + 1:] * eb[k:n - 1]).sum()
        den = temp * den - ef[k] ** 2 - eb[n - 1] ** 2
        kp = -2.0 * num / den
        temp = 1.0 - kp ** 2
        rho = temp * rho
        if bool(rho <= 0):
            return None
        a = kp.reshape(1) if a is None else torch.cat([a + kp * a.flip(0), kp.reshape(1)])
        ef, eb = (torch.cat([ef[:k + 1], ef[k + 1:] + kp * eb[k:n - 1]]),
                  torch.cat([eb[:k + 1], eb[k:n - 1] + kp * ef[k + 1:]]))
    return a


def _ar_psd_half(a, nfft: int):
    """One-sided 1 / |A(f)|^2 on nfft // 2 + 1 bins (spectrum.arma2psd, rho = T = 1)."""
    import torch
    m = torch.arange(nfft // 2 + 1, dtype=a.dtype, device=a.device)
    k = torch.arange(1, a.numel() + 1, dtype=a.dtype, device=a.device)
    w = 2.0 * math.pi * m[:, None] * k[None, :] / nfft
    re = 1.0 + (a[None, :] * torch.cos(w)).sum(1)
    im = -(a[None, :] * torch.sin(w)).sum(1)
    return 1.0 / (re ** 2 + im ** 2)


def _slope(x, y):
    """Least-squares slope of y on x (scipy.stats.linregress)."""
    xc, yc = x - x.mean(), y - y.mean()
    return (xc * yc).mean() / (xc * xc).mean()


def _region_stats(series):
    """(slope, flatness, acf decay, acf first zero, accel kurtosis, accel skew) or None."""
    import torch
    nan = torch.tensor(float("nan"), dtype=series.dtype, device=series.device)
    t = series.numel()
    if t >= 32:
        raise NotImplementedError("Welch branch (series of 32+ frames) is not ported")
    centred = series - series.mean()
    if float(centred.detach().std(unbiased=False)) < 1e-12:   # _estimate_psd: no spectrum
        return None
    order = min(_ref.BURG_ORDER, t // 3)
    if order < 2:
        return None
    a = _burg(centred, order)
    if a is None:
        return None
    psd = _ar_psd_half(a, _ref.NFFT_BURG)
    freqs = torch.linspace(0.0, 0.5, psd.numel(), dtype=series.dtype, device=series.device)

    # spectral slope (_spectral_slope): power-law exponent on f > 0
    keep = freqs > 0
    slope = -_slope(torch.log10(freqs[keep]), torch.log10(torch.clamp(psd[keep], min=1e-30)))

    # spectral flatness (_spectral_flatness)
    p = psd[psd > 0]
    if p.numel() < 2 or float(p.detach().mean()) < 1e-30:
        flat = nan
    else:
        flat = torch.exp(torch.log(p).mean()) / p.mean()

    # autocorrelation (_acf_features) on the demeaned series
    var = (centred * centred).mean()
    if float(var.detach()) < 1e-12:
        decay, first_zero = nan, nan
    else:
        max_lag = min(t - 1, t // 2)
        acf = torch.stack([(centred[:t - lag] * centred[lag:]).sum() for lag in range(max_lag + 1)])
        acf = acf / (var * t)
        acf_d = acf.detach()
        first_zero = nan
        for lag in range(1, max_lag + 1):
            if float(acf_d[lag]) <= 0:
                first_zero = torch.tensor(float(lag), dtype=series.dtype, device=series.device)
                break
        pos = [lag for lag in range(1, max_lag + 1) if float(acf_d[lag]) > 0]
        decay = nan
        if len(pos) >= 3:
            lags = torch.tensor(pos, dtype=series.dtype, device=series.device)
            s = _slope(lags, torch.log(acf[pos]))
            if float(s.detach()) < 0:
                decay = -1.0 / s

    # acceleration moments (_acceleration_stats), scipy kurtosis/skew with bias
    if t < 3:
        kurt, skew = nan, nan
    else:
        acc = series[2:] - 2.0 * series[1:-1] + series[:-2]
        if float(acc.detach().std(unbiased=False)) < 1e-12:
            zero = torch.zeros((), dtype=series.dtype, device=series.device)
            kurt, skew = zero, zero
        else:
            mean = acc.mean()
            dev = acc - mean
            m2, m3, m4 = (dev ** 2).mean(), (dev ** 3).mean(), (dev ** 4).mean()
            eps = torch.finfo(series.dtype).eps
            if float(m2.detach()) <= float((eps * mean.detach()) ** 2):
                kurt, skew = nan, nan
            else:
                kurt = m4 / m2 ** 2 - 3.0
                skew = m3 / m2 ** 1.5
    return slope, flat, decay, first_zero, kurt, skew


def _median_iqr(values):
    """numpy median and scipy.stats.iqr over the finite entries (torch.quantile is 'linear')."""
    import torch
    vals = [v for v in values if bool(torch.isfinite(v))]
    if not vals:
        nan = torch.tensor(float("nan"), dtype=torch.float64)
        return nan, nan
    v = torch.stack(vals)
    q = torch.quantile(v, torch.tensor([0.25, 0.5, 0.75], dtype=v.dtype, device=v.device))
    return q[1], q[2] - q[0]


def features_torch(dx, dy, target_frames: Optional[int] = None):
    """Differentiable TemporalSpec vector ``[13]`` of block displacements ``[T, G, G]``, or None."""
    import torch
    if dx.shape != dy.shape or dx.dim() != 3:
        raise ValueError(f"expected matching [T, G, G] displacements; got {tuple(dx.shape)}, {tuple(dy.shape)}")
    dx, dy = dx.to(torch.float64), dy.to(torch.float64)
    mag2 = dx * dx + dy * dy
    mag = _safe_sqrt(mag2)

    moving = (mag.detach().reshape(mag.shape[0], -1).sum(1) > 0)
    if int(moving.sum()) < (_ref.MIN_FRAMES if target_frames is None else target_frames):
        return None
    idx = torch.nonzero(moving).flatten()[:target_frames]
    mag, mag2 = mag[idx], mag2[idx]
    t, h, w = mag.shape

    # Tier 0
    global_mag = mag.mean(dim=(1, 2))
    mean_mag = global_mag.mean()
    sparsity = (mag2.detach().reshape(t, -1) == 0).to(torch.float64).mean(1).mean()
    variance = ((global_mag - global_mag.mean()) ** 2).mean()
    temporal_diff = (global_mag[1:] - global_mag[:-1]).abs().mean()

    # Tier 1: 4 x 4 regions (_split_spatial_grid)
    g = _ref.GRID_SIZE
    rh, rw = max(1, h // g), max(1, w // g)
    stats = []
    for gi in range(g):
        for gj in range(g):
            h1 = h if gi == g - 1 else (gi + 1) * rh
            w1 = w if gj == g - 1 else (gj + 1) * rw
            r = _region_stats(mag[:, gi * rh:h1, gj * rw:w1].mean(dim=(1, 2)))
            if r is not None:
                stats.append(r)
    if len(stats) < 2:
        return None
    cols = list(zip(*stats))
    slope_med, slope_iqr = _median_iqr(cols[0])
    flat_med, flat_iqr = _median_iqr(cols[1])
    decay_med, decay_iqr = _median_iqr(cols[2])
    if not bool(torch.isfinite(decay_med)):          # official: degenerate decay -> 0.0
        decay_med = torch.zeros((), dtype=torch.float64)
        decay_iqr = torch.zeros((), dtype=torch.float64)
    fz_med, _ = _median_iqr(cols[3])
    kurt_med, _ = _median_iqr(cols[4])
    skew_med, _ = _median_iqr(cols[5])
    by_name = {
        "mean_mv_mag": mean_mag, "mv_sparsity": sparsity, "mv_variance": variance,
        "mv_temporal_diff": temporal_diff,
        "spectral_slope_median": slope_med, "spectral_slope_iqr": slope_iqr,
        "spectral_flatness_median": flat_med, "spectral_flatness_iqr": flat_iqr,
        "acf_decay_rate_median": decay_med, "acf_decay_rate_iqr": decay_iqr,
        "acf_first_zero_median": fz_med,
        "accel_kurtosis_median": kurt_med, "accel_skewness_median": skew_med,
    }
    return torch.stack([by_name[k].to(dx.device).reshape(()) for k in FEATURE_NAMES])


__all__ = ["FEATURE_NAMES", "N_FEATURES", "features", "features_torch", "mv_from_flow",
           "displacements"]
