"""Soft block matching: a motion representation that is a smooth function of the pixels.

A codec's motion vector is an argmin over candidate displacements of a block-matching cost, so a one-level pixel change
can flip a near-tied choice (the paper's lottery). Here every candidate is kept: for frame t, block b and displacement
d, cost_t(b, d) is the mean absolute luma difference between block b of frame t and the block of frame t-1 shifted by
d. A perturbation of at most eps gray levels per pixel moves every cost by at most 2 eps, so the soft-min cost
-tau log sum_d exp(-cost/tau) moves by at most 2 eps, and the soft displacement sum_d softmax(-cost/tau)_d d moves by
an amount bounded in eps/tau. The hard argmin (the codec-like baseline) is computed alongside for ablations.

Features are on the codec's 16 x 16 macroblock grid ([T-1, G, G] per channel, G = SIZE / MB) at two scales: full
resolution with |d| <= R and half resolution (2 x 2 average) with |d| <= R in half-res pixels (so +-2R full-res
pixels). Channels per scale: hard dx, dy, min cost; then per temperature: soft dx, dy, soft-min cost, and for every
budget eps in EPS the exact interval [lo, hi] of soft dx and soft dy over all costs within +-2 eps of the clean costs
(a superset of what an eps pixel perturbation can reach). The cost channels need no stored interval: they are within
+-2 eps of their clean values. The hard dx, dy can jump anywhere in [-R, R] (no useful interval).
"""
from __future__ import annotations

from typing import Sequence

from phantom import config

LUMA = (0.299, 0.587, 0.114)       # BT.601, as the canonical yuv420p encode
RADIUS = 8
TAUS = (2.0, 8.0)                   # gray levels of mean absolute difference
EPS = (1, 2, 4)                     # budgets (gray levels) with stored soft-displacement intervals


def channel_names(taus: Sequence[float] = TAUS, eps: Sequence[int] = EPS) -> list:
    names = []
    for s in ("full", "half"):
        names += [f"{s}_hard_dx", f"{s}_hard_dy", f"{s}_hard_cost"]
        for tau in taus:
            names += [f"{s}_t{tau:g}_dx", f"{s}_t{tau:g}_dy", f"{s}_t{tau:g}_cost"]
            for e in eps:
                names += [f"{s}_t{tau:g}_dx_lo{e}", f"{s}_t{tau:g}_dx_hi{e}", f"{s}_t{tau:g}_dy_lo{e}",
                          f"{s}_t{tau:g}_dy_hi{e}"]
    return names


def luma(x):
    """[..., T, 3, H, W] float in gray levels -> [..., T, H, W]."""
    return LUMA[0] * x[..., 0, :, :] + LUMA[1] * x[..., 1, :, :] + LUMA[2] * x[..., 2, :, :]


def cost_volume(y, block: int, radius: int = RADIUS):
    """y [B, T, H, W] luma -> costs [B, D, T-1, H/block, W/block] (mean |y_t - shift_d(y_{t-1})|) and the
    displacements [D, 2] (dx, dy) in this scale's pixels. Edges replicate."""
    import torch
    import torch.nn.functional as F
    b, t, h, w = y.shape
    cur, prev = y[:, 1:], y[:, :-1]
    pad = F.pad(prev.reshape(b * (t - 1), 1, h, w), (radius,) * 4, mode="replicate").reshape(b, t - 1, h + 2 * radius,
                                                                                              w + 2 * radius)
    costs, disp = [], []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ref = pad[:, :, radius + dy:radius + dy + h, radius + dx:radius + dx + w]
            costs.append(F.avg_pool2d((cur - ref).abs(), block))
            disp.append((dx, dy))
    return torch.stack(costs, 1), torch.tensor(disp, dtype=y.dtype, device=y.device)


def mean_interval(wk, vals, a: float):
    """Exact range of sum_k w'_k v_k / sum_k w'_k when each w'_k may be scaled by a factor in [1, a] relative to the
    others (costs within +-delta at temperature tau give a = exp(2 delta / tau)). wk [B, K, ...] are the clean weights
    grouped by the sorted values vals [K]. The extremes boost one tail of the sorted values: try every split."""
    import torch
    v = vals.view(1, -1, *([1] * (wk.dim() - 2)))
    wv = wk * v
    cw, cv = torch.cumsum(wk, 1), torch.cumsum(wv, 1)
    zw, zv = torch.zeros_like(cw[:, :1]), torch.zeros_like(cv[:, :1])
    lw, lv = torch.cat([zw, cw], 1), torch.cat([zv, cv], 1)            # mass below split j = 0..K
    uw, uv = lw[:, -1:] - lw, lv[:, -1:] - lv                          # mass at or above split j
    hi = ((lv + a * uv) / (lw + a * uw).clamp_min(1e-30)).amax(1)
    lo = ((a * lv + uv) / (a * lw + uw).clamp_min(1e-30)).amin(1)
    return lo, hi


def _features_from_costs(c, disp, scale: float, taus, eps, radius: int):
    import math
    import torch
    out = []
    i = c.argmin(1)                                                     # [B, T-1, G, G]
    out += [disp[:, 0][i] * scale, disp[:, 1][i] * scale, c.min(1).values]
    n = 2 * radius + 1
    vals = torch.arange(-radius, radius + 1, dtype=c.dtype, device=c.device) * scale
    for tau in taus:
        w = torch.softmax(-c / tau, 1)                                  # [B, D, T-1, G, G], D ordered (dy, dx)
        out += [(w * disp[:, 0].view(1, -1, 1, 1, 1)).sum(1) * scale,
                (w * disp[:, 1].view(1, -1, 1, 1, 1)).sum(1) * scale,
                -tau * torch.logsumexp(-c / tau, 1)]
        g = w.view(w.shape[0], n, n, *w.shape[2:])
        wx, wy = g.sum(1), g.sum(2)                                     # grouped by dx value, by dy value
        for e in eps:
            a = math.exp(2 * (2 * e) / tau)
            (xlo, xhi), (ylo, yhi) = mean_interval(wx, vals, a), mean_interval(wy, vals, a)
            out += [xlo, xhi, ylo, yhi]
    return out


def features(x, taus: Sequence[float] = TAUS, radius: int = RADIUS, eps: Sequence[int] = EPS):
    """x [B, T, 3, H, W] float in gray levels (0..255) -> [B, C, T-1, G, G], C = len(channel_names(taus, eps)).
    Differentiable in x (the hard channels have zero gradient almost everywhere)."""
    import torch
    import torch.nn.functional as F
    y = luma(x)
    b, t, h, w = y.shape
    out = _features_from_costs(*cost_volume(y, config.MB, radius), 1.0, taus, eps, radius)
    half = F.avg_pool2d(y.reshape(b * t, 1, h, w), 2).reshape(b, t, h // 2, w // 2)
    out += _features_from_costs(*cost_volume(half, config.MB // 2, radius), 2.0, taus, eps, radius)
    return torch.stack(out, 1)


def features_u8(clip_u8, device: str = "cpu", taus: Sequence[float] = TAUS, radius: int = RADIUS,
                eps: Sequence[int] = EPS):
    """uint8 [T, H, W, 3] clip -> float32 numpy [C, T-1, G, G]."""
    import numpy as np
    import torch
    x = torch.from_numpy(np.ascontiguousarray(clip_u8)).to(device).permute(0, 3, 1, 2).float()[None]
    with torch.no_grad():
        return features(x, taus, radius, eps)[0].cpu().numpy()


__all__ = ["channel_names", "luma", "cost_volume", "mean_interval", "features", "features_u8", "RADIUS", "TAUS", "EPS",
           "LUMA"]
