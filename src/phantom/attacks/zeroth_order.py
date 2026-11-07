"""Zeroth-order (score-based) attacks: Square, SimBA-DCT and NES, adapted to video clips.

All three query only the realized score, stay inside the l_inf ball of radius eps around the
clean clip, and stop at the first realized evasion or when `n_queries` is spent.

* Square (Andriushchenko et al., ECCV 2020), video variant: each query sets a square patch of ONE
  random frame to x0 +/- eps (independent sign per channel) and keeps the change if the score
  drops; the patch area follows Square's schedule p(i). No stripe initialization. With a ``prior``
  (a gradient-shaped tensor, e.g. a surrogate gradient at x0; paper X12), each channel's sign is
  -sign(sum of the prior over the patch) with probability ``prior_p`` and random otherwise.
* SimBA-DCT (Guo et al., ICML 2019), l_inf variant: walks low-frequency 2-D DCT directions of
  single frames and channels (scaled to max-abs 1, step eps), trying -q then +q, keeping
  improvements; the iterate is projected onto the ball.
* NES (Ilyas et al., ICML 2018): antithetic Gaussian estimate of the gradient of the smoothed
  score at scale sigma, with noise drawn on a coarse grid (`tile`) and upsampled; sign steps of
  eps / 4.
"""
from __future__ import annotations

import math

import numpy as np

from phantom.attacks.result import Result, project


def square_schedule(p_init: float, i: int, n_queries: int) -> float:
    it = int(i / max(n_queries, 1) * 10000)
    for bound, div in ((10, 1), (50, 2), (200, 4), (500, 8), (1000, 16), (2000, 32), (4000, 64),
                       (6000, 128), (8000, 256)):
        if it <= bound:
            return p_init / div
    return p_init / 512


def square(target, eps: float, n_queries: int = 1000, p_init: float = 0.2, rng=None, prior=None,
           prior_p: float = 0.5) -> Result:
    rng = rng or np.random.default_rng(0)
    torch = target._torch
    x0 = target.x0
    t_len, ch, h, w = x0.shape
    q0 = target.queries
    x_best, s_best = x0.clone(), target.score(x0)
    if s_best < target.tau:
        return Result(True, s_best, target.queries - q0, x_best)
    while target.queries - q0 < n_queries:
        i = target.queries - q0
        side = int(round(math.sqrt(square_schedule(p_init, i, n_queries) * h * w)))
        side = min(max(side, 1), h - 1, w - 1)
        t = int(rng.integers(t_len))
        r, c = int(rng.integers(0, h - side)), int(rng.integers(0, w - side))
        signs = torch.from_numpy(rng.choice([-1.0, 1.0], size=(ch, 1, 1))).to(x0)
        if prior is not None:
            guided = -torch.sign(prior[t, :, r:r + side, c:c + side].sum(dim=(1, 2))).view(ch, 1, 1).to(x0)
            use = torch.from_numpy(rng.random((ch, 1, 1)) < prior_p).to(x0.device)
            signs = torch.where(use & (guided != 0), guided, signs)
        x_new = x_best.clone()
        x_new[t, :, r:r + side, c:c + side] = (x0[t, :, r:r + side, c:c + side] + eps * signs).clamp(0, 1)
        s_new = target.score(x_new)
        if s_new < s_best:
            x_best, s_best = x_new, s_new
            if s_best < target.tau:
                return Result(True, s_best, target.queries - q0, x_best)
    return Result(False, s_best, target.queries - q0, x_best)


def dct_basis(h: int, w: int, u: int, v: int, device=None):
    import torch
    y = torch.arange(h, dtype=torch.float32, device=device)
    x = torch.arange(w, dtype=torch.float32, device=device)
    by = torch.cos(math.pi * (2 * y + 1) * u / (2 * h))
    bx = torch.cos(math.pi * (2 * x + 1) * v / (2 * w))
    return by[:, None] * bx[None, :]                     # max |.| = 1


def simba_dct(target, eps: float, n_queries: int = 1000, freq_frac: float = 1 / 8, rng=None) -> Result:
    rng = rng or np.random.default_rng(0)
    x0 = target.x0
    t_len, ch, h, w = x0.shape
    nu, nv = max(1, int(h * freq_frac)), max(1, int(w * freq_frac))
    q0 = target.queries
    x, s = x0.clone(), target.score(x0)
    if s < target.tau:
        return Result(True, s, target.queries - q0, x)
    order = rng.permutation(t_len * ch * nu * nv)
    k = 0
    while target.queries - q0 < n_queries:
        idx = int(order[k % len(order)])
        k += 1
        t, rem = divmod(idx, ch * nu * nv)
        c, rem = divmod(rem, nu * nv)
        u, v = divmod(rem, nv)
        q = dct_basis(h, w, u, v, device=x0.device) * eps
        for sgn in (-1.0, 1.0):
            if target.queries - q0 >= n_queries:
                break
            x_try = x.clone()
            x_try[t, c] = x_try[t, c] + sgn * q
            x_try = project(x_try, x0, eps)
            s_try = target.score(x_try)
            if s_try < s:
                x, s = x_try, s_try
                if s < target.tau:
                    return Result(True, s, target.queries - q0, x)
                break
    return Result(False, s, target.queries - q0, x)


def nes(target, eps: float, n_queries: int = 1000, samples: int = 50, sigma: float = 1 / 255,
        tile: int = 8, step_size: float = None, rng=None) -> Result:
    rng = rng or np.random.default_rng(0)
    torch = target._torch
    import torch.nn.functional as F
    x0 = target.x0
    t_len, ch, h, w = x0.shape
    alpha = step_size if step_size is not None else eps / 4
    pairs = max(1, samples // 2)
    q0 = target.queries
    x, s = x0.clone(), target.score(x0)
    if s < target.tau:
        return Result(True, s, target.queries - q0, x)
    best = (s, x)
    gen = torch.Generator(device="cpu").manual_seed(int(rng.integers(2**31)))
    while target.queries - q0 + 2 * pairs + 1 <= n_queries:
        coarse = torch.randn((pairs, t_len * ch, max(1, h // tile), max(1, w // tile)), generator=gen)
        u = F.interpolate(coarse, size=(h, w), mode="nearest").reshape(pairs, t_len, ch, h, w).to(x0)
        cands = [(x + sigma * ui).clamp(0, 1) for ui in u] + [(x - sigma * ui).clamp(0, 1) for ui in u]
        f = target.scores(cands)
        f = np.where(np.isfinite(f), f, np.nanmax(np.where(np.isfinite(f), f, np.nan)) if np.isfinite(f).any() else 0.0)
        diff = torch.from_numpy(f[:pairs] - f[pairs:]).to(x0)
        g = (diff.view(pairs, 1, 1, 1, 1) * u).sum(0)
        x = project(x - alpha * g.sign(), x0, eps)
        s = target.score(x)
        if s < best[0]:
            best = (s, x.clone())
        if s < target.tau:
            return Result(True, s, target.queries - q0, x)
    return Result(False, best[0], target.queries - q0, best[1])
