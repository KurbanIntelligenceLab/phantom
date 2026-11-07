"""Decision-based attacks: HopSkipJump (Chen, Jordan & Wainwright, S&P 2020), l_inf version, and RayS (Chen & Gu,
KDD 2020), a hard-label search over sign directions.

Only the realized decision ``score < tau`` is observed. Starting from an evading clip ``x_init``
(the harness uses a real clip that scores below the threshold), each iteration
  1. binary-searches the l_inf radius r for the boundary point x_b = clip(x, x0 - r, x0 + r), the
     smallest radius that still evades (to ``tol``; 8-bit realization makes 0.25/255 enough),
  2. estimates the boundary normal at x_b from the decisions on x_b + delta * u for random
     directions u (baseline-corrected Monte Carlo), with delta of at least one gray level so that
     the probes survive realization,
  3. steps along sign(normal), the l_inf steepest direction, halving the step until the iterate
     still evades,
until ``n_queries`` decisions are spent. Directions are drawn on a coarse grid (``tile``) and
upsampled, so the estimate lives in T * 3 * (H / tile) * (W / tile) dimensions instead of the
clip's ~10^7 pixels. Returns the closest evading clip found; ``extra`` holds its realized l_inf
distance in gray levels and the trajectory ``[(queries, levels), ...]`` of improvements.
"""
from __future__ import annotations

import math

import numpy as np

from phantom.attacks.result import Result


def hsja(target, x_init, n_queries: int = 5000, tile: int = 8, batch0: int = 100,
         max_batch: int = 500, tol: float = 0.25 / 255, step_tries: int = 8, chunk: int = 16,
         rng=None) -> Result:
    rng = rng or np.random.default_rng(0)
    torch = target._torch
    import torch.nn.functional as F
    x0 = target.x0
    t_len, ch, h, w = x0.shape
    gen = torch.Generator(device="cpu").manual_seed(int(rng.integers(2**31)))
    q0 = target.queries
    spent = lambda: target.queries - q0

    def evades(xs):
        return target.scores(xs) < target.tau

    def project(x, r):
        return torch.max(torch.min(x, x0 + r), x0 - r)

    def levels(x):
        return int(((x * 255).round() - (x0 * 255).round()).abs().max())

    x = x_init.to(x0).clamp(0, 1)
    if not evades([x])[0]:
        raise ValueError("hsja needs an evading starting clip")
    best_x, best_levels = x.clone(), levels(x)
    trajectory = [(spent(), best_levels)]
    it = 0
    while spent() < n_queries:
        it += 1
        # 1. boundary point along the l_inf projection path towards x0
        lo, hi = 0.0, float((x - x0).abs().max())
        while hi - lo > tol and spent() < n_queries:
            mid = (lo + hi) / 2
            if evades([project(x, mid)])[0]:
                hi = mid
            else:
                lo = mid
        x_b = project(x, hi)
        if levels(x_b) < best_levels:
            best_x, best_levels = x_b.clone(), levels(x_b)
            trajectory.append((spent(), best_levels))
        # 2. boundary normal from decisions on random probes
        n = min(max_batch, int(batch0 * math.sqrt(it)), n_queries - spent())
        if n < 2:
            break
        # probes in chunks (a clip is ~35 MB in float); sum(u), sum(phi u), sum(phi) suffice for
        # the baseline-corrected estimate mean((phi - mean(phi)) u)
        delta = min(max(1 / 255, 0.1 * hi), 8 / 255)
        s_u, s_pu, s_p = torch.zeros_like(x0), torch.zeros_like(x0), 0.0
        for j in range(0, n, chunk):
            m = min(chunk, n - j)
            coarse = torch.randn((m, t_len * ch, max(1, h // tile), max(1, w // tile)), generator=gen)
            u = F.interpolate(coarse, size=(h, w), mode="nearest").view(m, t_len, ch, h, w).to(x0)
            u = u / u.abs().amax(dim=(1, 2, 3, 4), keepdim=True)
            phi = torch.from_numpy(evades([(x_b + delta * ui).clamp(0, 1) for ui in u]).astype(np.float64) * 2 - 1).to(x0)
            s_u += u.sum(0)
            s_pu += (phi.view(m, 1, 1, 1, 1) * u).sum(0)
            s_p += float(phi.sum())
        mean_p = s_p / n
        g = s_pu / n if abs(mean_p) == 1.0 else (s_pu - mean_p * s_u) / n
        # 3. geometric step along the l_inf steepest direction, kept evading
        xi = max(hi, 1 / 255) / math.sqrt(it)
        moved = False
        for _ in range(step_tries):
            if spent() >= n_queries:
                break
            cand = (x_b + xi * g.sign()).clamp(0, 1)
            if evades([cand])[0]:
                x, moved = cand, True
                break
            xi /= 2
        if not moved:
            x = x_b
    return Result(True, float(target.verify(best_x)[0]), spent(), best_x,
                  {"linf_levels": best_levels, "trajectory": trajectory, "iterations": it})


def rays(target, n_queries: int = 1000, tile: int = 8, max_levels: int = 64, rng=None) -> Result:
    """RayS (Chen & Gu, KDD 2020) on the 8-bit grid: labels only, no starting clip.

    A direction is a sign pattern d on a coarse grid (``tile``), upsampled to the clip. Its radius is the smallest
    l_inf distance in gray levels at which x0 + r * d evades. The search flips the signs of ever smaller blocks of d
    (halves, quarters, ...) and keeps a flip only if the flipped direction evades one level below the best radius so
    far (one decision per block); only then does it binary-search the new radius. It thus keeps its gains, like
    Square and SimBA, but sees only decisions. Returns the closest evading clip found; ``extra`` holds its realized
    l_inf distance in gray levels (inf if nothing evaded up to ``max_levels``) and the trajectory
    ``[(queries, levels), ...]`` of improvements, as ``hsja`` does."""
    rng = rng or np.random.default_rng(0)
    torch = target._torch
    import torch.nn.functional as F
    x0 = target.x0
    t_len, ch, h, w = x0.shape
    gh, gw = max(1, h // tile), max(1, w // tile)
    q0 = target.queries
    spent = lambda: target.queries - q0

    def point(d, lv):
        u = F.interpolate(d.view(1, t_len * ch, gh, gw), size=(h, w), mode="nearest").view(t_len, ch, h, w).to(x0)
        return (x0 + (lv / 255) * u).clamp(0, 1)

    def evades(d, lv):
        return bool(target.scores([point(d, lv)])[0] < target.tau)

    def radius(d, hi):
        """Smallest level in [1, hi] at which direction d evades, given that it evades at hi."""
        lo = 0
        while hi - lo > 1 and spent() < n_queries:
            mid = (lo + hi) // 2
            if evades(d, mid):
                hi = mid
            else:
                lo = mid
        return hi

    d = torch.ones(t_len * ch * gh * gw, dtype=torch.float32)
    best = radius(d, max_levels) if evades(d, max_levels) else math.inf
    trajectory = [(spent(), best)] if math.isfinite(best) else []
    n, k = d.numel(), 0
    while spent() < n_queries and (not math.isfinite(best) or best > 1):
        size = max(1, math.ceil(n / 2 ** k))
        for j in rng.permutation(math.ceil(n / size)):
            if spent() >= n_queries or (math.isfinite(best) and best <= 1):
                break
            cand = d.clone()
            cand[j * size:(j + 1) * size] *= -1
            hi = best - 1 if math.isfinite(best) else max_levels
            if not evades(cand, hi):
                continue
            d, best = cand, radius(cand, hi)
            trajectory.append((spent(), best))
        k = k + 1 if size > 1 else 0                      # restart from whole-direction flips once blocks are single
    x = point(d, best) if math.isfinite(best) else x0
    return Result(math.isfinite(best), float(target.verify(x)[0]), spent(), x,
                  {"linf_levels": best, "trajectory": trajectory, "iterations": k})
