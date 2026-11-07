"""First-order attacks: PGD and APGD on the differentiable score (exact, BPDA-identity or surrogate).

Both minimize the differentiable score inside the l_inf ball and check the REALIZED score every
`check_every` iterations and at the end; the run stops at the first realized evasion. Restart 0
starts at the clean clip; later restarts start uniformly at random in the ball.
APGD follows Croce & Hein (ICML 2020): momentum 0.75, step size 2 eps halved at checkpoints when
progress stalls, restart from the best point; here the loss is the score itself.
"""
from __future__ import annotations

import math

import numpy as np

from phantom.attacks.result import Result, project


def _start(target, eps, restart, rng):
    x0 = target.x0
    if restart == 0:
        return x0.clone()
    torch = target._torch
    gen = torch.Generator(device="cpu").manual_seed(int(rng.integers(2**31)))
    u = (torch.rand(tuple(x0.shape), generator=gen) * 2 - 1).to(x0.device) * eps
    return project(x0 + u, x0, eps)


def pgd(target, eps: float, steps: int = 100, restarts: int = 5, step_size: float = None,
        check_every: int = 10, eot: int = 0, eot_sigma: float = 1 / 255, rng=None) -> Result:
    rng = rng or np.random.default_rng(0)
    alpha = step_size if step_size is not None else eps / 4
    q0, best = target.queries, Result(False, math.inf, 0)
    for r in range(restarts):
        x = _start(target, eps, r, rng)
        for i in range(1, steps + 1):
            g = target.grad(x, eot=eot, eot_sigma=eot_sigma, rng=rng)
            x = project(x - alpha * g.sign(), target.x0, eps)
            if i % check_every == 0 or i == steps:
                s = target.score(x)
                if s < best.score:
                    best = Result(False, s, 0, x.clone())
                if s < target.tau:
                    return Result(True, s, target.queries - q0, x.clone(), {"restart": r, "step": i})
    best.queries = target.queries - q0
    return best


def _checkpoints(steps: int):
    p = [0.0, 0.22]
    while p[-1] < 1:
        p.append(p[-1] + max(p[-1] - p[-2] - 0.03, 0.06))
    return sorted({int(math.ceil(q * steps)) for q in p[1:] if q <= 1})


def apgd(target, eps: float, steps: int = 100, restarts: int = 5, check_every: int = 10,
         eot: int = 0, eot_sigma: float = 1 / 255, rng=None, rho: float = 0.75,
         alpha: float = 0.75) -> Result:
    rng = rng or np.random.default_rng(0)
    torch = target._torch
    x0 = target.x0
    q0, best = target.queries, Result(False, math.inf, 0)

    def loss(x):
        with torch.no_grad():
            return float(target.differentiable_score(x.unsqueeze(0))[0])

    checks = _checkpoints(steps)
    for r in range(restarts):
        x_prev = _start(target, eps, r, rng)
        f_prev = loss(x_prev)
        eta = 2 * eps
        x = project(x_prev - eta * target.grad(x_prev, eot, eot_sigma, rng).sign(), x0, eps)
        f_x = loss(x)
        x_best, f_best = (x, f_x) if f_x < f_prev else (x_prev, f_prev)
        last_check, n_improved, eta_at_check, f_best_at_check = 0, int(f_x < f_prev), eta, f_best
        for k in range(1, steps):
            z = project(x - eta * target.grad(x, eot, eot_sigma, rng).sign(), x0, eps)
            x_new = project(x + alpha * (z - x) + (1 - alpha) * (x - x_prev), x0, eps)
            f_new = loss(x_new)
            n_improved += int(f_new < f_x)
            x_prev, x, f_x = x, x_new, f_new
            if f_new < f_best:
                x_best, f_best = x_new.clone(), f_new
            if (k + 1) % check_every == 0 or k == steps - 1:
                s = target.score(x_best)
                if s < best.score:
                    best = Result(False, s, 0, x_best.clone())
                if s < target.tau:
                    return Result(True, s, target.queries - q0, x_best.clone(), {"restart": r, "step": k + 1})
            if k + 1 in checks:
                window = k + 1 - last_check
                stalled = n_improved < rho * window
                frozen = eta == eta_at_check and f_best == f_best_at_check
                if stalled or frozen:
                    eta /= 2
                    x = x_best.clone()
                last_check, n_improved, eta_at_check, f_best_at_check = k + 1, 0, eta, f_best
    best.queries = target.queries - q0
    return best
