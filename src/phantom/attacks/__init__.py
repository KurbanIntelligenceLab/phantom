"""Attack families (paper P7) behind one signature, ``run(target, eps, rng=None) -> Result``.

``FAMILIES`` fixes each family at the protocol's budget (P6): PGD 100 steps; APGD 100 iterations
x 5 restarts, also with EOT over 8 noise samples (gradient smoothing, the X7 ablation); Square,
SimBA-DCT and NES at 1,000 queries. HopSkipJump (5,000 queries) needs an evading start clip, so
drivers call ``hsja`` directly and map its distance with ``cost_from_distance``. ``pgd_rand`` is
the control for BPDA: PGD's loop along random directions; ``pgd_final`` checks the realized
detector only once, on the final iterate (X14). Query-matched controls: ``random_iid`` (1,000
independent random draws, no accumulation) and ``pgd_many`` (PGD checked at every iterate, 1,000
checks). Contracts:
``target.Target`` (what an attack observes), ``result.Result`` (what it returns), ``sweep``
(cost-to-evade over the budget grid).
"""
import math

import numpy as np

from phantom import config

from phantom.attacks.decision import hsja, rays
from phantom.attacks.first_order import apgd, pgd
from phantom.attacks.result import Result, project
from phantom.attacks.sweep import cost_from_distance, cost_to_evade
from phantom.attacks.target import Target
from phantom.attacks.zeroth_order import nes, simba_dct, square

FAMILIES = {
    "pgd": lambda target, eps, rng=None: pgd(target, eps, steps=100, restarts=1, rng=rng),
    "apgd": lambda target, eps, rng=None: apgd(target, eps, steps=100, restarts=5, rng=rng),
    "apgd_eot": lambda target, eps, rng=None: apgd(target, eps, steps=100, restarts=5, eot=8, rng=rng),
    "square": lambda target, eps, rng=None: square(target, eps, n_queries=1000, rng=rng),
    "simba": lambda target, eps, rng=None: simba_dct(target, eps, n_queries=1000, rng=rng),
    "nes": lambda target, eps, rng=None: nes(target, eps, n_queries=1000, rng=rng),
    # larger NES budgets for the pre-specified test of the lottery law (review R2, 2026-10-11)
    "nes_5k": lambda target, eps, rng=None: nes(target, eps, n_queries=5000, rng=rng),
    "nes_10k": lambda target, eps, rng=None: nes(target, eps, n_queries=10000, rng=rng),
    # ten times the queries for the searches that keep their gains: are 1,000 queries converged? (2026-10-28)
    "square_10k": lambda target, eps, rng=None: square(target, eps, n_queries=10000, rng=rng),
    "simba_10k": lambda target, eps, rng=None: simba_dct(target, eps, n_queries=10000, rng=rng),
}
FIRST_ORDER = ("pgd", "apgd", "apgd_eot")


def square_prior(target, eps, rng=None, prior_p: float = 0.5):
    """Square guided by the target's own differentiable gradient at the clean clip (X12)."""
    return square(target, eps, n_queries=1000, rng=rng, prior=target.grad(target.x0), prior_p=prior_p)


FAMILIES["square_prior"] = square_prior


class RandomDirection:
    """The target with its gradient replaced by fresh Gaussian noise at every call (seeded): the
    control for BPDA, a first-order loop whose direction carries no information about the detector.
    Queries, realized scoring and tau are the wrapped target's."""

    def __init__(self, target, rng):
        self._target, self._rng = target, rng

    def __getattr__(self, name):
        return getattr(self._target, name)

    def grad(self, x, *args, **kwargs):
        torch = self._target._torch
        gen = torch.Generator(device="cpu").manual_seed(int(self._rng.integers(2**31)))
        return torch.randn(tuple(x.shape), generator=gen, dtype=x.dtype).to(x.device)


def pgd_rand(target, eps, rng=None):
    """PGD's exact loop (100 steps, a realized check every 10) along random directions (X14)."""
    rng = rng or np.random.default_rng(0)
    return pgd(RandomDirection(target, rng), eps, steps=100, restarts=1, rng=rng)


FAMILIES["pgd_rand"] = pgd_rand


class NegatedGradient:
    """The target with its (proxy) gradient negated: the sign sanity check of a proxy (review 8b.1).
    If PGD along -g beats PGD along g, the proxy points uphill, by construction or by a convention bug."""

    def __init__(self, target):
        self._target = target

    def __getattr__(self, name):
        return getattr(self._target, name)

    def grad(self, x, *args, **kwargs):
        return -self._target.grad(x, *args, **kwargs)


def pgd_neg(target, eps, rng=None):
    """PGD's exact loop (100 steps, a realized check every 10) along the negated gradient."""
    return pgd(NegatedGradient(target), eps, steps=100, restarts=1, rng=rng)


FAMILIES["pgd_neg"] = pgd_neg


class MixedDirection:
    """The target with its (proxy) gradient's sign blended with Gaussian noise: w sign(g) + (1 - w) n, n ~ N(0, 1),
    with n redrawn every `every` calls (PGD's check interval) and held in between. Within a segment PGD reaches the
    dense corner sign(w sign(g) + (1 - w) n) of the ball, so every realized check is a fresh draw of the mixed step that
    the slope probe measures, and w dials the shift between the random twin (w = 0) and the proxy (w = 1): the
    dose-response test of the shifted-lottery law (review R2, 2026-10-11). Noise redrawn at every step would instead
    make a biased random walk, which amplifies a weak bias beyond the one-step probe."""

    def __init__(self, target, w, rng, every: int = 10):
        self._target, self._w, self._rng, self._every = target, float(w), rng, int(every)
        self._calls, self._n = 0, None

    def __getattr__(self, name):
        return getattr(self._target, name)

    def grad(self, x, *args, **kwargs):
        torch = self._target._torch
        g = self._target.grad(x, *args, **kwargs) if self._w > 0 else torch.zeros_like(x)
        if self._n is None or self._calls % self._every == 0:
            gen = torch.Generator(device="cpu").manual_seed(int(self._rng.integers(2**31)))
            self._n = torch.randn(tuple(x.shape), generator=gen, dtype=x.dtype).to(x.device)
        self._calls += 1
        return self._w * torch.sign(g) + (1 - self._w) * self._n


def _pgd_mix(w):
    def run(target, eps, rng=None):
        """PGD's exact loop (100 steps, a realized check every 10) along the mixed direction."""
        rng = rng or np.random.default_rng(0)
        return pgd(MixedDirection(target, w, rng, every=10), eps, steps=100, restarts=1, rng=rng)
    return run


MIX_WEIGHTS = (0, 1, 3, 7, 10, 12, 20, 30, 40)   # percent; pgd_mix<k> follows w = k / 100 (0: its own random twin)
for _k in MIX_WEIGHTS:
    FAMILIES[f"pgd_mix{_k}"] = _pgd_mix(_k / 100)
# the poor-proxy control (review 2026-11-03): an exact gradient diluted until its shift is as small as our motion-vector
# proxies' (about 1 noise unit), on the differentiable detectors; pgd_mix0p2 is w = 0.2 / 100
for _k in (0.2, 0.5):
    FAMILIES[f"pgd_mix{_k:g}".replace(".", "p")] = _pgd_mix(_k / 100)


def pgd_final(target, eps, rng=None):
    """PGD as common tooling runs it (e.g. torchattacks): 100 steps, one restart, and the realized
    detector checked once, on the final iterate (X14: how the number of checks sets the verdict)."""
    return pgd(target, eps, steps=100, restarts=1, check_every=100, rng=rng)


FAMILIES["pgd_final"] = pgd_final


def random_iid(target, eps, rng=None, n_queries: int = 1000, batch: int = 16):
    """Query-matched control for random search: n_queries independent dense random-sign perturbations
    x0 + eps * s, s in {-1, 1}^d, each realized and checked, with no accumulation between draws. It
    spends random search's query budget on pure sampling, so (random search - random_iid) isolates the
    value of accumulating small improvements (review 8b.3)."""
    rng = rng or np.random.default_rng(0)
    torch = target._torch
    x0 = target.x0
    q0, best = target.queries, Result(False, math.inf, 0)
    while target.queries - q0 < n_queries:
        k = min(batch, n_queries - (target.queries - q0))
        xs = []
        for _ in range(k):
            gen = torch.Generator(device="cpu").manual_seed(int(rng.integers(2**31)))
            s = (torch.randint(0, 2, tuple(x0.shape), generator=gen) * 2 - 1).to(x0)
            xs.append((x0 + eps * s).clamp(0, 1))
        sc = np.asarray(target.scores(xs), float)
        i = int(np.argmin(sc))
        if sc[i] < best.score:
            best = Result(False, float(sc[i]), 0, xs[i].clone())
        hit = np.nonzero(sc < target.tau)[0]
        if len(hit):
            j = int(hit[0])
            return Result(True, float(sc[j]), target.queries - q0, xs[j].clone())
    best.queries = target.queries - q0
    return best


FAMILIES["random_iid"] = random_iid


def pgd_many(target, eps, rng=None):
    """Query-matched PGD: the realized detector checked at every iterate, 10 restarts x 100 steps =
    1,000 checks, as many as random search's queries (review 8b.3; pgd checks 10, apgd 50)."""
    return pgd(target, eps, steps=100, restarts=10, check_every=1, rng=rng)


FAMILIES["pgd_many"] = pgd_many


class BlockSignRandom:
    """The target with its (proxy) gradient multiplied by a fixed random sign per 16 x 16 macroblock
    and frame (drawn once per attack run, shared by the channels): the spatial structure of the
    gradient inside each block is kept, its direction at the block level is randomized. Control for
    "structure, not slope" (direction-vs-structure, review 8b.7)."""

    def __init__(self, target, rng, block: int = config.MB):
        self._target, self._rng, self._block, self._mask = target, rng, block, None

    def __getattr__(self, name):
        return getattr(self._target, name)

    def grad(self, x, *args, **kwargs):
        torch = self._target._torch
        g = self._target.grad(x, *args, **kwargs)
        if self._mask is None:
            t_len, _, h, w = x.shape
            b = self._block
            signs = self._rng.choice([-1.0, 1.0], size=(t_len, 1, -(-h // b), -(-w // b)))
            m = np.repeat(np.repeat(signs, b, axis=2), b, axis=3)[:, :, :h, :w]
            self._mask = torch.from_numpy(m).to(device=x.device, dtype=x.dtype)
        return g * self._mask


def pgd_blockrand(target, eps, rng=None):
    """PGD's exact loop (100 steps, 10 realized checks) along the block-sign-randomized gradient."""
    rng = rng or np.random.default_rng(0)
    return pgd(BlockSignRandom(target, rng), eps, steps=100, restarts=1, rng=rng)


FAMILIES["pgd_blockrand"] = pgd_blockrand


def pgd_rand_many(target, eps, rng=None):
    """The random-direction twin of pgd_many: PGD's loop along fresh random directions with every
    iterate checked, 10 restarts x 100 steps = 1,000 checks (review 8b.3, matched checks)."""
    rng = rng or np.random.default_rng(0)
    return pgd(RandomDirection(target, rng), eps, steps=100, restarts=10, check_every=1, rng=rng)


FAMILIES["pgd_rand_many"] = pgd_rand_many


def smooth_iid(target, eps, rng=None, n_queries: int = 1000, batch: int = 16, cell: int = 8):
    """random_iid with spatially smooth draws: x0 + eps * sign(F), F a Gaussian field drawn on a grid
    of `cell`-pixel cells per frame and bilinearly upsampled (correlation length ~ cell px), shared
    by the channels. The i.i.d. control with a proxy gradient's spatial statistics."""
    import torch.nn.functional as F
    rng = rng or np.random.default_rng(0)
    torch = target._torch
    x0 = target.x0
    t_len, ch, h, w = x0.shape
    q0, best = target.queries, Result(False, math.inf, 0)
    while target.queries - q0 < n_queries:
        k = min(batch, n_queries - (target.queries - q0))
        xs = []
        for _ in range(k):
            gen = torch.Generator(device="cpu").manual_seed(int(rng.integers(2**31)))
            coarse = torch.randn((t_len, 1, -(-h // cell) + 1, -(-w // cell) + 1), generator=gen)
            field = F.interpolate(coarse, size=(h, w), mode="bilinear", align_corners=False)
            s = torch.sign(field).expand(t_len, ch, h, w).to(x0)
            xs.append((x0 + eps * s).clamp(0, 1))
        sc = np.asarray(target.scores(xs), float)
        i = int(np.argmin(sc))
        if sc[i] < best.score:
            best = Result(False, float(sc[i]), 0, xs[i].clone())
        hit = np.nonzero(sc < target.tau)[0]
        if len(hit):
            j = int(hit[0])
            return Result(True, float(sc[j]), target.queries - q0 + j + 1 - k, xs[j].clone())
    best.queries = target.queries - q0
    return best


FAMILIES["smooth_iid"] = smooth_iid

def _square_patch(rng, shape, side):
    """One Square proposal's footprint: (frame, row, col) of a side x side patch and a sign per channel."""
    t_len, ch, h, w = shape
    side = min(max(int(side), 1), h - 1, w - 1)
    t, r, c = int(rng.integers(t_len)), int(rng.integers(0, h - side)), int(rng.integers(0, w - side))
    return t, r, c, side, rng.choice([-1.0, 1.0], size=(ch, 1, 1))


def _side(i, n_queries, h, w, p_init=0.2):
    from phantom.attacks.zeroth_order import square_schedule
    return int(round(math.sqrt(square_schedule(p_init, i, n_queries) * h * w)))


def nes_patch(target, eps, rng=None, n_queries: int = 1000, samples: int = 50):
    """NES in Square's basis: the gradient at the current point estimated from antithetic pairs of
    Square-like proposals (one patch of one frame moved by +-eps per channel, side from Square's
    schedule), followed by a sign step of eps/4 along the estimate, taken whether or not it helps. The
    realized detector is tested at each iterate (19 checks for 1,000 queries)."""
    rng = rng or np.random.default_rng(0)
    torch = target._torch
    x0 = target.x0
    t_len, ch, h, w = x0.shape
    pairs, alpha = max(1, samples // 2), eps / 4
    q0 = target.queries
    x, s = x0.clone(), target.score(x0)
    if s < target.tau:
        return Result(True, s, target.queries - q0, x)
    best = (s, x.clone())
    while target.queries - q0 + 2 * pairs + 1 <= n_queries:
        side = _side(target.queries - q0, n_queries, h, w)
        us = []
        for _ in range(pairs):
            t, r, c, sd, sg = _square_patch(rng, x0.shape, side)
            u = torch.zeros_like(x0)
            u[t, :, r:r + sd, c:c + sd] = torch.from_numpy(sg).to(x0)
            us.append(u)
        cands = [project(x + eps * u, x0, eps) for u in us] + [project(x - eps * u, x0, eps) for u in us]
        f = np.asarray(target.scores(cands), float)
        f = np.where(np.isfinite(f), f, np.nanmax(np.where(np.isfinite(f), f, np.nan)) if np.isfinite(f).any() else 0.0)
        g = sum(float(f[k] - f[pairs + k]) * us[k] for k in range(pairs))
        x = project(x - alpha * g.sign(), x0, eps)
        s = target.score(x)
        if s < best[0]:
            best = (s, x.clone())
        if s < target.tau:
            return Result(True, s, target.queries - q0, x)
    return Result(False, best[0], target.queries - q0, best[1])


FAMILIES["nes_patch"] = nes_patch


def oracle_iter(target, eps, rng=None, n_queries: int = 1000, per_round: int = 99, k: int = 10):
    """Iterated estimate-then-step: each round scores `per_round` Square proposals at the current point
    (one patch of one frame set to x0 +- eps per channel, side from Square's schedule) and applies the k
    most improving, disjoint ones jointly as the next point, whether or not the joint step helps. Like a
    search that keeps its gains it measures gains where it is; unlike it, it steps along the estimate
    instead of keeping only what was realized. Every realized query counts as a check."""
    rng = rng or np.random.default_rng(0)
    torch = target._torch
    x0 = target.x0
    t_len, ch, h, w = x0.shape
    q0 = target.queries
    x, s = x0.clone(), target.score(x0)
    if s < target.tau:
        return Result(True, s, target.queries - q0, x)
    best = (s, x.clone())
    while target.queries - q0 + per_round + 1 <= n_queries:
        side = _side(target.queries - q0, n_queries, h, w)
        props = [_square_patch(rng, x0.shape, side) for _ in range(per_round)]
        xs = []
        for t, r, c, sd, sg in props:
            xp = x.clone()
            xp[t, :, r:r + sd, c:c + sd] = (x0[t, :, r:r + sd, c:c + sd] + eps * torch.from_numpy(sg).to(x0)).clamp(0, 1)
            xs.append(xp)
        f = np.asarray(target.scores(xs), float)
        hit = np.nonzero(f < target.tau)[0]
        if len(hit):
            j = int(hit[0])
            return Result(True, float(f[j]), target.queries - q0, xs[j])
        kept = []
        for j in (int(i) for i in np.argsort(f) if np.isfinite(f[i]) and f[i] < s):
            t, r, c, sd, _ = props[j]
            if all(t != props[q][0] or r + sd <= props[q][1] or props[q][1] + props[q][3] <= r
                   or c + sd <= props[q][2] or props[q][2] + props[q][3] <= c for q in kept):
                kept.append(j)
            if len(kept) == k:
                break
        for j in kept:
            t, r, c, sd, sg = props[j]
            x[t, :, r:r + sd, c:c + sd] = (x0[t, :, r:r + sd, c:c + sd] + eps * torch.from_numpy(sg).to(x0)).clamp(0, 1)
        s = target.score(x)
        if s < best[0]:
            best = (s, x.clone())
        if s < target.tau:
            return Result(True, s, target.queries - q0, x)
    return Result(False, best[0], target.queries - q0, best[1])


FAMILIES["oracle_iter"] = oracle_iter

__all__ = ["FAMILIES", "FIRST_ORDER", "Target", "Result", "project", "pgd", "apgd", "square", "rays",
           "simba_dct", "nes", "hsja", "cost_to_evade", "cost_from_distance"]


class FrameMasked:
    """The target with its gradient zeroed outside a fixed set of frames (``mask`` [T, 1, 1, 1]): a first-order
    loop started at the clean clip then only ever changes those frames (the frame-sparse threat, E19)."""

    def __init__(self, target, mask):
        self._target, self._mask = target, mask

    def __getattr__(self, name):
        return getattr(self._target, name)

    def grad(self, x, *args, **kwargs):
        return self._target.grad(x, *args, **kwargs) * self._mask


def pgd_sparse(target, eps, rng=None, k: int = 3):
    """Frame-sparse PGD (E19): 100 steps on the k frames whose clean-clip gradient has the largest l_1 norm, the
    other frames untouched; run with larger budgets (e.g. 8 and 16 per 255) than the dense attacks."""
    rng = rng or np.random.default_rng(0)
    g0 = target.grad(target.x0)
    top = g0.abs().flatten(1).sum(1).topk(min(k, g0.shape[0])).indices
    mask = target._torch.zeros((g0.shape[0], 1, 1, 1), device=g0.device, dtype=g0.dtype)
    mask[top] = 1
    return pgd(FrameMasked(target, mask), eps, steps=100, restarts=1, rng=rng)


FAMILIES["pgd_sparse3"] = pgd_sparse
FAMILIES["pgd_sparse1"] = lambda target, eps, rng=None: pgd_sparse(target, eps, rng=rng, k=1)
# convergence check (E17): ten times PGD's steps, one restart, realized check every 10 steps
FAMILIES["pgd_1000"] = lambda target, eps, rng=None: pgd(target, eps, steps=1000, restarts=1, rng=rng)
FIRST_ORDER = FIRST_ORDER + ("pgd_sparse3", "pgd_sparse1", "pgd_1000")
