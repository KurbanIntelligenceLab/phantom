"""What an attack may observe about one flagged clip.

Contract
--------
* ``score(x)`` is ONE query: the float clip ``x`` ``[T, 3, H, W]`` in [0, 1] is realized (rounded
  to 8 bits), passed through the pipeline's exact realized path and the readout. A clip the
  pipeline cannot featurize (e.g. too few frames with motion) scores +inf: it is never counted as
  an evasion. Every query increments ``queries``.
* ``scores(xs)`` queries a batch; the CPU-side ``prepare`` step runs in a thread pool, so codec
  queries proceed in parallel.
* ``evades(x) == score(x) < tau``.
* ``verify(x)`` -> (realized score, realized l_inf distance to the clean clip in gray levels).
  It is NOT counted: it re-checks what an attack returns and never guides an attack.
* ``grad(x)`` is the gradient of the DIFFERENTIABLE score (exact, identity-BPDA or surrogate,
  whatever the pipeline exposes) with respect to x; with ``eot > 0`` it averages over that many
  copies of x perturbed by uniform noise of half-width ``eot_sigma`` (gradient smoothing).
  ``grad`` does not count as a query: first-order attacks are compared by budget, not queries.
  Where the differentiable path gives no gradient (e.g. a surrogate with no motion to work on),
  ``grad`` is zero: a first-order attack then makes no progress, as BPDA would.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Sequence

import numpy as np

from phantom import clips


class Target:
    def __init__(self, pipe, readout, tau: float, clip_u8: np.ndarray, workers: int = 1):
        import torch
        self.pipe, self.readout, self.tau = pipe, readout, float(tau)
        self.x0_u8 = np.asarray(clip_u8, dtype=np.uint8)
        self.x0 = clips.to_tensor(self.x0_u8).to(pipe.device)
        self.queries = 0
        self.failed_queries = 0
        self._pool = ThreadPoolExecutor(workers) if workers > 1 else None
        self._torch = torch

    # ---- queries ---------------------------------------------------------------------------
    def _prepare(self, u8):
        """pipe.prepare, except that an input whose encode yields no usable bitstream (codec.EncodeError,
        rare and input-specific; the input is saved for diagnosis) is scored as not evading."""
        from phantom.codec import EncodeError
        try:
            return self.pipe.prepare(u8)
        except EncodeError as e:
            self.failed_queries += 1
            print(f"WARNING query {self.queries}: {e}; scored as not evading", flush=True)
            return None

    def _from_u8(self, prepared) -> float:
        if prepared is None:
            return math.inf
        f = self.pipe.from_prepared(prepared)
        if f is None or not np.all(np.isfinite(np.nan_to_num(f, nan=0.0))):
            return math.inf
        return float(self.readout.score(f)[0])

    def score(self, x) -> float:
        self.queries += 1
        return self._from_u8(self._prepare(clips.realize(x)))

    def scores(self, xs: Sequence) -> np.ndarray:
        self.queries += len(xs)
        u8s = [clips.realize(x) for x in xs]
        prepared = list(self._pool.map(self._prepare, u8s)) if self._pool else [self._prepare(u) for u in u8s]
        return np.array([self._from_u8(p) for p in prepared])

    def evades(self, x) -> bool:
        return self.score(x) < self.tau

    def verify(self, x):
        u8 = clips.realize(x)
        return self._from_u8(self._prepare(u8)), clips.linf_levels(u8, self.x0_u8)

    # ---- gradients -------------------------------------------------------------------------
    def differentiable_score(self, x):
        """Differentiable score of a batch [B, T, 3, H, W] -> [B]."""
        feats = self.pipe.differentiable(x)
        return self.readout.score_torch(feats.to(self._torch.float64))

    def grad(self, x, eot: int = 0, eot_sigma: float = 1 / 255,
             rng: Optional[np.random.Generator] = None):
        torch = self._torch
        if eot > 0:
            gen = torch.Generator(device="cpu").manual_seed(int((rng or np.random.default_rng()).integers(2**31)))
            noise = (torch.rand((eot,) + tuple(x.shape), generator=gen) * 2 - 1) * eot_sigma
            batch = (x.detach().unsqueeze(0) + noise.to(x.device)).clamp_(0, 1)
        else:
            batch = x.detach().unsqueeze(0)
        batch.requires_grad_(True)
        s = self.differentiable_score(batch)
        if not s.requires_grad:
            return torch.zeros_like(x)
        (g,) = torch.autograd.grad(s.sum(), batch, allow_unused=True)
        return torch.zeros_like(x) if g is None else g.mean(0)

    def close(self) -> None:
        if self._pool:
            self._pool.shutdown()
