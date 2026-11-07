"""Toy pipelines with known answers for the attack tests (no models, tiny clips).

* ``LinearToy``: score = w . x over the realized pixels. The l_inf-optimal evasion is
  x0 - eps * sign(w), so ``optimal_budget`` (the smallest integer budget that can evade) is
  known in closed form: no attack may evade below it, and exact first-order attacks hit it.
* ``StepToy``: the same score on pixels quantized to 16-level steps. It is piecewise constant,
  so its exact gradient is zero almost everywhere (gradient attacks cannot move it); with every
  pixel on a step edge (``edge_clip``) a one-level push in either direction never raises the
  score, and a random one-level perturbation evades it: phantom robustness by construction.
"""
from __future__ import annotations

import numpy as np

from phantom import clips
from phantom.pipelines import Pipeline

STEP = 16


class LinearToy(Pipeline):
    name, kind, dim = "linear_toy", "differentiable", 1

    def __init__(self, shape=(4, 3, 16, 16), seed: int = 0, device: str = "cpu"):
        super().__init__(device)
        import torch
        self.w = torch.from_numpy(np.random.default_rng(seed).normal(size=shape))

    def _score_u8(self, u8):
        return np.array([float((clips.to_tensor(u8).double() * self.w).sum())])

    def from_prepared(self, u8):
        return self._score_u8(u8)

    def differentiable(self, x):
        return (x.double() * self.w).flatten(1).sum(1, keepdim=True)

    def optimal_budget(self, x0_u8, tau: float) -> int:
        """Smallest integer budget b with s(x0) - b / 255 * ||w||_1 < tau (no clipping at [0, 1])."""
        gap = float(self._score_u8(x0_u8)[0]) - tau
        return int(np.floor(gap / (float(self.w.abs().sum()) / 255))) + 1


class StepToy(LinearToy):
    name = "step_toy"

    def from_prepared(self, u8):
        return self._score_u8((u8 // STEP) * STEP)

    def differentiable(self, x):
        import torch
        return super().differentiable(torch.floor(x * 255 / STEP) * STEP / 255)

    def edge_clip(self, seed: int = 0) -> np.ndarray:
        """Pixels with w > 0 at the bottom of a step, w < 0 at the top: a one-level move either
        lowers the score by a whole step or leaves it unchanged."""
        rng = np.random.default_rng(seed)
        steps = rng.integers(4, 12, size=tuple(self.w.shape)) * STEP
        u8 = np.where(self.w.numpy() > 0, steps, steps + STEP - 1).astype(np.uint8)
        return np.ascontiguousarray(u8.transpose(0, 2, 3, 1))


def mid_gray_clip(shape=(4, 3, 16, 16), seed: int = 0) -> np.ndarray:
    """uint8 [T, H, W, 3] with every pixel in [64, 192], so budgets up to 32 levels never clip."""
    t, c, h, w = shape
    return np.random.default_rng(seed).integers(64, 193, size=(t, h, w, c)).astype(np.uint8)
