"""Perturbations for training a learned surrogate of a detector near real clips (review 8b.1, E3/E4).

``perturb(x_u8, kind, level, seed)`` returns a realized 8-bit clip, deterministic in its arguments,
so a training set stores only (clip, kind, level, seed) and regenerates the pixels on the fly.
``SPECS`` is the per-clip menu: the clean clip and nine perturbations of the kinds an attacker's
search visits (dense random signs, Square-like patches, smooth noise) at 1 to 4 gray levels.
"""
from __future__ import annotations

import numpy as np

SPECS = (("clean", 0), ("sign", 1), ("sign", 2), ("sign", 4), ("patch", 1), ("patch", 2), ("patch", 4),
         ("uniform", 4), ("smooth", 2), ("mixed", 2))


def perturb(x_u8: np.ndarray, kind: str, level: int, seed: int) -> np.ndarray:
    """``x_u8`` [T, H, W, 3] uint8 -> a perturbed copy with l_inf distance at most ``level`` gray levels."""
    if kind == "clean" or level == 0:
        return x_u8.copy()
    rng = np.random.default_rng(seed)
    t, h, w, c = x_u8.shape
    x = x_u8.astype(np.int16)
    if kind == "sign":                                           # dense random signs (the p measurement)
        d = rng.choice(np.array([-level, level], np.int16), size=x.shape)
    elif kind == "uniform":                                      # dense integer noise in [-level, level]
        d = rng.integers(-level, level + 1, size=x.shape, dtype=np.int16)
    elif kind == "patch":                                        # Square-like: a few square patches
        d = np.zeros(x.shape, np.int16)
        for _ in range(int(rng.integers(1, 6))):
            side = int(rng.integers(max(8, h // 32), max(9, h // 4)))
            f, r, cc = int(rng.integers(t)), int(rng.integers(0, h - side)), int(rng.integers(0, w - side))
            d[f, r:r + side, cc:cc + side, :] = rng.choice([-level, level], size=(1, 1, c))
    elif kind == "smooth":                                       # low-frequency noise, upsampled blocks
        coarse = rng.choice(np.array([-level, level], np.int16), size=(t, h // 32, w // 32, c))
        d = np.repeat(np.repeat(coarse, 32, axis=1), 32, axis=2)
    elif kind == "mixed":                                        # half the frames dense, half patches
        d = perturb(x_u8, "sign", level, seed + 1).astype(np.int16) - x
        keep = rng.random(t) < 0.5
        d[keep] = (perturb(x_u8, "patch", level, seed + 2).astype(np.int16) - x)[keep]
    else:
        raise ValueError(f"unknown perturbation kind {kind!r}")
    return np.clip(x + d, 0, 255).astype(np.uint8)


__all__ = ["SPECS", "perturb"]
