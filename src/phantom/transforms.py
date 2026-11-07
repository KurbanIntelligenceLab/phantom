"""Random input transforms in front of a detector (paper X11: randomized canonicalization and
platform transcodes), and the expectation-over-transformation target that attacks them.

A transform maps a realized uint8 clip ``[T, H, W, 3]`` to another one. ``random_transform(kind,
rng)`` draws one from a named family:
  canon      randomized canonicalization (a defense): re-encode with CRF ~ U{18..28} and resize by
             s ~ U[0.96, 1.04] and back to the canonical size;
  platform   a platform-like transcode the clip may pass through after the attack: CRF 28 and a
             downscale to 360 px and back (the canonical detector then re-encodes as usual).
``EotTarget`` wraps a ``Target``: every query of a clip x scores the mean realized score of the
transformed clips T_1(x), ..., T_K(x) (EOT over the transform), so the unchanged attacks optimize
the expected score. The K transforms are drawn from a generator seeded by the realized clip's bytes
(common random numbers): a query is a deterministic function of the clip, so an attack's claimed
evasion re-verifies exactly. ``evasion_rate(x, n)`` draws n fresh, independent transforms (a
separate stream) and returns the share under which x evades: the survival of an evasion.
Queries count every transformed scoring.
"""
from __future__ import annotations

import hashlib
import math
from typing import Callable

import numpy as np

from phantom import clips, codec, config


def _resize(u8: np.ndarray, side: int) -> np.ndarray:
    import cv2
    return np.stack([cv2.resize(f, (side, side), interpolation=cv2.INTER_AREA if side < f.shape[0]
                                else cv2.INTER_LINEAR) for f in u8])


def canon(u8: np.ndarray, crf: int, scale: float) -> np.ndarray:
    side = int(round(config.SIZE * scale / 2)) * 2
    out = codec.roundtrip(_resize(u8, side), crf=crf)
    return _resize(out, config.SIZE)


def platform(u8: np.ndarray) -> np.ndarray:
    return _resize(codec.roundtrip(_resize(u8, 360), crf=28), config.SIZE)


def random_transform(kind: str, rng: np.random.Generator) -> Callable:
    if kind == "canon":
        crf, scale = int(rng.integers(18, 29)), float(rng.uniform(0.96, 1.04))
        return lambda u8: canon(u8, crf, scale)
    if kind == "platform":
        return platform
    raise KeyError(kind)


class EotTarget:
    """A Target whose every query is the mean realized score over K random transforms."""

    def __init__(self, target, kind: str, k: int = 4, seed: int = 0):
        self.t, self.kind, self.k, self.seed = target, kind, k, seed
        self.fresh = np.random.default_rng([seed, 1])
        self.x0, self.tau, self._torch = target.x0, target.tau, target._torch
        self.x0_u8 = target.x0_u8
        self.queries = 0

    def _scores_u8(self, u8s):
        prepared = [self.t.pipe.prepare(u8) for u8 in u8s]
        return np.array([self.t._from_u8(p) for p in prepared])

    def _expected(self, u8) -> float:
        rng = np.random.default_rng([self.seed, int(hashlib.sha1(u8.tobytes()).hexdigest()[:12], 16)])
        s = self._scores_u8([random_transform(self.kind, rng)(u8) for _ in range(self.k)])
        return float(np.mean(s)) if np.isfinite(s).all() else math.inf

    def score(self, x) -> float:
        self.queries += self.k
        return self._expected(clips.realize(x))

    def scores(self, xs):
        return np.array([self.score(x) for x in xs])

    def evades(self, x) -> bool:
        return self.score(x) < self.tau

    def evasion_rate(self, x, n: int = 16) -> float:
        u8 = clips.realize(x)
        s = self._scores_u8([random_transform(self.kind, self.fresh)(u8) for _ in range(n)])
        return float(np.mean(s < self.tau))

    def verify(self, x):
        u8 = clips.realize(x)
        return self._expected(u8), clips.linf_levels(u8, self.t.x0_u8)

    def grad(self, x, *args, **kwargs):
        return self.t.grad(x, *args, **kwargs)

    def differentiable_score(self, x):
        return self.t.differentiable_score(x)

    def close(self):
        self.t.close()


__all__ = ["canon", "platform", "random_transform", "EotTarget"]
