"""LPIPS and temporal flicker (load AlexNet and RAFT weights: cluster selftest only)."""
from __future__ import annotations

import numpy as np

from phantom import clips, perceptual

NEEDS_MODELS = True


def test_lpips_and_tof_are_zero_for_identical_and_grow_with_noise():
    a = clips.synthetic_clip(t=11, size=256, seed=1, speed=4.0)
    rng = np.random.default_rng(1)
    b = np.clip(a.astype(int) + rng.integers(-16, 17, size=a.shape), 0, 255).astype(np.uint8)
    assert perceptual.lpips_video(a, a) < 1e-6 < perceptual.lpips_video(b, a)
    assert perceptual.tof(a, a) < 1e-6 < perceptual.tof(b, a)
