"""Perceptual metrics: identical clips are perfect, a perturbation lowers every score."""
from __future__ import annotations

import math

import numpy as np

from phantom import clips, perceptual


def test_psnr_ssim_vmaf_order_identical_and_perturbed():
    a = clips.synthetic_clip(t=11, size=128, seed=0, speed=2.0)
    rng = np.random.default_rng(0)
    b = np.clip(a.astype(int) + rng.integers(-8, 9, size=a.shape), 0, 255).astype(np.uint8)
    assert math.isinf(perceptual.psnr(a, a)) and 25 < perceptual.psnr(b, a) < 40
    same, noisy = perceptual.ffmpeg_quality(a, a), perceptual.ffmpeg_quality(b, a)
    assert abs(same["ssim"] - 1.0) < 1e-6 and noisy["ssim"] < same["ssim"]
    assert same["vmaf"] > 90 and noisy["vmaf"] < same["vmaf"]
