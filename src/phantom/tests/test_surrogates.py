"""S3 (soft motion search): known-answer displacement, fitting to a codec field, gradients."""
from __future__ import annotations

import numpy as np
import torch

from phantom import clips, codec
from phantom.surrogates import S3


def _pan(t=6, size=128, step=4, seed=0):
    rng = np.random.default_rng(seed)
    canvas = rng.integers(0, 256, size=(size, size + step * t, 3), dtype=np.uint8)
    # smooth the texture a little so block matching has a clear, unique minimum
    canvas = (canvas.astype(np.float32) + np.roll(canvas, 1, 0) + np.roll(canvas, 1, 1)) / 3
    return np.stack([canvas[:, k * step:k * step + size] for k in range(t)]).astype(np.uint8)


def test_soft_search_recovers_a_known_pan():
    s3 = S3(temp=0.005)
    dx, dy = s3.displacements(clips.to_tensor(_pan(step=4)))
    inner = slice(2, -2)                               # away from the replicate-padded border
    mag = torch.sqrt(dx[1:, inner, inner] ** 2 + dy[1:, inner, inner] ** 2)
    assert abs(float(mag.median()) - 4.0) < 0.5, f"median magnitude {float(mag.median()):.3f}"
    assert float(dx[0].abs().max()) == 0.0, "frame 0 is intra: no motion"


def test_fit_to_codec_field_and_gradients():
    u8 = clips.synthetic_clip(t=11, size=128, seed=1, speed=3.0)
    mv = codec.motion_field(u8)
    s3 = S3().fit(u8, mv)
    assert len(s3.offsets) == len(u8) and s3.offsets[0] == 0
    assert all(-4 <= o <= 4 for o in s3.offsets)
    assert tuple(s3.mask.shape) == mv.shape[:3]
    x = clips.to_tensor(u8).unsqueeze(0).requires_grad_(True)
    f = s3(x)
    assert f.shape == (1, 13)
    torch.nan_to_num(f).sum().backward()
    assert torch.isfinite(x.grad).all() and float(x.grad.abs().max()) > 0


def test_learned_surrogates_shapes_gradients_and_reload():
    import os
    import tempfile
    from phantom.surrogates import NETS, Learned
    x = torch.rand(2, 11, 3, 128, 128)
    for kind, make in NETS.items():
        net = make()
        y = net(x)
        assert y.shape == (2, 13), kind
        y.sum().backward()
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
            path = os.path.join(d, f"{kind}.pt")
            torch.save({"model": net.state_dict(), "mean": torch.arange(13.0), "std": torch.full((13,), 2.0)}, path)
            s = Learned(kind, path)
            big = torch.rand(1, 11, 3, 512, 512, requires_grad=True)
            f = s(big)
            assert f.shape == (1, 13) and f.dtype == torch.float64
            f.sum().backward()
            assert torch.isfinite(big.grad).all() and float(big.grad.abs().max()) > 0


def test_axis_scale_recovers_a_flipped_sign():
    """The proxy calibration finds codec ~ a * proxy per axis, including a sign flip (review 8b.1)."""
    import numpy as np
    from phantom.surrogates import _fit_axis_scale
    rng = np.random.default_rng(0)
    px, py = rng.normal(size=(11, 32, 32)), rng.normal(size=(11, 32, 32))
    support = rng.random((11, 32, 32)) > 0.3
    a = _fit_axis_scale(-2.0 * px, 0.5 * py, px, py, support)
    assert abs(a[0] + 2.0) < 1e-9 and abs(a[1] - 0.5) < 1e-9, a
