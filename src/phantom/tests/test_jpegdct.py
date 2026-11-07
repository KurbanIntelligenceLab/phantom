"""The JPEG stage of jpeg_dct: known answers, normalized histograms, the soft twin against the hard path,
gradients, the pipeline contract, and agreement with the coefficients a real JPEG (Pillow's libjpeg) stores.

Tiny clips only (2 frames of 32 x 32 or 64 x 64); no model weights.
"""
from __future__ import annotations

import io

import numpy as np
import torch

from phantom import jpegdct


def _clip(t=2, size=32, seed=0):
    """A smooth random texture in mid gray levels with a little noise (rarely clipped at 0 or 255)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / size
    out = np.empty((t, size, size, 3))
    for k in range(t):
        for c in range(3):
            f, ph = rng.uniform(0.5, 3.0, 4), rng.uniform(0, 2 * np.pi, 2)
            out[k, ..., c] = (128 + 50 * np.sin(2 * np.pi * (f[0] * xx + f[1] * yy) + ph[0])
                              + 30 * np.sin(2 * np.pi * (f[2] * xx - f[3] * yy) + ph[1]))
    out += rng.normal(0, 6, out.shape)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _soft_vs_hard(u8):
    """(largest distance of a soft coefficient to its integer, max abs feature difference) on x = u8 / 255."""
    hard = jpegdct.quantize(u8)
    x = torch.from_numpy(u8).permute(0, 3, 1, 2).float() / 255.0           # the attack's float clip
    soft = jpegdct.quantize_soft(x[None])[0]
    r = torch.sign(soft) * torch.floor(soft.abs() + 0.5)
    assert np.array_equal(r.numpy(), hard), "the soft path rounds to other integers than the realized path"
    gap = float((soft - r).abs().max())
    diff = float(np.abs(jpegdct.features_soft(soft).numpy() - jpegdct.features(hard)).max())
    return gap, diff


def test_tables_zigzag_and_dct():
    assert jpegdct.ZIGZAG[:10].tolist() == [0, 1, 8, 16, 9, 2, 3, 10, 17, 24]
    assert sorted(jpegdct.ZIGZAG.tolist()) == list(range(64))
    q50, q75 = jpegdct.tables(50), jpegdct.tables(75)
    assert np.array_equal(q50[0], jpegdct.LUMA_TABLE) and np.array_equal(q50[1], jpegdct.CHROMA_TABLE)
    assert q75[0, 0] == 8 and q75[1, 0] == 9 and np.array_equal(q75[1], q75[2])
    assert jpegdct.tables(1).max() == 255 and jpegdct.tables(100).min() == 1        # baseline clamp
    d = jpegdct.dct_matrix()
    assert np.abs(d @ d.T - np.eye(8)).max() < 1e-12


def test_constant_gray_has_only_dc():
    g = 100
    coefs = jpegdct.quantize(np.full((2, 32, 32, 3), g, np.uint8))
    assert coefs.shape == (2, 3, 4, 4, 64) and coefs.dtype == np.int32
    assert not coefs[..., 1:].any(), "a constant block has no AC energy"
    q = jpegdct.tables()[0, 0]
    assert (coefs[:, 0, ..., 0] == np.round(8 * (g - 128) / q)).all()           # DC = 8 (g - 128) / q
    assert not coefs[:, 1:, ..., 0].any(), "gray has no chroma"


def test_features_are_normalized_histograms():
    f = jpegdct.features(jpegdct.quantize(_clip(seed=1)))
    assert f.shape == (jpegdct.DIM,) == (1728,) and f.dtype == np.float64 and (f >= 0).all()
    h = f.reshape(3, 64, jpegdct.N_BINS)
    assert np.abs(h.sum(-1) - 1.0).max() < 1e-12
    big = np.zeros((1, 3, 2, 2, 64), np.int32)
    big[..., 5] = 10
    big[..., 6] = -7
    h = jpegdct.features(big).reshape(3, 64, jpegdct.N_BINS)
    assert (h[:, 5, -1] == 1).all() and (h[:, 6, 0] == 1).all() and (h[:, 0, jpegdct.BINS] == 1).all()


def test_soft_path_equals_hard_path_at_integers():
    coefs = jpegdct.quantize(_clip(seed=2))
    soft = jpegdct.features_soft(torch.from_numpy(coefs))
    assert soft.dtype == torch.float64 and float(np.abs(soft.numpy() - jpegdct.features(coefs)).max()) == 0.0
    gap, diff = _soft_vs_hard(np.full((2, 32, 32, 3), 77, np.uint8))          # every coefficient an integer
    print(f"  constant gray: cubic gap {gap:.2e}, max feature difference {diff:.2e}")
    assert gap < 1e-6 and diff < 1e-6


def test_soft_path_is_close_on_a_random_clip():
    gap, diff = _soft_vs_hard(_clip(seed=3))
    print(f"  random clip: cubic gap {gap:.4f}, max feature difference {diff:.4f}")
    assert gap <= 0.125 + 1e-9 and diff <= gap + 1e-12          # each coefficient moves at most |u - round(u)|^3


def test_gradients_are_finite_and_nonzero():
    torch.manual_seed(0)
    x = torch.rand(1, 2, 3, 32, 32, requires_grad=True)
    f = jpegdct.features_soft(jpegdct.quantize_soft(x))
    assert f.shape == (1, jpegdct.DIM) and f.dtype == torch.float64
    w = torch.randn(jpegdct.DIM, dtype=torch.float64)         # a linear readout (f.sum() is constant: 192)
    (f @ w).sum().backward()
    assert torch.isfinite(x.grad).all() and float(x.grad.abs().max()) > 0
    print(f"  gradient: max |g| {float(x.grad.abs().max()):.3e}, nonzero fraction {float((x.grad != 0).float().mean()):.3f}")


def test_pipeline_contract():
    from phantom import pipelines
    from phantom.surrogates import DiffJPEG, attach_djpeg
    pipe = pipelines.get("jpeg_dct", device="cpu")
    assert pipe.kind == "domain_changing" and pipe.dim == jpegdct.DIM and pipe.kind in pipelines.KINDS
    u8 = _clip(seed=4)
    f = pipe.realized(u8)
    assert f.dtype == np.float64 and np.array_equal(f, jpegdct.features(jpegdct.quantize(u8)))
    x = (torch.from_numpy(u8).permute(0, 3, 1, 2).float() / 255.0)[None].requires_grad_(True)
    try:
        pipe.differentiable(x)
        raise AssertionError("differentiable() must need an attached surrogate")
    except RuntimeError:
        pass
    s = attach_djpeg(pipe, u8, dataset="gvb", fold=0)
    assert isinstance(s, DiffJPEG) and s.quality == pipe.quality
    g = pipe.differentiable(x)
    assert g.shape == (1, pipe.dim) and g.dtype == torch.float64
    assert float(np.abs(g.detach().numpy()[0] - f).max()) <= 0.125


# ---- agreement with a real JPEG -------------------------------------------------------------------------------
def _stored_coefficients(data: bytes):
    """Quantized coefficients a baseline JPEG stores, for three components without subsampling (Pillow's
    subsampling=0): (int64 [3, H/8, W/8, 64], quantization tables {id: [64]}), both in natural order."""
    qt, huff, i = {}, {}, 2
    while True:
        marker, length = data[i + 1], int.from_bytes(data[i + 2:i + 4], "big")
        seg = data[i + 4:i + 2 + length]
        if marker == 0xDB:                                                  # DQT
            j = 0
            while j < len(seg):
                n = 2 if seg[j] >> 4 else 1
                q = np.zeros(64, np.int64)
                q[jpegdct.ZIGZAG] = [int.from_bytes(seg[j + 1 + n * k:j + 1 + n * (k + 1)], "big") for k in range(64)]
                qt[seg[j] & 15] = q
                j += 1 + 64 * n
        elif marker == 0xC0:                                                # SOF0 (baseline)
            h, w = int.from_bytes(seg[1:3], "big"), int.from_bytes(seg[3:5], "big")
            comps = [(seg[6 + 3 * k], seg[7 + 3 * k], seg[8 + 3 * k]) for k in range(seg[5])]
            assert len(comps) == 3 and all(c[1] == 0x11 for c in comps), "expected 4:4:4 YCbCr"
        elif marker == 0xC4:                                                # DHT: canonical Huffman codes
            j = 0
            while j < len(seg):
                counts, codes, code, s = seg[j + 1:j + 17], {}, 0, j + 17
                for size in range(1, 17):
                    for _ in range(counts[size - 1]):
                        codes[(size, code)] = seg[s]
                        code, s = code + 1, s + 1
                    code <<= 1
                huff[seg[j]] = codes                                        # key: class << 4 | id
                j = s
        elif marker in (0xC1, 0xC2, 0xC3, 0xDD):
            raise ValueError(f"unsupported JPEG marker 0x{marker:02X}")
        elif marker == 0xDA:                                                # SOS: entropy-coded data follows
            scan = [(seg[2 + 2 * k] >> 4, seg[2 + 2 * k] & 15) for k in range(seg[0])]
            i += 2 + length
            break
        i += 2 + length
    body = bytearray()
    while not (data[i] == 0xFF and data[i + 1] != 0x00):                    # unstuff 0xFF 0x00 up to EOI
        body.append(data[i])
        i += 2 if data[i] == 0xFF else 1
    bits, pos = np.unpackbits(np.frombuffer(bytes(body), np.uint8)), 0

    def read(n):
        nonlocal pos
        v = 0
        for _ in range(n):
            v, pos = (v << 1) | int(bits[pos]), pos + 1
        return v

    def decode(table):
        code, size = 0, 0
        while (size, code) not in table:
            code, size = (code << 1) | read(1), size + 1
            assert size <= 16, "bad Huffman code"
        return table[(size, code)]

    def extend(v, s):
        return v - (1 << s) + 1 if s and v < (1 << (s - 1)) else v

    out, pred = np.zeros((3, h // 8, w // 8, 64), np.int64), [0, 0, 0]
    for by in range(h // 8):
        for bx in range(w // 8):
            for c, (td, ta) in enumerate(scan):
                s = decode(huff[td])
                pred[c] += extend(read(s), s)
                zz, k = [pred[c]] + [0] * 63, 1
                while k < 64:
                    rs = decode(huff[0x10 | ta])
                    if rs & 15 == 0:
                        if rs >> 4 != 15:
                            break                                           # end of block
                        k += 16
                        continue
                    k += rs >> 4
                    zz[k] = extend(read(rs & 15), rs & 15)
                    k += 1
                out[c, by, bx, jpegdct.ZIGZAG] = zz
    return out, {c: qt[comps[c][2]] for c in range(3)}


def test_quantize_agrees_with_a_real_jpeg():
    """Re-quantizing a decoded quality-75 JPEG with quantize() should reproduce most of the coefficients the
    file stores (libjpeg's integer DCT and 8-bit YCbCr samples differ from quantize() near rounding boundaries;
    decoding rounds and clips). Reports agreement rates; asserts only a loose floor."""
    try:
        from PIL import Image
    except ImportError:
        print("  SKIP: Pillow is not installed")
        return
    u8 = _clip(t=2, size=64, seed=5)
    stored, decoded = [], []
    for frame in u8:
        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, format="JPEG", quality=jpegdct.QUALITY, subsampling=0)
        coefs, qt = _stored_coefficients(buf.getvalue())
        q = jpegdct.tables()
        assert all(np.array_equal(qt[c], q[c]) for c in range(3)), "Pillow's tables differ from tables()"
        stored.append(coefs)
        decoded.append(np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")))
    stored = np.stack(stored)                                                # [T, 3, Hb, Wb, 64]
    rates = {}
    for label, clip in (("requantized", np.stack(decoded)), ("direct", u8)):
        same = jpegdct.quantize(clip) == stored
        rates[label] = {"y_dc": same[:, 0, ..., 0].mean(), "y_ac": same[:, 0, ..., 1:].mean(),
                        "chroma": same[:, 1:].mean(), "all": same.mean()}
        print(f"  {label}: " + " ".join(f"{k}={v:.4f}" for k, v in rates[label].items()))
    assert rates["requantized"]["y_dc"] > 0.9 and rates["requantized"]["y_ac"] > 0.9
    assert rates["direct"]["all"] > 0.9


if __name__ == "__main__":
    import sys
    from phantom.tests import run_tests
    sys.exit(run_tests.main([sys.argv[0], "jpegdct"]))
