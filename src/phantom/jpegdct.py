"""The JPEG stage of the jpeg_dct pipeline: quantized 8 x 8 DCT coefficients of every frame and their histograms.

The held-out pipeline jpeg_dct (pipelines.JpegDCT) sees a clip only through the integer coefficients a JPEG
encoder stores for its frames. Like the codec motion field, this stage is non-differentiable (rounding to
integers) and changes the signal domain; unlike it, the stage has a faithful differentiable proxy, the
differentiable JPEG (Shin and Song, 2017), attached by surrogates.attach_djpeg.

Contract
--------
* ``quantize(clip_u8, quality)`` is the realized stage (numpy). For each frame of a uint8 clip ``[T, H, W, 3]``
  (H, W multiples of 8): JFIF full-range RGB -> YCbCr, level shift by 128, orthonormal 8 x 8 block DCT-II (the
  JPEG FDCT), division by the IJG luminance table (Y) or chrominance table (Cb, Cr) scaled to `quality` as
  libjpeg's ``jpeg_set_quality`` scales them (baseline: entries in 1..255), and rounding half away from zero,
  as libjpeg's quantizer rounds. No chroma subsampling. Output int32 ``[T, 3, H/8, W/8, 64]``: channels Y, Cb,
  Cr, and the 64 coefficients of a block in NATURAL (row-major) order, index 8 * v + u for vertical frequency v
  and horizontal frequency u; ``ZIGZAG[k]`` is the natural index of zigzag position k. Two simplifications
  against libjpeg: the YCbCr samples are not rounded to 8 bits before the DCT, and the DCT is exact (float64)
  rather than libjpeg's integer approximation. Both move a coefficient only near a rounding boundary
  (tests/test_jpegdct.py measures the agreement with a real JPEG).
* ``features(coefs)`` -> float64 ``[DIM]``, DIM = 3 * 64 * 9 = 1728: for each channel and frequency, the
  histogram of the quantized values over the bins -4..4 (larger magnitudes counted in the end bins), pooled over
  every block and frame and normalized to sum 1. Order: channel, frequency (natural order), bin; entry
  (64 * c + k) * 9 + (b + 4) holds bin b of frequency k in channel c. Hard counting.
* ``quantize_soft(x, quality)`` and ``features_soft(coefs)`` are the torch twin. ``x`` is a float clip
  ``[..., 3, H, W]`` in [0, 1] and is NOT rounded to 8 bits first (the convention of every differentiable path:
  the realized path rounds, the gradient path does not). The transform is the same, in float64, with the
  coefficient rounding replaced by the cubic approximation round(u) + (u - round(u))^3 (only the cubic term
  carries a gradient), and the hard counting by linear interpolation between the two nearest bins (a triangular
  kernel of unit half-width), so ``features_soft`` equals ``features`` exactly on integer coefficients. On
  x = u8 / 255 the two paths round to the same integers; the cubic term moves each coefficient by at most 0.125,
  hence each feature by at most 0.125.
"""
from __future__ import annotations

import numpy as np

QUALITY = 75                  # JPEG quality of the stage, on libjpeg's 1..100 scale
BINS = 4                      # histogram bins -BINS..BINS per (channel, frequency)
N_BINS = 2 * BINS + 1
DIM = 3 * 64 * N_BINS         # 1728

# the IJG / libjpeg base tables (jcparam.c; JPEG standard Annex K), natural order
LUMA_TABLE = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99], dtype=np.int64)
CHROMA_TABLE = np.array([
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99] + [99] * 32, dtype=np.int64)

# JFIF full-range RGB -> YCbCr (rows Y, Cb, Cr) with the level shift folded in: the chroma offset +128 and the
# shift -128 cancel, so only Y moves by -128
YCC = np.array([[0.299, 0.587, 0.114],
                [-0.168736, -0.331264, 0.5],
                [0.5, -0.418688, -0.081312]])
LEVEL = np.array([-128.0, 0.0, 0.0])

# natural index of each zigzag position: anti-diagonals in turn, odd ones walked down, even ones up
ZIGZAG = np.array(sorted(range(64), key=lambda n: (n // 8 + n % 8, n // 8 if (n // 8 + n % 8) % 2 else -(n // 8))))


def tables(quality: int = QUALITY) -> np.ndarray:
    """int64 ``[3, 64]`` quantization tables of channels Y, Cb, Cr (natural order) at libjpeg `quality`
    (``jpeg_quality_scaling``, then ``jpeg_add_quant_table`` with force_baseline)."""
    q = min(max(int(quality), 1), 100)
    scale = 5000 // q if q < 50 else 200 - 2 * q
    luma, chroma = (np.clip((t * scale + 50) // 100, 1, 255) for t in (LUMA_TABLE, CHROMA_TABLE))
    return np.stack([luma, chroma, chroma])


def dct_matrix() -> np.ndarray:
    """Orthonormal 8-point DCT-II, ``D[k, n]``; the JPEG FDCT of a block B is D @ B @ D.T."""
    n = np.arange(8)
    d = np.cos((2 * n[None, :] + 1) * n[:, None] * np.pi / 16) * 0.5
    d[0] /= np.sqrt(2.0)
    return d


# ---------------------------------------------------------------------------------------------
# realized stage (numpy)
# ---------------------------------------------------------------------------------------------
def quantize(clip_u8: np.ndarray, quality: int = QUALITY) -> np.ndarray:
    """The JPEG coefficients of every frame: uint8 ``[T, H, W, 3]`` -> int32 ``[T, 3, H/8, W/8, 64]``."""
    clip_u8 = np.asarray(clip_u8)
    if clip_u8.dtype != np.uint8 or clip_u8.ndim != 4 or clip_u8.shape[-1] != 3:
        raise ValueError(f"expected uint8 [T, H, W, 3]; got {clip_u8.dtype} {clip_u8.shape}")
    t, h, w, _ = clip_u8.shape
    if h % 8 or w % 8:
        raise ValueError(f"frame size {h} x {w} is not a multiple of 8")
    ycc = clip_u8.astype(np.float64) @ YCC.T + LEVEL                          # [T, H, W, 3], level-shifted
    blocks = ycc.transpose(0, 3, 1, 2).reshape(t, 3, h // 8, 8, w // 8, 8)
    d = dct_matrix()
    coef = np.einsum("uy,...aybx,vx->...abuv", d, blocks, d, optimize=True).reshape(t, 3, h // 8, w // 8, 64)
    u = coef / tables(quality)[:, None, None, :]
    return (np.sign(u) * np.floor(np.abs(u) + 0.5)).astype(np.int32)        # half away from zero, as libjpeg


def features(coefs: np.ndarray) -> np.ndarray:
    """float64 ``[DIM]``: per channel and frequency, the normalized histogram of a clip's integer coefficients
    ``[T, 3, H/8, W/8, 64]`` over the bins -BINS..BINS, larger magnitudes counted in the end bins."""
    coefs = np.asarray(coefs)
    if not np.issubdtype(coefs.dtype, np.integer) or coefs.ndim != 5 or coefs.shape[1] != 3 or coefs.shape[-1] != 64:
        raise ValueError(f"expected integer [T, 3, Hb, Wb, 64] coefficients; got {coefs.dtype} {coefs.shape}")
    per = coefs.transpose(1, 4, 0, 2, 3).reshape(3 * 64, -1)                    # [(channel, frequency), blocks]
    idx = np.clip(per, -BINS, BINS) + BINS + N_BINS * np.arange(3 * 64)[:, None]
    return np.bincount(idx.ravel(), minlength=DIM).astype(np.float64) / per.shape[1]


# ---------------------------------------------------------------------------------------------
# differentiable twin (torch)
# ---------------------------------------------------------------------------------------------
def quantize_soft(x, quality: int = QUALITY):
    """Differentiable twin of ``quantize``: float ``[..., 3, H, W]`` in [0, 1] (not rounded to 8 bits) ->
    float64 ``[..., 3, H/8, W/8, 64]``, rounded by the cubic approximation (Shin and Song, 2017)."""
    import torch
    if x.dim() < 3 or x.shape[-3] != 3 or x.shape[-2] % 8 or x.shape[-1] % 8:
        raise ValueError(f"expected [..., 3, H, W] with H, W multiples of 8; got {tuple(x.shape)}")
    lead, (h, w) = x.shape[:-3], x.shape[-2:]
    f64 = dict(dtype=torch.float64, device=x.device)
    ycc = torch.einsum("cr,...rhw->...chw", torch.tensor(YCC, **f64), x.to(torch.float64) * 255.0)
    ycc = ycc + torch.tensor(LEVEL, **f64).view(3, 1, 1)
    blocks = ycc.reshape(*lead, 3, h // 8, 8, w // 8, 8)
    d = torch.tensor(dct_matrix(), **f64)
    coef = torch.einsum("uy,...aybx,vx->...abuv", d, blocks, d).reshape(*lead, 3, h // 8, w // 8, 64)
    u = coef / torch.tensor(tables(quality), **f64)[:, None, None, :]
    r = (torch.sign(u) * torch.floor(u.abs() + 0.5)).detach()                # the realized path's integers
    return r + (u - r) ** 3


def features_soft(coefs):
    """Differentiable twin of ``features``: coefficients ``[..., T, 3, H/8, W/8, 64]`` -> float64 ``[..., DIM]``.
    Each value (clamped to [-BINS, BINS]) is split between its two nearest bins by linear interpolation, so
    integer coefficients give ``features`` exactly."""
    import torch
    if coefs.dim() < 5 or coefs.shape[-4] != 3 or coefs.shape[-1] != 64:
        raise ValueError(f"expected [..., T, 3, Hb, Wb, 64] coefficients; got {tuple(coefs.shape)}")
    lead = coefs.shape[:-5]
    c = coefs.to(torch.float64).reshape(-1, *coefs.shape[-5:])                 # [B, T, 3, Hb, Wb, 64]
    b = c.shape[0]
    per = c.permute(0, 2, 5, 1, 3, 4).reshape(b, 3 * 64, -1)                   # [B, (channel, frequency), blocks]
    v = per.clamp(-BINS, BINS)
    lo = torch.floor(v).clamp(max=BINS - 1).detach()                           # the lower of the two bins
    up = v - lo                                                                # in [0, 1]: the upper bin's share
    base = (torch.arange(3 * 64, device=c.device) * N_BINS + BINS)[None, :, None]
    idx = (lo.long() + base).flatten(1)
    hist = torch.zeros(b, DIM, dtype=torch.float64, device=c.device)
    hist = hist.scatter_add(1, idx, (1.0 - up).flatten(1)).scatter_add(1, idx + 1, up.flatten(1))
    return (hist / per.shape[-1]).reshape(*lead, DIM)


__all__ = ["QUALITY", "BINS", "N_BINS", "DIM", "LUMA_TABLE", "CHROMA_TABLE", "YCC", "LEVEL", "ZIGZAG", "tables",
           "dct_matrix", "quantize", "features", "quantize_soft", "features_soft"]
