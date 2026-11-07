"""Perceptual cost of a realized adversarial clip against its clean clip (paper P8, X9, X10).

All functions take two uint8 clips ``[T, H, W, 3]`` (adversarial first, clean second):
* ``psnr``: over the whole clip, in dB (inf when identical).
* ``lpips_video``: LPIPS (AlexNet, Zhang et al., 2018) averaged over frames.
* ``ffmpeg_quality``: SSIM (mean over frames) and VMAF (pooled mean, libvmaf default model), from
  FFmpeg filters run on lossless FFV1 copies of the two clips.
* ``tof``: temporal flicker as in TecoGAN: the mean absolute difference between the optical flow
  of consecutive adversarial frames and of consecutive clean frames, with the official VidAudit
  RAFT model at 256 x 256 (pixels at that resolution).
``all_metrics`` returns every one of them as a dict.
"""
from __future__ import annotations

import functools
import os
import re
import subprocess
import tempfile

import numpy as np

from phantom import codec


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


@functools.lru_cache(maxsize=2)
def _lpips(device: str):
    import lpips
    return lpips.LPIPS(net="alex", verbose=False).to(device).eval()


def lpips_video(a: np.ndarray, b: np.ndarray, device: str = "cpu") -> float:
    import torch
    to = lambda u: torch.from_numpy(np.ascontiguousarray(u)).permute(0, 3, 1, 2).float().div(127.5).sub(1).to(device)
    with torch.no_grad():
        return float(_lpips(device)(to(a), to(b)).mean())


def _lossless(u8: np.ndarray, path: str) -> str:
    t, h, w, _ = u8.shape
    subprocess.run([codec.ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                    "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "8", "-i", "pipe:0",
                    "-c:v", "ffv1", "-pix_fmt", "gbrp", path],
                   input=np.ascontiguousarray(u8).tobytes(), check=True, capture_output=True)
    return path


def ffmpeg_quality(a: np.ndarray, b: np.ndarray) -> dict:
    with tempfile.TemporaryDirectory(prefix="phantom_q_", dir=os.environ.get("TMPDIR")) as d:
        dist, ref = _lossless(a, os.path.join(d, "a.mkv")), _lossless(b, os.path.join(d, "b.mkv"))
        r = subprocess.run([codec.ffmpeg_exe(), "-hide_banner", "-i", dist, "-i", ref, "-lavfi",
                            "[0:v][1:v]ssim", "-f", "null", "-"], capture_output=True, text=True)
        m = re.search(r"All:([0-9.]+)", r.stderr)
        ssim = float(m.group(1)) if m else float("nan")
        log = os.path.join(d, "vmaf.json")
        subprocess.run([codec.ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-i", dist, "-i", ref,
                        "-lavfi", f"[0:v][1:v]libvmaf=log_fmt=json:log_path={log}", "-f", "null", "-"],
                       capture_output=True, text=True)
        vmaf = float("nan")
        if os.path.exists(log):
            import json
            with open(log) as f:
                vmaf = float(json.load(f)["pooled_metrics"]["vmaf"]["mean"])
    return {"ssim": ssim, "vmaf": vmaf}


def tof(a: np.ndarray, b: np.ndarray, device: str = "cpu") -> float:
    import torch
    pipe = _flow_pipe(device)
    with torch.no_grad():
        fa = _dense_flow(pipe, a)
        fb = _dense_flow(pipe, b)
    return float((fa - fb).abs().mean())


@functools.lru_cache(maxsize=2)
def _flow_pipe(device: str):
    from phantom import pipelines
    return pipelines.get("flow_ts", device=device)


def _dense_flow(pipe, u8):
    """Full-resolution RAFT flow at the detector's 256 x 256 working size: [T - 1, 2, 256, 256]."""
    import torch
    model, tf = pipe._official()
    x = torch.from_numpy(pipe.prepare(u8)).permute(0, 3, 1, 2).to(pipe.device)
    img1, img2 = tf(x[:-1], x[1:])
    return model(img1, img2, num_flow_updates=pipe.det.iters)[-1]


def all_metrics(a: np.ndarray, b: np.ndarray, device: str = "cpu", flow: bool = True) -> dict:
    out = {"psnr": psnr(a, b), "lpips": lpips_video(a, b, device), **ffmpeg_quality(a, b)}
    if flow:
        out["tof"] = tof(a, b, device)
    return out


__all__ = ["psnr", "lpips_video", "ffmpeg_quality", "tof", "all_metrics"]
