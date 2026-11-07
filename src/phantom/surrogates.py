"""Differentiable proxies (BPDA surrogates) for the domain-changing codec stage.

S3, soft motion search (paper Sec. 5, supp. C): the encoder's block motion search made
differentiable. For every frame t >= 1 and 16 x 16 macroblock, the mean absolute luma difference
to the reference frame is computed for every integer shift in a +-``window`` search range; a
softmax over -cost / ``temp`` (soft arg-min) turns the costs into an expected displacement. The
displacement field then goes through the exact torch port of the 13 TemporalSpec statistics.
Matching runs at ``1 / scale`` resolution (8 x 8 blocks on a 256^2 frame for scale 2: the same
32 x 32 grid, a +-16 px window at full resolution) to bound memory under autograd.

What S3 takes from the clean clip's own bitstream (the BPDA assumption: discrete encoder
decisions do not move under a small perturbation) is fitted by ``S3.fit``:
  * the reference offset of each frame: the offset in {-4..-1, +1..+4} whose soft-search
    magnitudes best match the codec's motion magnitudes in that frame (B-frames reference up
    to four frames away, in both directions);
  * the support mask: blocks the codec gave no 16 x 16 vector (intra, split, zero) stay zero, so
    the proxy's zero-motion fraction equals the clean clip's.

By default a proxy carries both passes of the gradient path. ``attach_straight_through`` keeps it for the backward
pass only (standard BPDA): the forward pass reads the realized motion field of the iterate.
"""
from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np

from phantom import config, jpegdct, temporalspec

LUMA = (0.299, 0.587, 0.114)          # BT.601, the matrix of the yuv420p encode


def luma(x):
    """[..., 3, H, W] RGB in [0, 1] -> [..., H, W]."""
    return LUMA[0] * x[..., 0, :, :] + LUMA[1] * x[..., 1, :, :] + LUMA[2] * x[..., 2, :, :]


class S3:
    """Soft motion search surrogate for one clean clip (``fit``), applied to perturbed clips."""

    def __init__(self, window: int = 16, scale: int = 2, temp: float = 0.02, device=None):
        import torch
        self.window, self.scale, self.temp = window, scale, temp
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.offsets: Optional[Sequence[int]] = None
        self.mask = None

    # ---- the differentiable map -------------------------------------------------------------
    def _search(self, cur, ref):
        """Soft displacement field [2, G, G] (full-resolution pixels) of `cur` w.r.t. `ref`."""
        import torch
        import torch.nn.functional as F
        w = self.window // self.scale
        block = config.MB // self.scale
        h, wd = cur.shape[-2:]
        padded = F.pad(ref[None, None], (w, w, w, w), mode="replicate")[0, 0]
        costs, shifts = [], []
        for dy in range(-w, w + 1):
            for dx in range(-w, w + 1):
                shifted = padded[w + dy:w + dy + h, w + dx:w + dx + wd]
                costs.append(F.avg_pool2d((cur - shifted).abs()[None, None], block)[0, 0])
                shifts.append((dx, dy))
        costs = torch.stack(costs)                                     # [S, G, G]
        p = torch.softmax(-costs / self.temp, dim=0)
        s = torch.tensor(shifts, dtype=cur.dtype, device=cur.device)   # [S, 2]
        return torch.einsum("sgh,sc->cgh", p, s) * self.scale          # [2, G, G]

    def displacements(self, clip, offsets: Optional[Sequence[int]] = None):
        """[T, 3, H, W] in [0, 1] -> (dx, dy), each [T, G, G]; frame 0 and unfitted frames are 0."""
        import torch
        import torch.nn.functional as F
        offsets = offsets if offsets is not None else self.offsets
        y = luma(clip.float())
        if self.scale > 1:
            y = F.avg_pool2d(y[:, None], self.scale)[:, 0]
        t_len = y.shape[0]
        g = y.shape[-1] // (config.MB // self.scale)
        out = [torch.zeros(2, g, g, dtype=y.dtype, device=y.device)]
        for t in range(1, t_len):
            r = t + (offsets[t] if offsets is not None else -1)
            if offsets is not None and offsets[t] == 0 or not 0 <= r < t_len:
                out.append(torch.zeros(2, g, g, dtype=y.dtype, device=y.device))
            else:
                out.append(self._search(y[t], y[r]))
        d = torch.stack(out)                                           # [T, 2, G, G]
        if self.mask is not None:
            d = d * self.mask[:, None].to(d)
        return d[:, 0], d[:, 1]

    def features(self, clip):
        """Differentiable 13 statistics of one clip [T, 3, H, W] (NaNs if degenerate)."""
        import torch
        dx, dy = self.displacements(clip)
        f = temporalspec.features_torch(dx, dy, None)
        if f is None:
            f = torch.full((temporalspec.N_FEATURES,), float("nan"), dtype=torch.float64, device=clip.device)
        return f

    def __call__(self, x):
        """The pipeline surrogate: [B, T, 3, H, W] -> [B, 13]."""
        import torch
        return torch.stack([self.features(clip) for clip in x])

    # ---- fitting the clean clip's encoder structure ----------------------------------------
    def fit(self, clip_u8: np.ndarray, mv: np.ndarray) -> "S3":
        """Reference offsets and support mask from the clean clip and its codec motion field."""
        import torch
        from phantom import clips
        dx, dy = temporalspec.displacements(mv)
        codec_mag = np.sqrt(dx ** 2 + dy ** 2)                         # [T, G, G]
        self.mask = torch.from_numpy((codec_mag > 0).astype(np.float32)).to(self.device)
        x = clips.to_tensor(clip_u8).to(self.device)
        t_len = x.shape[0]
        offsets = [0] * t_len
        with torch.no_grad():
            for t in range(1, t_len):
                support = codec_mag[t] > 0
                if not support.any():
                    continue                                           # intra or static frame
                best, best_err = 0, np.inf
                for o in (-1, -2, -3, -4, 1, 2, 3, 4):
                    if not 0 <= t + o < t_len:
                        continue
                    ex, ey = self.displacements(x, [0] * t + [o] + [0] * (t_len - t - 1))
                    mag = torch.sqrt(ex[t] ** 2 + ey[t] ** 2).cpu().numpy()
                    err = np.abs(mag[support] - codec_mag[t][support]).mean()
                    if err < best_err:
                        best, best_err = o, err
                offsets[t] = best
        self.offsets = offsets
        return self


def attach_s3(pipe, clip_u8: np.ndarray, **_) -> S3:
    """Fit S3 to a clean clip and its canonical motion field and attach it to `pipe`."""
    from phantom import codec
    mv = codec.motion_field(clip_u8)
    s3 = S3(device=pipe.device).fit(clip_u8, mv)
    pipe.attach_surrogate(s3)
    if hasattr(pipe, "set_clean"):            # MV-MobileNet splits the proxy's field by the clean field's references
        pipe.set_clean(mv)
    return s3


def _fit_axis_scale(codec_dx, codec_dy, proxy_dx, proxy_dy, support):
    """Least-squares signed scale per axis, codec ~ a * proxy, on the codec's supported blocks. A
    negative a means the proxy's sign convention is opposite to the codec's (dx = dst - src)."""
    out = []
    for c, q in ((codec_dx, proxy_dx), (codec_dy, proxy_dy)):
        c, q = np.asarray(c, float)[support], np.asarray(q, float)[support]
        out.append(float(np.dot(c, q) / np.dot(q, q)) if len(q) and np.dot(q, q) > 0 else 1.0)
    return tuple(out)


class S3Cal(S3):
    """S3 mapped to the codec's displacement convention by a per-axis signed scale, fitted on the clean
    clip and its codec field (the same BPDA information S3.fit already uses)."""

    def fit(self, clip_u8: np.ndarray, mv: np.ndarray) -> "S3Cal":
        import torch
        from phantom import clips
        super().fit(clip_u8, mv)
        self.axis_scale = (1.0, 1.0)
        cdx, cdy = temporalspec.displacements(mv)
        with torch.no_grad():
            sdx, sdy = (v.cpu().numpy() for v in S3.displacements(self, clips.to_tensor(clip_u8).to(self.device)))
        self.axis_scale = _fit_axis_scale(cdx, cdy, sdx, sdy, np.sqrt(cdx ** 2 + cdy ** 2) > 0)
        return self

    def displacements(self, clip, offsets: Optional[Sequence[int]] = None):
        dx, dy = super().displacements(clip, offsets)
        a = getattr(self, "axis_scale", (1.0, 1.0))
        return dx * a[0], dy * a[1]


def attach_s3cal(pipe, clip_u8: np.ndarray, **_) -> S3Cal:
    from phantom import codec
    mv = codec.motion_field(clip_u8)
    s = S3Cal(device=pipe.device).fit(clip_u8, mv)
    pipe.attach_surrogate(s)
    if hasattr(pipe, "set_clean"):
        pipe.set_clean(mv)
    return s


class FlowProxy:
    """E2: RAFT optical flow (the official Flow-TS RAFT-Large at 256 x 256, differentiable) from each
    frame to the reference frame S3 identified, average-pooled to the macroblock grid, rescaled to
    full-resolution pixels, restricted to the codec's support and mapped to the codec's displacement
    convention by a per-axis signed scale fitted on the clean clip."""

    def __init__(self, flow_pipe, s3: S3):
        self.fp, self.offsets, self.mask = flow_pipe, s3.offsets, s3.mask
        self.axis_scale = (1.0, 1.0)

    def _raw(self, clip):
        import torch
        import torch.nn.functional as F
        from phantom.pipelines import _resize_float
        model, tf = self.fp._official()
        frames = _resize_float(clip.float(), self.fp.det.size, "bilinear", antialias=False)
        t_len, g = frames.shape[0], clip.shape[-1] // config.MB
        px = clip.shape[-1] / frames.shape[-1]
        out = [torch.zeros(2, g, g, dtype=frames.dtype, device=frames.device)]
        for t in range(1, t_len):
            o = self.offsets[t] if self.offsets is not None else -1
            if o == 0 or not 0 <= t + o < t_len:
                out.append(torch.zeros(2, g, g, dtype=frames.dtype, device=frames.device))
                continue
            img1, img2 = tf(frames[t:t + 1], frames[t + o:t + o + 1])
            flow = model(img1, img2, num_flow_updates=self.fp.det.iters)[-1]
            out.append(F.adaptive_avg_pool2d(flow, (g, g))[0] * px)
        d = torch.stack(out)
        if self.mask is not None:
            d = d * self.mask[:, None].to(d)
        return d

    def displacements(self, clip):
        d = self._raw(clip)
        return d[:, 0] * self.axis_scale[0], d[:, 1] * self.axis_scale[1]

    def fit(self, clip_u8: np.ndarray, mv: np.ndarray) -> "FlowProxy":
        import torch
        from phantom import clips
        cdx, cdy = temporalspec.displacements(mv)
        with torch.no_grad():
            d = self._raw(clips.to_tensor(clip_u8).to(self.mask.device if self.mask is not None else "cpu"))
        self.axis_scale = _fit_axis_scale(cdx, cdy, d[:, 0].cpu().numpy(), d[:, 1].cpu().numpy(),
                                          np.sqrt(cdx ** 2 + cdy ** 2) > 0)
        return self


_FLOW = {}


def attach_flow(pipe, clip_u8: np.ndarray, **_) -> FlowProxy:
    """Fit S3 (for the reference frames and support) and the flow proxy to the clean clip; attach."""
    from phantom import codec
    from phantom.pipelines import FlowTS
    mv = codec.motion_field(clip_u8)
    s3 = S3(device=pipe.device).fit(clip_u8, mv)
    key = str(pipe.device)
    if key not in _FLOW:
        _FLOW[key] = FlowTS(device=pipe.device)
    proxy = FlowProxy(_FLOW[key], s3).fit(clip_u8, mv)
    pipe.attach_surrogate(proxy)
    if hasattr(pipe, "set_clean"):
        pipe.set_clean(mv)
    return proxy


class StreamFlowProxy:
    """STREAM-MV's accumulated motion vectors from RAFT (the Flow-TS RAFT-Large at 256 x 256,
    differentiable): the flow from each test frame back to its GOP's I-frame, average-pooled to the
    16 x 16 blocks, rescaled to full-resolution pixels and mapped to the loader's convention
    (x - src) by a per-axis signed scale fitted on the clean clip's realized accumulated field; then
    the loader's uint8 map without its truncation, the 256 scale and the 224 center crop.
    ``stream_mv(clip)`` returns the [8, 2, 224, 224] input of pipelines.StreamMV."""

    def __init__(self, flow_pipe):
        self.fp = flow_pipe
        self.axis_scale = (1.0, 1.0)

    def _raw(self, clip):
        """[K, 2, G, G] block-pooled flow (full-res pixels) for the K test frames."""
        import torch
        import torch.nn.functional as F
        from phantom import stream
        from phantom.pipelines import _resize_float
        model, tf = self.fp._official()
        frames = _resize_float(clip.float(), self.fp.det.size, "bilinear", antialias=False)
        g, px = clip.shape[-1] // config.MB, clip.shape[-1] / frames.shape[-1]
        out = []
        for t in stream.test_positions(clip.shape[0]):
            g0 = (t // stream.GOP) * stream.GOP
            if t == g0:
                out.append(torch.zeros(2, g, g, dtype=frames.dtype, device=frames.device))
                continue
            img1, img2 = tf(frames[t:t + 1], frames[g0:g0 + 1])
            flow = model(img1, img2, num_flow_updates=self.fp.det.iters)[-1]
            out.append(F.adaptive_avg_pool2d(flow, (g, g))[0] * px)
        return torch.stack(out)

    def stream_mv(self, clip):
        import torch
        import torch.nn.functional as F
        from phantom import stream
        d = self._raw(clip)
        d = torch.stack([d[:, 0] * self.axis_scale[0], d[:, 1] * self.axis_scale[1]], 1)
        u8 = torch.clamp(d * (127.5 / stream.MV_CLIP) + 128.0, 0.0, 255.0)
        u8 = F.interpolate(u8, size=(stream.SCALE, stream.SCALE), mode="nearest")
        lo = (stream.SCALE - stream.CROP) // 2
        return u8[..., lo:lo + stream.CROP, lo:lo + stream.CROP] / 255.0 - 0.5

    def _fit_device(self):
        return self.fp.device

    def fit(self, clip_u8: np.ndarray) -> "StreamFlowProxy":
        import torch
        from phantom import clips, stream
        bgr, src, has = stream.decoded(clip_u8)
        g = clip_u8.shape[1] // config.MB
        codec = np.stack([stream.representation(bgr, src, has, t)[1] for t in stream.test_positions(len(clip_u8))])
        codec = codec.reshape(len(codec), g, config.MB, g, config.MB, 2).mean((2, 4))      # [K, G, G, 2]
        with torch.no_grad():
            d = self._raw(clips.to_tensor(clip_u8).to(self._fit_device())).cpu().numpy()
        support = np.sqrt((codec ** 2).sum(-1)) > 0
        self.axis_scale = _fit_axis_scale(codec[..., 0], codec[..., 1], d[:, 0], d[:, 1], support)
        return self


class StreamBlockMatchProxy(StreamFlowProxy):
    """STREAM-MV's accumulated motion vectors from a soft block-matching search, the MPEG-4 counterpart
    of S3: for each test frame, the soft arg-min of the luma SAD over integer displacements (within
    +-WINDOW pixels, searched at 1/SCALE resolution) to its GOP's I-frame, per 16 x 16 block; then the
    per-axis signed scale fitted on the clean clip's realized accumulated field and the loader's
    mapping, as StreamFlowProxy. Unlike RAFT, it matches blocks the way an encoder's motion search does,
    and MPEG-4's footprint is local, so it is the proxy most likely to recover a direction."""

    def __init__(self, window: int = 40, scale: int = 2, temp: float = 0.005, device=None):
        import torch
        self.search = S3(window=window, scale=scale, temp=temp, device=device)
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.axis_scale = (1.0, 1.0)

    def _fit_device(self):
        return self.device

    def _raw(self, clip):
        """[K, 2, G, G] soft block displacements (full-resolution pixels) for the K test frames."""
        import torch
        import torch.nn.functional as F
        from phantom import stream
        y = luma(clip.float())
        if self.search.scale > 1:
            y = F.avg_pool2d(y[:, None], self.search.scale)[:, 0]
        g = clip.shape[-1] // config.MB
        out = []
        for t in stream.test_positions(clip.shape[0]):
            g0 = (t // stream.GOP) * stream.GOP
            if t == g0:
                out.append(torch.zeros(2, g, g, dtype=y.dtype, device=y.device))
                continue
            out.append(self.search._search(y[t], y[g0]))
        return torch.stack(out)


def attach_stream_bm(pipe, clip_u8: np.ndarray, **_) -> StreamBlockMatchProxy:
    proxy = StreamBlockMatchProxy(device=pipe.device).fit(clip_u8)
    pipe.attach_surrogate(proxy)
    return proxy


def attach_stream_flow(pipe, clip_u8: np.ndarray, **_) -> StreamFlowProxy:
    from phantom.pipelines import FlowTS
    key = str(pipe.device)
    if key not in _FLOW:
        _FLOW[key] = FlowTS(device=pipe.device)
    proxy = StreamFlowProxy(_FLOW[key]).fit(clip_u8)
    pipe.attach_surrogate(proxy)
    return proxy


def attach_straight_through(attach):
    """Standard BPDA (Athalye et al., ICML 2018) with the proxy that ``attach`` fits, for the *_st_* attack families:
    attach the same surrogate, then switch the pipeline's straight-through mode on (pipelines module contract). The
    forward pass then reads the realized motion field of the 8-bit iterate, the backward pass the proxy's Jacobian.
    Needs a proxy of the motion field, not of the score."""
    def attach_st(pipe, clip_u8=None, **kwargs):
        s = attach(pipe, clip_u8, **kwargs)
        if getattr(s, "end_to_end", False) or not hasattr(pipe, "set_straight_through"):
            raise ValueError(f"{getattr(pipe, 'name', pipe)}: no straight-through mode for {type(s).__name__}")
        pipe.set_straight_through(True)
        return s
    attach_st.straight_through = True
    return attach_st


# ---------------------------------------------------------------------------------------------
# S1 / S2: learned regressors of the 13 statistics (trained by experiments/pr_surrogate_train.py)
# ---------------------------------------------------------------------------------------------
SMALL = 128            # the regressors see the clip area-downsampled by 4 (experiments/pr_cache.py)


def s1_net(n_out: int = 13):
    """Per-frame 2D CNN, mean and standard deviation pooled over time: blind to displacement."""
    import torch
    import torch.nn as nn

    class S1Net(nn.Module):
        def __init__(self):
            super().__init__()
            c = [3, 32, 64, 128, 128]
            layers = []
            for i in range(4):
                layers += [nn.Conv2d(c[i], c[i + 1], 3, stride=2, padding=1), nn.BatchNorm2d(c[i + 1]), nn.ReLU()]
            self.frame = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.head = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, n_out))

        def forward(self, x):                                    # [B, T, 3, H, W] in [0, 1]
            b, t = x.shape[:2]
            f = self.frame(x.flatten(0, 1)).view(b, t, -1)
            return self.head(torch.cat([f.mean(1), f.std(1)], dim=1))

    return S1Net()


def s2_net(n_out: int = 13):
    """Spatio-temporal 3D CNN over the whole clip."""
    import torch.nn as nn

    class S2Net(nn.Module):
        def __init__(self):
            super().__init__()
            c = [3, 32, 64, 128, 128]
            layers = []
            for i in range(4):
                stride = (1, 2, 2) if i < 2 else (2, 2, 2)
                layers += [nn.Conv3d(c[i], c[i + 1], 3, stride=stride, padding=1), nn.BatchNorm3d(c[i + 1]), nn.ReLU()]
            self.body = nn.Sequential(*layers, nn.AdaptiveAvgPool3d(1), nn.Flatten())
            self.head = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, n_out))

        def forward(self, x):                                    # [B, T, 3, H, W] in [0, 1]
            return self.head(self.body(x.permute(0, 2, 1, 3, 4)))

    return S2Net()


NETS = {"s1": s1_net, "s2": s2_net}


# ---------------------------------------------------------------------------------------------
# E4: a learned end-to-end surrogate of MV-CNN (pixels -> its logit), trained on realized outputs of
# clean and perturbed clips near real clips (experiments/pr_sscore_train.py; review 8b.1)
# ---------------------------------------------------------------------------------------------
def sscore_net():
    """Full-resolution luma pairs -> MV-CNN's logit. Each consecutive pair (y_t, y_{t-1}, y_t - y_{t-1})
    goes through strided convolutions to the 32 x 32 macroblock grid (shared weights); the 10 pair maps
    are stacked and read by a small head, mirroring MV-CNN's view of the motion field."""
    import torch
    import torch.nn as nn

    class SScore(nn.Module):
        def __init__(self, t: int = 11, c: int = 16):
            super().__init__()
            self.pair = nn.Sequential(
                nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ReLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(32, c, 3, stride=2, padding=1), nn.ReLU())
            self.head = nn.Sequential(
                nn.Conv2d(c * (t - 1), 64, 3, padding=1), nn.ReLU(),
                nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1))

        def forward(self, x):                                    # [B, T, 3, H, W] in [0, 1]
            y = luma(x.float())                                  # [B, T, H, W]
            cur, prev = y[:, 1:], y[:, :-1]
            pairs = torch.stack([cur, prev, (cur - prev) * 10.0], dim=2)          # [B, T-1, 3, H, W]
            b, n = pairs.shape[:2]
            maps = self.pair(pairs.flatten(0, 1))                                # [B*(T-1), c, G, G]
            return self.head(maps.view(b, n * maps.shape[1], *maps.shape[-2:]))  # [B, 1]

    return SScore()


class LearnedScore:
    """A trained E4 surrogate as MV-CNN's end-to-end differentiable path: [B, T, 3, H, W] -> [B, 1] logit."""
    end_to_end = True

    def __init__(self, path: str, device=None):
        import torch
        state = torch.load(path, map_location=device or "cpu")
        self.net = sscore_net().to(device or "cpu")
        self.net.load_state_dict(state["model"])
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.mean, self.std = float(state["mean"]), float(state["std"])

    def __call__(self, x):
        return (self.net(x) * self.std + self.mean).double()


def sscore_path(dataset: str, fold: int = 0, pipe: str = "mv_cnn") -> str:
    """The learned end-to-end surrogate of `pipe` (MV-CNN's keeps its original location)."""
    from phantom import config
    sub = "sscore" if pipe == "mv_cnn" else f"sscore_{pipe}"
    return os.path.join(config.data_dir(), "phantom", "surrogates", sub, dataset, f"fold{fold}.pt")


def attach_sscore(pipe, clip_u8=None, dataset: str = "", fold: int = 0, **_):
    s = LearnedScore(sscore_path(dataset, fold, getattr(pipe, "name", "mv_cnn")), device=pipe.device)
    pipe.attach_surrogate(s)
    return s


class Learned:
    """A trained S1/S2 regressor as a codec-stage surrogate: [B, T, 3, H, W] -> [B, 13] features."""

    def __init__(self, kind: str, path: str, device=None):
        import torch
        state = torch.load(path, map_location=device or "cpu")
        self.net = NETS[kind]().to(device or "cpu")
        self.net.load_state_dict(state["model"])
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.mean = torch.as_tensor(state["mean"], dtype=torch.float64, device=device or "cpu")
        self.std = torch.as_tensor(state["std"], dtype=torch.float64, device=device or "cpu")

    def __call__(self, x):
        import torch.nn.functional as F
        b, t = x.shape[:2]
        f = x.shape[-1] // SMALL
        small = F.avg_pool2d(x.flatten(0, 1).float(), f).view(b, t, 3, SMALL, SMALL) if f > 1 else x.float()
        return self.net(small).double() * self.std + self.mean


def learned_path(kind: str, dataset: str, fold: int, size: int) -> str:
    from phantom import config
    return os.path.join(config.data_dir(), "phantom", "surrogates", kind, dataset, f"fold{fold}_n{size}.pt")


def attach_learned(kind: str):
    """attach function for the attack drivers: the fold's regressor of the given size (env SURROGATE_N)."""
    def attach(pipe, clip_u8=None, dataset: str = "", fold: int = 0, **_):
        size = int(os.environ.get("SURROGATE_N", "20000"))
        s = Learned(kind, learned_path(kind, dataset, fold, size), device=pipe.device)
        pipe.attach_surrogate(s)
        return s
    return attach


# ---------------------------------------------------------------------------------------------
# DJPEG: the differentiable JPEG of the held-out jpeg_dct pipeline (a domain-changing stage with a
# faithful proxy)
# ---------------------------------------------------------------------------------------------
class DiffJPEG:
    """The jpeg_dct stage made differentiable (phantom.jpegdct): quantize_soft (cubic rounding, Shin and Song
    2017) then features_soft (linear-interpolation histogram), [B, T, 3, H, W] in [0, 1] -> [B, 1728] float64.
    Nothing is fitted to the clip: the proxy is the stage itself with its two rounding steps smoothed."""

    def __init__(self, quality: int = jpegdct.QUALITY):
        self.quality = quality

    def __call__(self, x):
        return jpegdct.features_soft(jpegdct.quantize_soft(x, self.quality))


def attach_djpeg(pipe, clip_u8=None, dataset: str = "", fold: int = 0, **_) -> DiffJPEG:
    """Attach the differentiable JPEG at the pipeline's quality to `pipe`; the clip is not used."""
    s = DiffJPEG(getattr(pipe, "quality", jpegdct.QUALITY))
    pipe.attach_surrogate(s)
    return s


__all__ = ["sscore_net", "LearnedScore", "sscore_path", "attach_sscore", "S3", "attach_s3", "S3Cal", "attach_s3cal", "FlowProxy", "attach_flow", "StreamFlowProxy", "attach_stream_flow", "attach_straight_through", "luma", "s1_net", "s2_net", "NETS", "Learned", "learned_path",
           "attach_learned", "SMALL", "DiffJPEG", "attach_djpeg"]
