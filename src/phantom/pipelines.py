"""Detector pipelines f = h . phi . S . Q (paper Sec. 3.1), on the official VidAudit detectors.

Every feature extractor phi is the official VidAudit implementation (third_party/vidaudit, i.e.
github.com/KurbanIntelligenceLab/vidaudit): model loading, preprocessing and feature math are
called from vidaudit, never re-implemented. The one protocol difference: a VidAudit detector
decodes its own frame sample from an mp4, whereas here it receives the canonical clip
(``clips.load_clip``: uint8 ``[T, H, W, 3]``, T = 12 at 8 fps, 512 x 512) and applies its own
resize to those frames. On a lossless file holding the clip, the adapters reproduce
``Detector.features`` exactly (tests/test_pipelines.py).

Contract
--------
* ``realized(clip_u8) -> np.ndarray [dim] | None`` is the EXACT detector path, including the codec
  where the pipeline has one. It is the only path ever scored. None means the clip yields no
  feature vector (e.g. fewer than 7 frames with motion) and is excluded downstream.
* ``differentiable(x) -> Tensor [B, dim]`` takes float clips ``[B, T, 3, H, W]`` in [0, 1] and is
  the path a first-order attack differentiates: the same model and feature math, with the
  detector's uint8 resize replaced by the same interpolation in float (the rounding after the
  resize is the only difference; tests bound the gap). The near-identity pipeline also replaces
  the codec by the identity (BPDA); domain-changing pipelines need an attached surrogate
  (``attach_surrogate``).
* Straight-through mode (``set_straight_through``; ``surrogates.attach_straight_through``) makes a surrogate path
  standard BPDA (Athalye et al., ICML 2018) at the non-differentiable stage: the forward pass reads the REALIZED
  motion field of the iterate rounded to 8 bits, through ``prepare``, the realized check's own path, and the backward
  pass takes the surrogate's Jacobian; everything after the field (Codec-MV's 13 statistics, the networks) runs on it,
  so its gradient is taken at the realized field. Every ``attach_surrogate`` switches the mode off.
* ``realized(clip) == from_prepared(prepare(clip))``. ``prepare`` holds the CPU-side work (codec,
  motion-field parsing, resize) and is safe to run in worker threads, so drivers can overlap it
  with the model step on the main thread without re-implementing any pipeline.
* ``kind`` is one of KINDS; ``dim`` is the feature dimension.

One deliberate deviation: the official RAFT detector casts uint8 frames to float (0..255) before
torchvision's RAFT transform, which does not rescale floats, so RAFT sees inputs in [-1, 509].
FlowTS hands the same transform uint8 frames (realized) or floats in [0, 1] (differentiable), the
input ranges it documents, so RAFT sees [-1, 1].

Models load lazily (thread-safe) on first use, so constructing a pipeline is cheap. Readouts
live in ``phantom.readout`` and are fitted on ``realized`` features only.
"""
from __future__ import annotations

import json
import os
import threading
from typing import Callable, Dict, Optional

import numpy as np

from phantom import codec, config, jpegdct, temporalspec
from phantom.io import model_tag

KINDS = ("differentiable", "near_identity", "domain_changing")


def _device(device):
    import torch
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resize_u8(clip_u8: np.ndarray, size: int) -> np.ndarray:
    """vidaudit's ``decode_clip`` resize: per-frame cv2 INTER_LINEAR to ``size x size``."""
    import cv2
    if clip_u8.shape[1:3] == (size, size):
        return clip_u8
    return np.stack([cv2.resize(f, (size, size), interpolation=cv2.INTER_LINEAR) for f in clip_u8])


def _resize_float(frames, size: int, mode: str, antialias: bool):
    """Square frames ``[N, 3, s, s]`` -> ``[N, 3, size, size]`` (the float twin of a uint8 resize)."""
    import torch.nn.functional as F
    if frames.shape[-2] != frames.shape[-1]:
        raise ValueError("pipelines take square canonical frames")
    if frames.shape[-1] == size:
        return frames
    return F.interpolate(frames, size=(size, size), mode=mode, align_corners=False,
                         antialias=antialias)


class Pipeline:
    name = ""
    kind = ""
    dim = 0

    def __init__(self, device=None):
        self.device = _device(device)
        self.det = None                       # the official VidAudit detector
        self._lock = threading.Lock()

    def _official(self):
        """The official detector's loaded model (and processor/transform), loaded once."""
        with self._lock:
            return self.det._load()

    def prepare(self, clip_u8: np.ndarray):
        """CPU-side part of the realized path (thread-safe); identity by default."""
        return clip_u8

    def from_prepared(self, prepared) -> Optional[np.ndarray]:
        """Model part of the realized path."""
        raise NotImplementedError

    def realized(self, clip_u8: np.ndarray) -> Optional[np.ndarray]:
        return self.from_prepared(self.prepare(clip_u8))

    def differentiable(self, x):
        raise NotImplementedError


class ClipLP(Pipeline):
    """Official CLIP detector: CLIP ViT-B/32 image embeddings, mean-pooled over the frames."""
    name, kind, dim = "clip_lp", "differentiable", 512

    def __init__(self, device=None):
        super().__init__(device)
        from vidaudit.detectors.clip import CLIP
        self.det = CLIP(n_frames=config.T, device=str(self.device))

    def prepare(self, clip_u8):
        from PIL import Image
        _, processor = self._official()
        return processor(images=[Image.fromarray(f) for f in clip_u8],
                         return_tensors="pt")["pixel_values"]

    def _embed(self, pixel_values):
        model, _ = self._official()
        return model.visual_projection(model.vision_model(pixel_values=pixel_values).pooler_output)

    def from_prepared(self, pixel_values):
        import torch
        with torch.no_grad():
            return self._embed(pixel_values.to(self.device)).mean(0).double().cpu().numpy()

    def differentiable(self, x):
        import torch
        ip = self._official()[1].image_processor
        side = ip.size.shortest_edge
        if ip.crop_size.height != side or ip.crop_size.width != side:
            raise RuntimeError("the CLIP processor no longer crops to its resize size")
        b, t = x.shape[:2]
        frames = _resize_float(x.flatten(0, 1).float(), side, "bicubic", antialias=True)
        mean = torch.tensor(ip.image_mean, dtype=frames.dtype, device=frames.device).view(1, 3, 1, 1)
        std = torch.tensor(ip.image_std, dtype=frames.dtype, device=frames.device).view(1, 3, 1, 1)
        return self._embed((frames.clamp(0, 1) - mean) / std).view(b, t, -1).mean(1)


class ClipH264(ClipLP):
    """CLIP-LP behind the canonical H.264 round trip; BPDA replaces the codec by the identity."""
    name, kind = "clip_h264", "near_identity"

    def prepare(self, clip_u8):
        return super().prepare(codec.roundtrip(clip_u8))


class ReStraV(Pipeline):
    """Official ReStraV detector: 21 trajectory-geometry statistics of frozen DINOv2 ViT-S/14
    tokens (frames in [0, 1] without ImageNet normalization, as in vidaudit)."""
    name, kind, dim = "restrav", "differentiable", 21

    def __init__(self, device=None):
        super().__init__(device)
        from vidaudit.detectors.restrav import ReStraV as Official
        self.det = Official(n_frames=config.T, device=str(self.device))

    def prepare(self, clip_u8):
        return _resize_u8(clip_u8, self.det.size)

    def _geometry(self, frames, b: int):
        """Frames ``[B * T, 3, s, s]`` in [0, 1] -> ``[B, 21]`` (the body of features())."""
        import torch
        feats = self._official().forward_features(frames)
        tokens = torch.cat([feats["x_norm_clstoken"].unsqueeze(1), feats["x_norm_patchtokens"]], dim=1)
        return self.det._features_from_Z(tokens.flatten(1).view(b, -1, tokens[0].numel()))

    def from_prepared(self, frames_u8):
        import torch
        x = torch.from_numpy(frames_u8).permute(0, 3, 1, 2).float().to(self.device) / 255.0
        with torch.no_grad():
            return self._geometry(x, 1)[0].double().cpu().numpy()

    def differentiable(self, x):
        frames = _resize_float(x.flatten(0, 1).float(), self.det.size, "bilinear", antialias=False)
        return self._geometry(frames, x.shape[0])


class FlowTS(Pipeline):
    """Official RAFT detector: RAFT-Large flow of consecutive frames at 256 x 256, average-pooled
    to a 32 x 32 grid, through the 13 TemporalSpec statistics of its first T - 1 frames."""
    name, kind, dim = "flow_ts", "differentiable", temporalspec.N_FEATURES

    def __init__(self, device=None):
        super().__init__(device)
        from vidaudit.detectors.raft import RAFT
        self.det = RAFT(n_frames=config.T, device=str(self.device))
        self.target_frames = self.det.n_frames - 1

    def prepare(self, clip_u8):
        return _resize_u8(clip_u8, self.det.size)

    def block_flow(self, frames):
        """Frames ``[T, 3, s, s]`` (uint8, or float in [0, 1]) -> pooled flow ``[T - 1, 2, G, G]``."""
        import torch.nn.functional as F
        model, tf = self._official()
        img1, img2 = tf(frames[:-1], frames[1:])
        flow = model(img1, img2, num_flow_updates=self.det.iters)[-1]
        return F.adaptive_avg_pool2d(flow, (self.det.grid, self.det.grid))

    def from_prepared(self, frames_u8):
        import torch
        from vidaudit.features import feature_vector
        x = torch.from_numpy(frames_u8).permute(0, 3, 1, 2).to(self.device)
        with torch.no_grad():
            flow = self.block_flow(x).detach().cpu().float()
        v = feature_vector(self.det._flow_to_mv(flow), target_frames=self.target_frames)
        return None if v is None else np.asarray(v, dtype=np.float64)

    def differentiable(self, x):
        import torch
        out = []
        for clip in x:
            frames = _resize_float(clip.float(), self.det.size, "bilinear", antialias=False)
            flow = self.block_flow(frames)
            f = temporalspec.features_torch(flow[:, 0], flow[:, 1], self.target_frames)
            if f is None:
                f = torch.full((self.dim,), float("nan"), dtype=torch.float64, device=x.device)
            out.append(f)
        return torch.stack(out)


def _straight_through(soft, real):
    """Standard BPDA at the motion field: the value of ``real`` (realized, a constant) and
    the gradient of ``soft`` (the proxy's). Written real + (soft - soft.detach()) rather than
    soft + (real - soft).detach(): the same estimator, with a forward value bit-identical to ``real``. Entries where
    the proxy is not finite take ``real`` with no gradient."""
    import torch
    with torch.no_grad():
        real = torch.as_tensor(real if torch.is_tensor(real) else np.asarray(real)).to(device=soft.device,
                                                                                         dtype=soft.dtype)
    if real.shape != soft.shape:
        raise ValueError(f"straight-through: realized {tuple(real.shape)} vs proxy {tuple(soft.shape)}")
    delta = soft - soft.detach()
    return real + torch.where(torch.isfinite(soft.detach()), delta, torch.zeros_like(delta))


class _StraightThrough:
    """Straight-through mode of a pipeline with an attached proxy of its non-differentiable stage (module contract)."""
    straight_through = False
    st_fallbacks = 0
    _st_last = None

    def set_straight_through(self, on: bool) -> None:
        self.straight_through, self.st_fallbacks, self._st_last = bool(on), 0, None

    def _st_prepared(self, clip):
        """``prepare`` of the iterate rounded to 8 bits (the realized check's own encode and parse), or None if the
        encode yields no usable bitstream (codec.EncodeError; the realized check scores that as not evading). Cached on
        the rounded clip: APGD asks for its loss and then its gradient at the same iterate."""
        import hashlib
        from phantom import clips
        from phantom.codec import EncodeError
        u8 = np.ascontiguousarray(clips.realize(clip))
        key = hashlib.sha1(u8.tobytes()).digest()
        if self._st_last is None or self._st_last[0] != key:
            try:
                prepared = self.prepare(u8)
            except EncodeError:
                prepared = None
            self._st_last = (key, prepared)
        return self._st_last[1]

    def _st_fallback(self, why: str) -> None:
        """A clip whose realized iterate gives no field keeps the proxy's forward pass for this call; the first case
        after attaching is printed, the rest only counted (``st_fallbacks``)."""
        self.st_fallbacks += 1
        if self.st_fallbacks == 1:
            print(f"WARNING {self.name} straight-through: {why}; the proxy's forward pass stands in "
                  "(further cases counted in st_fallbacks)", flush=True)


class _CodecPipeline(_StraightThrough, Pipeline):
    """Pipelines that read the canonical bitstream's motion field (domain-changing stage)."""
    kind = "domain_changing"

    def __init__(self, device=None):
        super().__init__(device)
        self._surrogate: Optional[Callable] = None

    def attach_surrogate(self, surrogate: Callable) -> None:
        """BPDA proxy: a differentiable map [B, T, 3, H, W] -> [B, dim] standing in for phi . S."""
        self._surrogate = surrogate
        self.set_straight_through(False)

    def differentiable(self, x):
        if self._surrogate is None:
            raise RuntimeError(f"{self.name}: the codec stage is not differentiable; attach a surrogate")
        if self.straight_through:                   # subclasses with a straight-through path override this
            raise RuntimeError(f"{self.name}: no straight-through path")
        return self._surrogate(x)


class CodecMV(_CodecPipeline):
    """Official TemporalSpec detector: the 13 TemporalSpec statistics of the canonical
    bitstream's 16 x 16 macroblock motion field (every frame that carries motion)."""
    name, dim = "codec_mv", temporalspec.N_FEATURES

    def __init__(self, device=None):
        super().__init__(device)
        from vidaudit.detectors.temporalspec import TemporalSpec
        self.det = TemporalSpec(mb=config.MB)

    def prepare(self, clip_u8):
        return codec.motion_field(clip_u8)

    def from_prepared(self, mv):
        return temporalspec.features(mv, target_frames=self.det.target_frames)

    def differentiable(self, x):
        """The surrogate's 13 statistics; in straight-through mode, standard BPDA at the motion field (the codec stage
        S): the torch statistics (features_torch) of the realized (dx, dy) of the iterate's bitstream, with the gradient
        through the proxy's displacements, so the statistics' gradient is taken at the realized field. Their value is
        then set to the official statistics of that field (``from_prepared``, the realized check's own): the two agree
        to rounding, except where a rounding tie flips one of the extractor's selection steps."""
        import torch
        if not self.straight_through:
            return super().differentiable(x)
        if self._surrogate is None or not hasattr(self._surrogate, "displacements"):
            raise RuntimeError("codec_mv: straight-through needs a surrogate with a displacement field (S3, S3Cal)")
        out = []
        for clip in x:
            dx, dy = self._surrogate.displacements(clip)
            mv = self._st_prepared(clip)
            f = None
            if mv is not None:
                rdx, rdy = temporalspec.displacements(mv)
                f = temporalspec.features_torch(_straight_through(dx, rdx), _straight_through(dy, rdy),
                                                self.det.target_frames)
                real = self.from_prepared(mv)
                f = None if f is None or real is None else _straight_through(f, real)
            if f is None:                           # no realized feature vector: the proxy's own statistics
                self._st_fallback("no usable bitstream" if mv is None else "no realized feature vector")
                f = temporalspec.features_torch(dx, dy, self.det.target_frames)
            if f is None:
                f = torch.full((self.dim,), float("nan"), dtype=torch.float64, device=x.device)
            out.append(f)
        return torch.stack(out)


class MVCNN(_CodecPipeline):
    """A small CNN over the canonical macroblock motion field (phantom.mvcnn), one model per
    dataset and fold, selected with ``use`` (trained by experiments/pr_mvcnn.py). Its gradient
    path feeds the attached surrogate's displacement field to the same CNN."""
    name, dim = "mv_cnn", 1

    def __init__(self, device=None):
        super().__init__(device)
        self._models, self.model = {}, None

    def use(self, dataset: str, fold: int) -> None:
        key = (dataset, int(fold), model_tag())
        if key not in self._models:
            import torch
            from phantom import mvcnn
            m = mvcnn.net().to(self.device)
            path = os.path.join(config.data_dir(), "phantom", "mvcnn", dataset, f"fold{int(fold)}{model_tag()}.pt")
            m.load_state_dict(torch.load(path, map_location=self.device))
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self._models[key] = m
        self.model = self._models[key]

    def prepare(self, clip_u8):
        return codec.motion_field(clip_u8)

    def from_prepared(self, mv):
        import torch
        from phantom import mvcnn
        if self.model is None:
            raise RuntimeError("mv_cnn: call use(dataset, fold) first")
        dx, dy = temporalspec.displacements(mv)
        with torch.no_grad():
            return np.array([float(self.model(mvcnn.stack(dx, dy)[None].to(self.device))[0, 0])])

    def differentiable(self, x):
        import torch
        from phantom import mvcnn
        if getattr(self._surrogate, "end_to_end", False):           # a learned surrogate of the whole
            return self._surrogate(x)                               # pipeline (pixels -> logit), E4
        if self._surrogate is None or not hasattr(self._surrogate, "displacements"):
            raise RuntimeError("mv_cnn: attach a surrogate with a displacement field (S3) or an end-to-end one")
        if self.straight_through:                   # standard BPDA at the field: the realized (dx, dy), proxy gradient
            out = []
            for clip in x:
                dx, dy = self._surrogate.displacements(clip)
                mv = self._st_prepared(clip)
                if mv is None:
                    self._st_fallback("no usable bitstream")
                else:
                    rdx, rdy = temporalspec.displacements(mv)
                    dx, dy = _straight_through(dx, rdx), _straight_through(dy, rdy)
                out.append(self.model(mvcnn.stack(dx, dy)[None])[0])
            return torch.stack(out).to(torch.float64)
        out = [self.model(mvcnn.stack(*self._surrogate.displacements(clip))[None])[0] for clip in x]
        return torch.stack(out).to(torch.float64)



class MVMobile(_CodecPipeline):
    """MV-MobileNet, our re-implementation of the motion-vector detector of Groenquist et al. (phantom.mvmobile): a
    MobileNetV3 over per-frame past/future macroblock vectors and their information masks, one model per dataset and
    fold (experiments/mvmobile_train.py), selected with ``use``. Its gradient path feeds the attached surrogate's
    displacement field through the same network, split into past and future channels by the clean clip's field
    (``set_clean``, called when a surrogate is attached)."""
    name, dim = "mv_mobile", 1

    def __init__(self, device=None):
        super().__init__(device)
        self._models, self.model, self.stats, self._clean = {}, None, None, None

    def use(self, dataset: str, fold: int) -> None:
        key = (dataset, int(fold), model_tag())
        if key not in self._models:
            import torch
            from phantom import mvmobile
            d = os.path.join(config.data_dir(), "phantom", "mvmobile", dataset)
            m = mvmobile.net().to(self.device)
            m.load_state_dict(torch.load(os.path.join(d, f"fold{int(fold)}{model_tag()}.pt"), map_location=self.device))
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            with open(os.path.join(d, f"fold{int(fold)}{model_tag()}.json")) as f:
                stats = tuple(json.load(f)["stats"])
            self._models[key] = (m, stats)
        self.model, self.stats = self._models[key]

    def prepare(self, clip_u8):
        return codec.motion_field(clip_u8)

    def from_prepared(self, mv):
        import torch
        from phantom import mvmobile
        if self.model is None:
            raise RuntimeError("mv_mobile: call use(dataset, fold) first")
        dx, dy = temporalspec.displacements(mv)
        past, fut = mvmobile.structure(mv)
        with torch.no_grad():
            ch = mvmobile.channels(dx, dy, past, fut, self.stats)[None].to(self.device)
            return np.array([float(mvmobile.clip_logit(self.model, ch)[0])])

    def set_clean(self, mv) -> None:
        from phantom import mvmobile
        self._clean = mvmobile.structure(mv)

    def differentiable(self, x):
        import torch
        from phantom import mvmobile
        if getattr(self._surrogate, "end_to_end", False):           # a learned surrogate of the whole pipeline
            return self._surrogate(x)
        if self._surrogate is None or not hasattr(self._surrogate, "displacements") or self._clean is None:
            raise RuntimeError("mv_mobile: attach a surrogate with a displacement field (S3, S3Cal, RAFT proxy)")
        if self.straight_through:                   # standard BPDA at the field: the realized (dx, dy) and past/future
            out = []                                # split of the iterate's own bitstream, proxy gradient
            for clip in x:
                dx, dy = self._surrogate.displacements(clip)
                mv = self._st_prepared(clip)
                if mv is None:
                    self._st_fallback("no usable bitstream")
                    past, fut = self._clean
                else:
                    rdx, rdy = temporalspec.displacements(mv)
                    dx, dy = _straight_through(dx, rdx), _straight_through(dy, rdy)
                    past, fut = mvmobile.structure(mv)
                ch = mvmobile.channels(dx, dy, past, fut, self.stats)[None].to(self.device)
                out.append(mvmobile.clip_logit(self.model, ch))
            return torch.stack(out).to(torch.float64)
        past, fut = self._clean
        out = [mvmobile.clip_logit(self.model, mvmobile.channels(*self._surrogate.displacements(clip), past, fut,
                                                                 self.stats)[None].to(self.device)) for clip in x]
        return torch.stack(out).to(torch.float64)

class _Concat(Pipeline):
    """Members' features concatenated in order; the codec member's surrogate drives its gradient."""
    kind = "domain_changing"
    members: tuple = ()

    def __init__(self, device=None):
        super().__init__(device)
        self.parts = tuple(m(device) for m in self.members)

    def prepare(self, clip_u8):
        return tuple(p.prepare(clip_u8) for p in self.parts)

    def from_prepared(self, prepared):
        feats = [p.from_prepared(q) for p, q in zip(self.parts, prepared)]
        return None if any(f is None for f in feats) else np.concatenate(feats)

    def attach_surrogate(self, surrogate: Callable) -> None:
        self.parts[0].attach_surrogate(surrogate)

    def differentiable(self, x):
        import torch
        return torch.cat([p.differentiable(x).to(torch.float64) for p in self.parts], dim=1)


class FusionLR(_Concat):
    """Codec-MV and ReStraV features concatenated (13 + 21) under one readout: the learned fusion
    of a domain-changing and a differentiable detector (VidAudit's 34-d XSFF construction). Its
    gradient path combines the codec surrogate with ReStraV's exact gradient."""
    name, dim, members = "fusion_lr", temporalspec.N_FEATURES + ReStraV.dim, (CodecMV, ReStraV)


class FusionOR(_Concat):
    """Codec-MV or CLIP-LP: flags a clip when either detector flags it (readout.OrReadout over the
    concatenated 13 + 512 features, per-channel thresholds meeting the target FPR jointly)."""
    name, dim, members = "fusion_or", temporalspec.N_FEATURES + ClipLP.dim, (CodecMV, ClipLP)


class _StreamBase(Pipeline):
    """STREAM's bitstream representations (phantom.stream) under a model per dataset and fold
    (experiments/pr_stream_train.py). The feature is the logit margin, logit(generated) -
    logit(real), of the release's two-way classifier on the 8 test segments."""
    dim = 1
    keys: tuple = ()

    def __init__(self, device=None):
        super().__init__(device)
        self._models, self.model = {}, None

    def use(self, dataset: str, fold: int) -> None:
        key = (dataset, int(fold), model_tag())
        if key not in self._models:
            import torch
            from phantom import stream
            m = stream.net(self.name, pretrained=False).to(self.device)
            path = os.path.join(config.data_dir(), "phantom", "stream", self.name, dataset, f"fold{int(fold)}{model_tag()}.pt")
            m.load_state_dict(torch.load(path, map_location=self.device))
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self._models[key] = m
        self.model = self._models[key]

    def prepare(self, clip_u8):
        from phantom import stream
        return stream.realize(clip_u8)

    def _margin(self, inputs):
        if self.model is None:
            raise RuntimeError(f"{self.name}: call use(dataset, fold) first")
        out = self.model({k: v[None].to(self.device) if v.dim() == 4 else v.to(self.device) for k, v in inputs.items()})
        return out[:, 1] - out[:, 0]

    def from_prepared(self, rep):
        import torch
        from phantom import stream
        with torch.no_grad():
            return np.array([float(self._margin(stream.test_sample(rep, keys=self.keys))[0])])


class Stream(_StreamBase):
    """STREAM (Zhu et al., ICML 2026): I-frame, accumulated motion vectors and residuals of an
    MPEG-4 Part 2 bitstream. Gradient path (BPDA, straight-through): the forward pass computes the
    realized bitstream's representations, the backward pass takes decoding as the identity on
    pixels and the motion vectors as constants, so the I-frame and residual channels carry the
    gradient. Only the resize rounding separates its value from ``realized``."""
    name, kind, keys = "stream", "near_identity", ("iframe", "residual", "mv")

    def differentiable(self, x):
        import torch
        import torch.nn.functional as F
        from phantom import clips, stream
        mean = torch.tensor(stream.MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        std = torch.tensor(stream.STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        lo = (stream.SCALE - stream.CROP) // 2

        def scale_crop(frames):                                  # StreamGroupScale + CenterCrop, in float
            y = F.interpolate(frames, size=(stream.SCALE, stream.SCALE), mode="bilinear", align_corners=False)
            return y[..., lo:lo + stream.CROP, lo:lo + stream.CROP]

        margins = []
        for clip in x:
            u8 = clips.realize(clip)
            bgr, src, has = stream.decoded(u8)
            dec = torch.from_numpy(np.ascontiguousarray(bgr[..., ::-1])).to(clip).permute(0, 3, 1, 2) / 255.0
            xs = (clip + (dec - clip).detach()) * 255.0              # value: decoded frames; gradient: identity
            iframes, residuals, mvs = [], [], []
            for t in stream.test_positions(len(u8)):
                g0 = (t // stream.GOP) * stream.GOP
                iframes.append(xs[g0])
                _, mv, _ = stream.representation(bgr, src, has, t)
                if t == g0 or not has[t]:
                    res = torch.zeros_like(xs[t])
                else:
                    s = torch.from_numpy(src[t]).to(clip.device).long()
                    res = (xs[t] - xs[g0][:, s[..., 1], s[..., 0]]).flip(0)      # RGB -> BGR, as the loader
                residuals.append(torch.clamp(res + 128.0, 0.0, 255.0))
                mvs.append(stream.center_crop(stream.scale(stream.mv_u8(mv))))
            inputs = {"iframe": (scale_crop(torch.stack(iframes)) / 255.0 - mean) / std,
                      "residual": (scale_crop(torch.stack(residuals)) / 255.0 - 0.5) / std,
                      "mv": stream.tensors({"mv": mvs})["mv"].to(clip)}
            margins.append(self._margin(inputs)[0])
        return torch.stack(margins)[:, None].to(torch.float64)


class StreamMV(_StraightThrough, _StreamBase):
    """The release's motion-vector model (representation "mv", CoViAR's MV branch): a ResNet-18 on
    the accumulated motion vectors alone. Domain-changing: a first-order attack needs a surrogate
    of the motion vectors."""
    name, kind, keys = "stream_mv", "domain_changing", ("mv",)

    def __init__(self, device=None):
        super().__init__(device)
        self._surrogate: Optional[Callable] = None

    def attach_surrogate(self, surrogate: Callable) -> None:
        self._surrogate = surrogate
        self.set_straight_through(False)

    def differentiable(self, x):
        import torch
        if getattr(self._surrogate, "end_to_end", False):           # a learned surrogate of the whole
            return self._surrogate(x)                               # pipeline (pixels -> margin)
        if self._surrogate is None or not hasattr(self._surrogate, "stream_mv"):
            raise RuntimeError("stream_mv: attach a surrogate with an accumulated-motion field")
        if self.straight_through:                   # standard BPDA at the model input: the realized [8, 2, 224, 224]
            from phantom import stream              # accumulated-MV input (test_sample), proxy gradient
            out = []
            for clip in x:
                mv = self._surrogate.stream_mv(clip)
                rep = self._st_prepared(clip)
                if rep is None:
                    self._st_fallback("no usable bitstream")
                else:
                    with torch.no_grad():
                        real = stream.test_sample(rep, keys=self.keys)["mv"]
                    mv = _straight_through(mv, real)
                out.append(self._margin({"mv": mv})[0])
            return torch.stack(out)[:, None].to(torch.float64)
        return torch.stack([self._margin({"mv": self._surrogate.stream_mv(clip)})[0] for clip in x])[:, None].to(torch.float64)


class SoftMV(Pipeline):
    """The certified soft-motion detector (paper method): soft block-matching features (phantom.softmotion) read by a
    model trained per dataset and fold (experiments/softmv_train.py; phantom.certnet). Differentiable end to end, so
    gradient attacks use the true gradient (no proxy); the only non-differentiable stage is 8-bit rounding. The model
    is chosen by env SOFTMV_MODEL = <variant>_<arch>/eps<e> (default soft8_small/eps2) under
    $DATA_DIR/phantom/softmv_models/<SOFTMV_TAG, default v1>/<dataset>/. Output: the model logit (dim 1)."""
    name, kind, dim = "softmv", "differentiable", 1

    def __init__(self, device=None):
        super().__init__(device)
        self.spec = os.environ.get("SOFTMV_MODEL", "soft8_small/eps2")
        self._models, self.model = {}, None

    def use(self, dataset: str, fold: int) -> None:
        import torch
        from phantom import certnet, softmotion
        key = (dataset, int(fold), model_tag())
        if key not in self._models:
            arch_dir, eps_dir = self.spec.split("/")
            variant, arch = arch_dir.rsplit("_", 1)
            path = os.path.join(config.data_dir(), "phantom", "softmv_models", os.environ.get("SOFTMV_TAG", "v1"),
                                dataset, arch_dir, eps_dir, f"fold{int(fold)}.pt")
            st = torch.load(path, map_location=self.device)
            names = {n: i for i, n in enumerate(softmotion.channel_names())}
            sel = [names[c] for c, _ in certnet.groups(variant)]
            t1 = config.T - 1
            build = {"small": lambda: certnet.net(len(sel) * t1), "lin": lambda: certnet.linear(len(sel) * t1),
                     "mobile": lambda: certnet.perframe(len(sel), t1)}
            m = build[arch]().to(self.device)
            m.load_state_dict(st["model"])
            m.eval()
            for q in m.parameters():
                q.requires_grad_(False)
            mean = torch.as_tensor(st["mean"], dtype=torch.float32, device=self.device)
            std = torch.as_tensor(st["std"], dtype=torch.float32, device=self.device)
            self._models[key] = (m, sel, mean, std)
        self.model = self._models[key]

    def _logit(self, x255):
        """x255 [B, T, 3, H, W] float in gray levels -> [B, 1] logit (differentiable)."""
        from phantom import softmotion
        if self.model is None:
            raise RuntimeError("softmv: call use(dataset, fold) first")
        m, sel, mean, std = self.model
        f = softmotion.features(x255)[:, sel]                       # [B, C, T-1, G, G]
        f = f.reshape(f.shape[0], -1, f.shape[-2], f.shape[-1])
        return m((f - mean) / std)

    def from_prepared(self, clip_u8):
        import torch
        x = torch.from_numpy(np.ascontiguousarray(clip_u8)).to(self.device).permute(0, 3, 1, 2).float()[None]
        with torch.no_grad():
            return np.array([float(self._logit(x)[0, 0])])

    def differentiable(self, x):
        import torch
        return self._logit(x * 255.0).to(torch.float64)


class FareLP(Pipeline):
    """Robust-encoder detector (R&D route, 2026-10-15): a frozen robust CLIP vision encoder (phantom.fare: FARE2/FARE4,
    or OpenAI CLIP ViT-L/14 as the non-robust twin; env FARE_MODEL, default fare4) embeds every frame, the mean of the
    normalized frame embeddings is re-normalized and scored by a linear probe trained per dataset and fold
    (experiments/fare_probe.py; weights from results/<env FARE_PROBE, default fare_probe_<model>>/sh_<FARE_PROBE_SHARD,
    default 0>.json, or all shards merged with FARE_PROBE_SHARD=all); env FARE_FT_DIR loads the fine-tuned blocks of
    experiments/fare_daft.py (<dir>/<dataset>/fold<f>.pt) for each dataset and fold; env FARE_USE_AS=<dataset>:<fold> loads that
    trained model whatever dataset and fold use() is called with (cross-benchmark attacks).
    Differentiable end to end (true gradients); output: the probe logit (dim 1)."""
    name, kind, dim = "fare_lp", "differentiable", 1

    def __init__(self, device=None):
        super().__init__(device)
        self.model_name = os.environ.get("FARE_MODEL", "fare4")
        self.probe_job = os.environ.get("FARE_PROBE", f"fare_probe_{self.model_name}")
        self._enc, self._doc, self.probe = None, None, None

    def use(self, dataset: str, fold: int) -> None:
        import json
        import torch
        from phantom import fare
        if self._enc is None:
            self._enc = (fare.load_openai(self.device) if self.model_name == "openai"
                         else fare.load(self.model_name, self.device))
            shard = os.environ.get("FARE_PROBE_SHARD", "0")
            paths = (sorted(__import__("glob").glob(f"results/{self.probe_job}/sh_*.json")) if shard == "all"
                     else [f"results/{self.probe_job}/sh_{int(shard):04d}.json"])
            self._doc = {"datasets": {}}
            for pth in paths:
                with open(pth) as f:
                    for ds_, v in json.load(f)["datasets"].items():
                        self._doc["datasets"].setdefault(ds_, {"folds": {}})["folds"].update(v["folds"])
        if os.environ.get("FARE_USE_AS"):                 # "<dataset>:<fold>": a trained model applied to another set
            dataset, fold = os.environ["FARE_USE_AS"].split(":")[0], int(os.environ["FARE_USE_AS"].split(":")[1])
        ft = os.environ.get("FARE_FT_DIR")
        if ft:                                            # fine-tuned blocks of this dataset and fold (fare_daft)
            st = torch.load(os.path.join(ft, dataset, f"fold{int(fold)}.pt"), map_location=self.device)
            self._enc.load_state_dict(st["enc"], strict=False)
        r = self._doc["datasets"][dataset]["folds"][str(int(fold))]
        self.probe = (torch.tensor(r["probe_w"], dtype=torch.float32, device=self.device),
                      float(r["probe_b"]))
        self.head = None
        if r.get("head_type") == "drift":                  # the paper's appearance + drift head (fare_daft HEAD=drift)
            from phantom import drift
            self.head = drift.head(t=config.T).to(self.device)
            self.head.load_state_dict(torch.load(r["ft_checkpoint"], map_location=self.device)["head"])
            self.head.eval()
            for q in self.head.parameters():
                q.requires_grad_(False)

    def _logit(self, x01):
        """x01 [B, T, 3, H, W] in [0, 1] -> [B, 1] probe logit (differentiable)."""
        from phantom import fare
        if self.probe is None:
            raise RuntimeError("fare_lp: call use(dataset, fold) first")
        b, t = x01.shape[:2]
        f = fare.embed(self._enc, x01.reshape(b * t, *x01.shape[2:])).view(b, t, -1)
        if self.head is not None:
            return self.head(f)[:, None]
        e = f.mean(1)
        e = e / e.norm(dim=-1, keepdim=True)
        w, bias = self.probe
        return (e @ w + bias)[:, None]

    def from_prepared(self, clip_u8):
        import torch
        from phantom import clips
        with torch.no_grad():
            return np.array([float(self._logit(clips.to_tensor(clip_u8).to(self.device)[None])[0, 0])])

    def differentiable(self, x):
        import torch
        return self._logit(x).to(torch.float64)


class SemAdv(Pipeline):
    """USENIX Security 2026 robust deepfake detector (Shahjahan et al.; phantom.semadv), the robust-by-design image
    competitor with released code, scored frame by frame: mean frame logit over all T frames. Head per dataset and
    fold from experiments/semadv_train.py (<env SEMADV_DIR, default $DATA_DIR/phantom/semadv/head>/<ds>/fold<k>.pt).
    realized: the seeded shuffle and R3 draws of experiments/semadv_extract.py (deterministic). differentiable: the
    whole model (CLIP, MM-BSN, noise projector, head) with fresh draws at every call, frames in checkpointed chunks
    of env SEMADV_CHUNK (default 2) so the gradient fits in memory. Output: the clip logit (dim 1)."""
    name, kind, dim = "semadv", "differentiable", 1

    def __init__(self, device=None):
        super().__init__(device)
        self._bb, self.head, self._key = None, None, None

    def use(self, dataset: str, fold: int) -> None:
        import torch
        from phantom import semadv
        if self._bb is None:
            self._bb = semadv.Backbone(self.device)
        if self._key == (dataset, int(fold)):
            return
        d = os.environ.get("SEMADV_DIR", os.path.join(config.data_dir(), "phantom", "semadv", "head"))
        st = torch.load(os.path.join(d, dataset, f"fold{int(fold)}.pt"), map_location=self.device)
        self.head = semadv.build_head(self.device)
        self.head.load_state_dict(st["head"])
        self.head.eval()
        for q in self.head.parameters():
            q.requires_grad_(False)
        self._key = (dataset, int(fold))

    def _clip_logit(self, x01, seeded: bool):
        """x01 [T, 3, H, W] in [0, 1] -> scalar clip logit."""
        import torch
        from torch.utils.checkpoint import checkpoint
        from phantom import semadv
        if self.head is None:
            raise RuntimeError("semadv: call use(dataset, fold) first")
        xn = semadv.normalize_frames(x01)
        if seeded:
            gen = torch.Generator().manual_seed(semadv.SEED)
            return self.head(self._bb.branches(xn, gen)).mean()
        k = int(os.environ.get("SEMADV_CHUNK", "2"))
        parts = [checkpoint(lambda z: self.head(self._bb.branches(z, None)), xn[j:j + k], use_reentrant=False)
                 for j in range(0, len(xn), k)]
        return torch.cat(parts).mean()

    def from_prepared(self, clip_u8):
        import torch
        from phantom import clips
        with torch.no_grad():
            return np.array([float(self._clip_logit(clips.to_tensor(clip_u8).to(self.device), seeded=True))])

    def differentiable(self, x):
        import torch
        return torch.stack([self._clip_logit(xb, seeded=False) for xb in x])[:, None].to(torch.float64)


class D3(Pipeline):
    """D3 (Zheng et al., ICCV 2025), training-free and used as shipped (2026-10-25): XCLIP-B/16 embeds 8
    evenly spaced frames of the clip (its cross-frame message tokens tie exactly 8; D3's setting) at 224 px with CLIP
    normalization, the second-order temporal difference of the frame embeddings is taken, and the
    native score is minus the mean over dimensions of its standard deviation over time (higher = more likely
    generated), as in vidaudit/detectors/d3.py. Differentiable end to end; output: the native score (dim 1), so its
    readout is the identity."""
    name, kind, dim = "d3", "differentiable", 1
    _HF = "microsoft/xclip-base-patch16"

    def __init__(self, device=None):
        super().__init__(device)
        self._model = None

    def use(self, dataset: str, fold: int) -> None:          # training-free: nothing per dataset or fold
        if self._model is None:
            import torch
            from transformers import XCLIPModel
            # the full model, then its vision tower: XCLIPVisionModel.from_pretrained leaves every vision weight
            # randomly initialized with recent transformers (the checkpoint stores them under vision_model.*)
            full, info = XCLIPModel.from_pretrained(self._HF, output_loading_info=True)
            missing = [k for k in info["missing_keys"] if k.startswith("vision_model.")]
            if missing:
                raise RuntimeError(f"d3: {len(missing)} vision weights missing from {self._HF}, e.g. {missing[:3]}")
            self._model = full.vision_model.to(self.device).eval()
            print(f"d3: loaded {self._HF} vision tower ({sum(p.numel() for p in self._model.parameters()) / 1e6:.1f}M "
                  "params, no missing vision weights)", flush=True)
            for q in self._model.parameters():
                q.requires_grad_(False)
            self._mean = torch.tensor((0.48145466, 0.4578275, 0.40821073), device=self.device).view(1, 3, 1, 1)
            self._std = torch.tensor((0.26862954, 0.26130258, 0.27577711), device=self.device).view(1, 3, 1, 1)

    def _score(self, x01):
        """x01 [B, T, 3, H, W] in [0, 1] -> [B, 1] native D3 score (differentiable)."""
        import torch
        if self._model is None:
            self.use("", 0)
        idx = torch.linspace(0, x01.shape[1] - 1, 8, device=x01.device).round().long()   # XCLIP ties 8 frames
        x01 = x01[:, idx]
        b, t = x01.shape[:2]
        x = torch.nn.functional.interpolate(x01.reshape(b * t, *x01.shape[2:]), size=(224, 224), mode="bilinear",
                                            align_corners=False, antialias=True)
        f = self._model(pixel_values=(x - self._mean) / self._std).pooler_output.float().view(b, t, -1)
        d2 = f[:, 2:] - 2.0 * f[:, 1:-1] + f[:, :-2]
        return -d2.std(dim=1, unbiased=True).mean(dim=-1, keepdim=True)

    def from_prepared(self, clip_u8):
        import torch
        from phantom import clips
        with torch.no_grad():
            return np.array([float(self._score(clips.to_tensor(clip_u8).to(self.device)[None])[0, 0])])

    def differentiable(self, x):
        import torch
        return self._score(x).to(torch.float64)


class JpegDCT(_CodecPipeline):
    """JPEG-domain detector (held-out pipeline): for each channel and DCT frequency, the histogram of the
    quantized 8 x 8 block coefficients that a JPEG of each frame at ``quality`` stores (phantom.jpegdct,
    3 x 64 x 9 = 1728 features). The stage maps pixels to quantized coefficients and the decision depends on
    these alone, so it is domain-changing like the motion field; unlike the motion field it has a faithful
    differentiable proxy, the differentiable JPEG (surrogates.attach_djpeg)."""
    name, kind, dim = "jpeg_dct", "domain_changing", jpegdct.DIM
    quality = jpegdct.QUALITY

    def prepare(self, clip_u8):
        return jpegdct.quantize(clip_u8, self.quality)

    def from_prepared(self, coefs):
        return jpegdct.features(coefs)


REGISTRY: Dict[str, type] = {p.name: p for p in (ClipLP, ReStraV, FlowTS, ClipH264, CodecMV, MVCNN, MVMobile,
                                                  FusionLR, FusionOR, Stream, StreamMV, SoftMV, FareLP, SemAdv, D3,
                                                  JpegDCT)}


def get(name: str, device=None) -> Pipeline:
    if name not in REGISTRY:
        raise KeyError(f"unknown pipeline {name!r}; available: {sorted(REGISTRY)}")
    return REGISTRY[name](device=device)


__all__ = ["KINDS", "Pipeline", "ClipLP", "ReStraV", "ClipH264", "FlowTS", "CodecMV", "MVCNN", "MVMobile", "FusionLR", "FusionOR",
           "Stream", "StreamMV", "SoftMV", "FareLP", "SemAdv", "D3", "JpegDCT",
           "REGISTRY", "get"]
