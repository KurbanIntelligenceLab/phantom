# This file ports STREAM (github.com/ZzAR0/STREAM): its StreamFusionModel unchanged and its data loader in numpy.
# STREAM is released under the GNU Lesser General Public License 2.1, so this file is too (LICENSES/LGPL-2.1.txt),
# not under the repository's MIT license.
"""STREAM (Zhu et al., ICML 2026), the compressed-domain AIGV detector of github.com/ZzAR0/STREAM,
ported onto the harness's canonical clip.

The public release (LGPL-2.1, code only, no weights) reads three CoViAR representations of an
MPEG-4 Part 2 bitstream with 12-frame GOPs of P-frames: the GOP's I-frame, the motion vectors
accumulated back to that I-frame, and the residual of the current frame against the I-frame
sampled at the accumulated source positions. Its C loader (data_loader/coviar_data_loader.c) and
dataset (dataset.py) are reproduced here in numpy, line for line where it matters:

* ``encode`` is the stage S the loader assumes: MPEG-4 Part 2 at q:v 1 (CoViAR's re-encode), GOP 12,
  no B-frames, no scene-cut I-frames (the loader indexes frames as GOP_SIZE * gop + pos), and a
  single thread, so the bitstream is a deterministic function of the clip. The clip is encoded at
  its canonical 512 x 512; the loader then scales every representation to 256 x 256.
* ``decode`` -> BGR frames (swscale bicubic, as the loader converts them) and each frame's
  motion-vector side data.
* ``accumulate`` -> per pixel, its source position in the GOP's I-frame: a block whose vector is
  non-zero copies its source pixels' positions, every other pixel keeps its previous one
  (``create_and_load_mv_residual`` with accumulate=1). The MV representation is x - src, the
  residual is frame - I-frame[src] (BGR, int).
* ``test_positions`` / ``train_position`` are dataset.py's segment sampling for representation
  "stream"; ``to_u8`` its uint8 conversion (mv: trunc(mv * 127.5 / 20) + 128, residual: + 128,
  both clipped; iframe: BGR -> RGB), and ``scale`` StreamGroupScale (cv2 linear to 256, MV
  channels resized separately and NOT rescaled in value, as in the release).
* ``FusionNet`` is ``StreamFusionModel`` (two ResNet-18 encoders, motion-guided warp, gated fusion,
  dilated temporal convolution), unchanged; ``MVNet`` is the release's single-representation
  model for representation "mv" (CoViAR's MV branch: ResNet-18 with a 2-channel stem and input
  BatchNorm, logits averaged over segments).
* ``tensors`` turns the uint8 representations into the model's input exactly as ``_to_tensor``
  does (iframe: ImageNet normalization; residual: (x - 0.5) / std; mv: x - 0.5).
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np

from phantom import config

GOP = 12                   # dataset.GOP_SIZE
SEGMENTS = 8               # README: --num_segments 8 / --test_segments 8
SCALE, CROP = 256, 224     # model.scale_size, model.crop_size
MV_CLIP = 20               # dataset.clip_and_scale(img, 20); StreamFusionModel(mv_clip=20)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


_PICT = {1: "I", 2: "P", 3: "B", 4: "S"}       # AVPictureType (PyAV >= 14 returns the integer)


# ---- stage S: the MPEG-4 Part 2 bitstream -------------------------------------------------
def encode_cmd(path: str, height: int, width: int, fps: float = config.FPS, q: int = 1,
               motion_est: Optional[str] = None, me_range: Optional[int] = None, mbd: Optional[str] = None) -> list:
    """ffmpeg argv of the MPEG-4 Part 2 stage. The defaults are the canonical stage; ``q`` (quantizer), ``motion_est``
    (zero, epzs, xone), ``me_range`` and ``mbd`` (macroblock decision: simple, bits, rd) change the encoder's settings
    for the settings studies (experiments/encoder_settings.py) and keep the GOP structure the loader needs."""
    from phantom.codec import ffmpeg_exe
    extra = ((["-motion_est", motion_est] if motion_est else []) + (["-me_range", str(int(me_range))] if me_range else [])
             + (["-mbd", mbd] if mbd else []))
    return [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
            "-c:v", "mpeg4", "-q:v", str(int(q)), "-g", str(GOP), "-bf", "0", "-sc_threshold", "1000000000",
            *extra, "-pix_fmt", "yuv420p", "-threads", "1", "-f", "m4v", str(path)]


def encode(clip_u8: np.ndarray, path: str, fps: float = config.FPS, via_file: bool = False, **settings) -> str:
    clip_u8 = np.ascontiguousarray(clip_u8)
    if clip_u8.dtype != np.uint8 or clip_u8.ndim != 4 or clip_u8.shape[-1] != 3:
        raise ValueError(f"expected uint8 [T, H, W, 3]; got {clip_u8.dtype} {clip_u8.shape}")
    t, h, w, _ = clip_u8.shape
    cmd = encode_cmd(path, h, w, fps, **settings)
    if not via_file:
        try:
            r = subprocess.run(cmd, input=clip_u8.tobytes(), capture_output=True, timeout=600)
            if r.returncode == 0 and os.path.exists(path) and os.path.getsize(path) > 0:
                return path
        except subprocess.TimeoutExpired:               # a stalled pipe: fall back to the file below
            pass
    raw = f"{path}.rgb"                                 # pipe fallback, as phantom.codec.encode
    clip_u8.tofile(raw)
    try:
        r = subprocess.run([raw if a == "pipe:0" else a for a in cmd], capture_output=True, timeout=600)
    finally:
        if os.path.exists(raw):
            os.remove(raw)
    if r.returncode == 0 and os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    raise RuntimeError(f"mpeg4 encode failed ({r.returncode}): {r.stderr.decode(errors='replace')[:800]}")


def decode(path: str) -> Tuple[np.ndarray, List[Optional[np.ndarray]], List[str]]:
    """BGR frames [T, H, W, 3] uint8, each frame's motion vectors (None without side data), and
    picture types."""
    import av
    from av.codec.context import Flags2
    frames, motion, types = [], [], []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.flags2 |= Flags2.export_mvs
        for frame in container.decode(stream):
            frames.append(frame.reformat(format="bgr24", interpolation="BICUBIC").to_ndarray())
            try:
                mvs = frame.side_data.get("MOTION_VECTORS")
            except Exception:
                mvs = None
            motion.append(None if mvs is None else mvs.to_ndarray())
            types.append(_PICT.get(int(frame.pict_type), str(frame.pict_type)))
    if not frames:
        raise RuntimeError(f"no frames decoded: {path}")
    return np.stack(frames), motion, types


def accumulate(motion: List[Optional[np.ndarray]], types: List[str], h: int, w: int) -> np.ndarray:
    """int32 [T, H, W, 2] (src_x, src_y): each pixel's source in its GOP's I-frame (identity on
    I-frames). Sources are read from the previous frame's map, so block order does not matter."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.int32)
    ident = np.stack([xx, yy], -1)
    out = np.empty((len(motion), h, w, 2), np.int32)
    prev = ident.copy()
    for t, (mvs, kind) in enumerate(zip(motion, types)):
        if kind == "I" or t == 0:
            prev = ident.copy()
            out[t] = prev
            continue
        cur = prev.copy()
        if mvs is not None and len(mvs):
            if np.any(mvs["source"] != -1):
                raise RuntimeError("STREAM's loader assumes forward (P) references only")
            moving = mvs[(mvs["dst_x"] != mvs["src_x"]) | (mvs["dst_y"] != mvs["src_y"])]
            for bw, bh in sorted(set(zip(moving["w"].tolist(), moving["h"].tolist()))):
                m = moving[(moving["w"] == bw) & (moving["h"] == bh)]
                oy, ox = np.mgrid[-(bh // 2):bh // 2, -(bw // 2):bw // 2]
                dx = m["dst_x"].astype(np.int64)[:, None, None] + ox
                dy = m["dst_y"].astype(np.int64)[:, None, None] + oy
                sx = m["src_x"].astype(np.int64)[:, None, None] + ox
                sy = m["src_y"].astype(np.int64)[:, None, None] + oy
                k = (dx >= 0) & (dx < w) & (dy >= 0) & (dy < h) & (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
                cur[dy[k], dx[k]] = prev[sy[k], sx[k]]       # blocks tile the frame: no pixel written twice
        out[t] = cur
        prev = cur
    return out


def has_motion(motion: List[Optional[np.ndarray]]) -> np.ndarray:
    """Whether the loader would compute the representations of frame t (side data present)."""
    return np.array([m is not None for m in motion])


def representation(bgr: np.ndarray, src: np.ndarray, has: np.ndarray, t: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The loader's (iframe RGB, mv int32 [H, W, 2], residual int32 [H, W, 3] BGR) for frame t."""
    g0 = (t // GOP) * GOP
    h, w = bgr.shape[1:3]
    if t == g0 or not has[t]:                       # the loader leaves both arrays at zero
        return bgr[g0][..., ::-1], np.zeros((h, w, 2), np.int32), np.zeros((h, w, 3), np.int32)
    yy, xx = np.mgrid[0:h, 0:w]
    s = src[t]
    mv = np.stack([xx - s[..., 0], yy - s[..., 1]], -1).astype(np.int32)
    res = bgr[t].astype(np.int32) - bgr[g0][s[..., 1], s[..., 0]].astype(np.int32)
    return bgr[g0][..., ::-1], mv, res


# ---- dataset.py: segment sampling and uint8 conversion ------------------------------------
def gop_pos(frame_idx: int) -> Tuple[int, int]:
    gop_index, pos = frame_idx // GOP, frame_idx % GOP
    if pos == 0:
        gop_index, pos = gop_index - 1, GOP - 1
    return max(gop_index, 0), pos


def seg_range(n: int, seg: int, segments: int = SEGMENTS) -> Tuple[int, int]:
    n = max(n - 1, 1)
    size = max(float(n - 1) / segments, 1.0)
    b, e = int(np.floor(size * seg)), int(np.floor(size * (seg + 1)))
    if e <= b:
        e = b + 1
    b, e = max(0, b), min(e, n)
    if e <= b:
        b = max(0, n - 1)
        e = b + 1
    return min(b + 1, n), min(e + 1, n + 1)


def train_position(n: int, seg: int, rng) -> int:
    """A frame index for segment `seg` (``_get_train_frame_index``; rng = python random)."""
    b, e = seg_range(n, seg)
    hi = max(b, e - 1)
    v = b if b >= hi else rng.randint(b, hi)
    g, p = gop_pos(v)
    return g * GOP + p


def test_positions(n: int, segments: int = SEGMENTS) -> List[int]:
    """Frame indices of the 8 test segments (``_get_test_frame_index``)."""
    out = []
    m = max(n - 1, 1)
    size = float(m - 1) / segments
    for seg in range(segments):
        v = int(np.round(size * (seg + 0.5)))
        v = min(max(0, min(v, m - 1)) + 1, n - 1)
        g, p = gop_pos(v)
        out.append(g * GOP + p)
    return out


def needed_frames(n: int) -> List[int]:
    """Every frame index that training or testing can visit."""
    frames = set(test_positions(n))
    for seg in range(SEGMENTS):
        b, e = seg_range(n, seg)
        for v in range(b, max(b, e - 1) + 1):
            g, p = gop_pos(v)
            frames.add(g * GOP + p)
    return sorted(frames)


def mv_u8(mv: np.ndarray) -> np.ndarray:
    return np.clip((mv * (127.5 / MV_CLIP)).astype(np.int32) + 128, 0, 255).astype(np.uint8)


def to_u8(iframe_rgb, mv, res) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.ascontiguousarray(iframe_rgb), mv_u8(mv), np.clip(res + 128, 0, 255).astype(np.uint8)


def scale(img: np.ndarray, size: int = SCALE) -> np.ndarray:
    """StreamGroupScale: cv2 linear resize (MV channels one at a time)."""
    import cv2
    if img.shape[2] == 2:
        return np.stack([cv2.resize(img[..., i], (size, size), interpolation=cv2.INTER_LINEAR) for i in range(2)], -1)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)


def realize(clip_u8: np.ndarray, frames: Optional[List[int]] = None, **settings) -> Dict[str, np.ndarray]:
    """Stage S and the loader for one clip: uint8 representations at SCALE for `frames` (default
    the 8 test positions). Keys: frames [K], iframe [K, S, S, 3], mv [K, S, S, 2], residual
    [K, S, S, 3] (BGR, as the release feeds it)."""
    n = len(clip_u8)
    frames = test_positions(n) if frames is None else list(frames)
    bgr, motion, types = _bitstream(clip_u8, **settings)
    bad = [i for i, k in enumerate(types) if (k == "I") != (i % GOP == 0)]
    if bad:
        raise RuntimeError(f"GOP structure broken at frames {bad[:5]} ({types})")
    src = accumulate(motion, types, *bgr.shape[1:3])
    has = has_motion(motion)
    out = {"frames": np.array(frames, np.int16), "iframe": [], "mv": [], "residual": []}
    for t in frames:
        i8, m8, r8 = to_u8(*representation(bgr, src, has, t))
        out["iframe"].append(scale(i8))
        out["mv"].append(scale(m8))
        out["residual"].append(scale(r8))
    return {k: np.stack(v) if k != "frames" else v for k, v in out.items()}


def _bitstream(clip_u8: np.ndarray, **settings):
    """decode(encode(clip)), re-encoding from a file if the piped encode lost frames (``settings``: see encode_cmd)."""
    err = None
    with tempfile.TemporaryDirectory(prefix="phantom_stream_", dir=os.environ.get("TMPDIR")) as d:
        for via_file in (False, True):
            try:
                bgr, motion, types = decode(encode(clip_u8, os.path.join(d, "c.m4v"), via_file=via_file, **settings))
            except (IndexError, RuntimeError, ValueError, OSError) as e:
                err = e
                continue
            if len(bgr) == len(clip_u8):
                return bgr, motion, types
            err = RuntimeError(f"decoded {len(bgr)} frames for a {len(clip_u8)}-frame clip")
        from phantom.codec import EncodeError, save_failure
        t, h, w, _ = clip_u8.shape
        path = os.path.join(d, "c.m4v")
        where = save_failure(clip_u8, path, encode_cmd(path, h, w, **settings), "stream")
    raise EncodeError(f"no usable bitstream ({type(err).__name__}: {err}); saved to {where or '-'}") from err


def decoded(clip_u8: np.ndarray):
    """(BGR frames, accumulated sources, has-motion) of the clip's bitstream: the constants of the
    straight-through gradient path."""
    bgr, motion, types = _bitstream(clip_u8)
    return bgr, accumulate(motion, types, *bgr.shape[1:3]), has_motion(motion)


# ---- transforms.py (Stream*) --------------------------------------------------------------
def center_crop(img: np.ndarray, size: int = CROP) -> np.ndarray:
    h, w = img.shape[:2]
    hs, ws = (h - size) // 2, (w - size) // 2
    return img[hs:hs + size, ws:ws + size]


def multiscale_crop(sample: Dict[str, List[np.ndarray]], rng, size: int = CROP,
                    scales=(1, 0.875, 0.75)) -> Dict[str, List[np.ndarray]]:
    """StreamGroupMultiScaleCrop (max_distort 1, random offsets), one box for every modality."""
    import cv2
    im = next(iter(sample.values()))[0].shape          # (GroupMultiScaleCrop for a single modality)
    image_w, image_h = im[0], im[1]
    base = min(image_w, image_h)
    sizes = [int(base * x) for x in scales]
    ch = [size if abs(x - size) < 3 else x for x in sizes]
    cw = [size if abs(x - size) < 3 else x for x in sizes]
    pairs = [(w, h) for i, h in enumerate(ch) for j, w in enumerate(cw) if abs(i - j) <= 1]
    pw, ph = rng.choice(pairs)
    ow, oh = rng.randint(0, image_w - pw), rng.randint(0, image_h - ph)
    out = {}
    for key, imgs in sample.items():
        cropped = [img[ow:ow + pw, oh:oh + ph] for img in imgs]
        if key == "mv":
            out[key] = [np.stack([cv2.resize(c[..., i], (size, size), interpolation=cv2.INTER_LINEAR)
                                  for i in range(2)], -1) for c in cropped]
        else:
            out[key] = [cv2.resize(c, (size, size), interpolation=cv2.INTER_LINEAR) for c in cropped]
    return out


def random_flip(sample: Dict[str, List[np.ndarray]], rng) -> Dict[str, List[np.ndarray]]:
    """StreamRandomHorizontalFlip: MV x displacement changes sign."""
    if rng.random() >= 0.5:
        return sample
    out = {}
    for key, imgs in sample.items():
        flipped = [img[:, ::-1, :].astype(np.int32) for img in imgs]
        if key == "mv":
            for img in flipped:
                img -= 128
                img[..., 0] *= -1
                img += 128
        out[key] = flipped
    return out


def tensors(sample: Dict[str, List[np.ndarray]]):
    """``_to_tensor`` for every modality: dict of float tensors [K, C, H, W]."""
    import torch
    out = {}
    for key, imgs in sample.items():
        x = torch.from_numpy(np.ascontiguousarray(np.transpose(np.array(imgs), (0, 3, 1, 2)))).float() / 255.0
        if key == "iframe":
            x = (x - torch.from_numpy(MEAN).view(1, 3, 1, 1)) / torch.from_numpy(STD).view(1, 3, 1, 1)
        elif key == "residual":
            x = (x - 0.5) / torch.from_numpy(STD).view(1, 3, 1, 1)
        else:
            x = x - 0.5
        out[key] = x.contiguous()
    return out


def test_sample(rep: Dict[str, np.ndarray], frames: Optional[List[int]] = None, keys=("iframe", "residual", "mv")):
    """The release's test input from stored representations: the 8 test frames, center crop. The
    I-frame of every segment is its GOP's I-frame."""
    idx = {int(f): i for i, f in enumerate(rep["frames"])}
    frames = frames or test_positions(int(rep.get("n", config.T)))
    return tensors({k: [center_crop(rep[k][idx[f]]) for f in frames] for k in keys})


def train_sample(rep: Dict[str, np.ndarray], rng, n: int = config.T, keys=("iframe", "residual", "mv")):
    idx = {int(f): i for i, f in enumerate(rep["frames"])}
    frames = [train_position(n, s, rng) for s in range(SEGMENTS)]
    sample = {k: [rep[k][idx[f]] for f in frames] for k in keys}
    return tensors(random_flip(multiscale_crop(sample, rng), rng))


# ---- model.py --------------------------------------------------------------------------------
def _resnet(name: str = "resnet18", pretrained: bool = True):
    import torchvision
    return getattr(torchvision.models, name)(weights="IMAGENET1K_V1" if pretrained else None)


def _modules():
    import torch
    import torch.nn.functional as F
    from torch import nn

    class ResNetFeatureExtractor(nn.Module):
        def __init__(self, arch, pretrained=True):
            super().__init__()
            base = _resnet(arch, pretrained)
            self.out_channels = base.fc.in_features
            self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
            self.layer1, self.layer2, self.layer3, self.layer4 = base.layer1, base.layer2, base.layer3, base.layer4

        def forward(self, x):
            return self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))

    class MultiScaleTemporalConv(nn.Module):
        def __init__(self, channels, layers=3, kernel_size=3, dropout=0.1):
            super().__init__()
            blocks = []
            for i in range(layers):
                d = 2 ** i
                blocks.append(nn.Sequential(nn.Conv1d(channels, channels, kernel_size, padding=d * (kernel_size - 1) // 2,
                                                      dilation=d, bias=True), nn.ReLU(inplace=True), nn.Dropout(dropout)))
            self.blocks = nn.ModuleList(blocks)

        def forward(self, x):
            x = x.transpose(1, 2).contiguous()
            for b in self.blocks:
                x = b(x)
            return x.transpose(1, 2).contiguous()

    class FusionNet(nn.Module):
        """StreamFusionModel (resnet18 + resnet18, fusion 512, 3 temporal layers, dropout 0.1)."""

        def __init__(self, num_class=2, arch="resnet18", fusion_channels=512, temporal_layers=3, dropout=0.1,
                     mv_clip=float(MV_CLIP), warp_direction=1.0, pretrained=True):
            super().__init__()
            self.mv_clip, self.warp_direction = float(mv_clip), float(warp_direction)
            self.iframe_encoder = ResNetFeatureExtractor(arch, pretrained)
            self.residual_encoder = ResNetFeatureExtractor(arch, pretrained)
            self.iframe_proj = nn.Conv2d(self.iframe_encoder.out_channels, fusion_channels, 1, bias=False)
            self.residual_proj = nn.Conv2d(self.residual_encoder.out_channels, fusion_channels, 1, bias=False)
            self.iframe_bn = nn.BatchNorm2d(fusion_channels)
            self.residual_bn = nn.BatchNorm2d(fusion_channels)
            self.residual_data_bn = nn.BatchNorm2d(3)
            self.gate = nn.Conv2d(fusion_channels * 2, 1, kernel_size=1)
            self.temporal_model = MultiScaleTemporalConv(fusion_channels, temporal_layers, 3, dropout)
            self.classifier = nn.Linear(fusion_channels, num_class)

        def warp_features(self, features, mv, input_hw):
            n, _, hf, wf = features.shape
            hi, wi = input_hw
            flow = (((mv + 0.5) * 255.0) - 128.0) * (self.mv_clip / 127.5)
            flow = F.interpolate(flow, size=(hf, wf), mode="bilinear", align_corners=True)
            fx = flow[:, 0] * (float(wf) / max(float(wi), 1.0))
            fy = flow[:, 1] * (float(hf) / max(float(hi), 1.0))
            fx = fx * (2.0 / (wf - 1)) if wf > 1 else fx * 0.0
            fy = fy * (2.0 / (hf - 1)) if hf > 1 else fy * 0.0
            yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, hf, device=features.device, dtype=features.dtype),
                                    torch.linspace(-1.0, 1.0, wf, device=features.device, dtype=features.dtype),
                                    indexing="ij")
            grid = torch.stack((xx, yy), -1).unsqueeze(0).expand(n, hf, wf, 2) + self.warp_direction * torch.stack((fx, fy), -1)
            return F.grid_sample(features, grid, mode="bilinear", padding_mode="border", align_corners=True)

        def forward(self, inputs):
            b, s = inputs["iframe"].shape[:2]
            flat = lambda x: x.reshape((-1,) + x.shape[-3:])
            iframe, residual, mv = flat(inputs["iframe"]), flat(inputs["residual"]), flat(inputs["mv"])
            residual = self.residual_data_bn(residual)
            fi = self.iframe_bn(self.iframe_proj(self.iframe_encoder(iframe)))
            fr = self.residual_bn(self.residual_proj(self.residual_encoder(residual)))
            aligned = self.warp_features(fi, mv, mv.shape[-2:])
            gate = torch.sigmoid(self.gate(torch.cat([fr, aligned], 1)))
            fused = gate * fr + (1.0 - gate) * aligned
            seq = F.adaptive_avg_pool2d(fused, 1).flatten(1).view(b, s, -1)
            return self.classifier(self.temporal_model(seq).mean(1))

    class MVNet(nn.Module):
        """Model(representation="mv"): ResNet-18, 2-channel stem, input BN, segment-averaged logits."""

        def __init__(self, num_class=2, arch="resnet18", pretrained=True):
            super().__init__()
            self.base_model = _resnet(arch, pretrained)
            self.base_model.fc = nn.Linear(self.base_model.fc.in_features, num_class)
            self.base_model.conv1 = nn.Conv2d(2, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
            self.data_bn = nn.BatchNorm2d(2)

        def forward(self, inputs):
            mv = inputs["mv"]
            b, s = mv.shape[:2]
            out = self.base_model(self.data_bn(mv.reshape((-1,) + mv.shape[-3:])))
            return out.view(b, s, -1).mean(1)

    return FusionNet, MVNet


def net(kind: str, pretrained: bool = True):
    fusion, mv = _modules()
    return fusion(pretrained=pretrained) if kind == "stream" else mv(pretrained=pretrained)


def param_groups(model, kind: str, lr: float):
    """train.py's make_parameter_groups: heads at lr, the rest at lr / 100 (stream); the MV stem
    and input BN at lr / 10 (mv); no weight decay on biases."""
    groups = []
    for key, value in model.named_parameters():
        decay = 0.0 if "bias" in key else 1.0
        if kind == "stream":
            mult = 1.0 if ("classifier" in key or "gate" in key or "_proj" in key) else 0.01
        elif "base_model.conv1" in key or "base_model.bn1" in key or "data_bn" in key:
            mult = 0.1
        elif ".fc." in key:
            mult = 1.0
        else:
            mult = 0.01
        groups.append({"params": [value], "lr": lr * mult, "weight_decay": 1e-4 * decay})
    return groups


KEYS = {"stream": ("iframe", "residual", "mv"), "stream_mv": ("mv",)}

__all__ = ["GOP", "SEGMENTS", "SCALE", "CROP", "encode", "decode", "accumulate", "representation", "test_positions",
           "train_position", "needed_frames", "mv_u8", "to_u8", "scale", "realize", "decoded", "center_crop", "multiscale_crop",
           "random_flip", "tensors", "test_sample", "train_sample", "net", "param_groups", "KEYS"]
