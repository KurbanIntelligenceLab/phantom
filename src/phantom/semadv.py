"""The USENIX Security 2026 robust deepfake detector (Shahjahan et al., "On Improving Robustness of Deepfake Image
Detectors", arXiv 2606.02797; official code github.com/shahjahan0275/semantic_adv, tag v1.0, D3_imp), the robust-by-design
image competitor with released code, rebuilt for frame-by-frame scoring of our clips and for white-box attacks.

Their model (D3_imp/models/clip_models_FOS.py, CLIPModelShuffleAttentionPenultimateLayer, trained by
train_3branch_FOS_F.py) on a 224 x 224 CLIP-normalized frame xn:
  branches  e_s = CLIP ViT-L/14 penultimate (ln_post of the class token, 1024-d) of a patch-shuffled copy of xn
            (14 x 14 patches permuted, each rotated by a random multiple of 90 degrees and flipped at random),
            e_o = the same feature of xn, e_n = NoiseProjector(|xn - MM-BSN(xn)|) (1024-d)
  head      attn = TransformerAttention(stack[e_s, e_o, e_n]) (8-head self-attention over the 3 branches, then a
            linear map to 1024-d); mom = DCT-II moment pooling (mean, var, skew, kurtosis) of reduction(stack)
            (a 1024 -> 256 linear map); logit = fc([normalize(attn), normalize(mom)]).
Only the attention head is trained (Trainer with --fix_backbone --head_type=attention: the optimizer holds
attention_head's parameters); CLIP, MM-BSN (SIDD weights MMBSN_SIDD_o_a45.pth, R3 refinement with 8 random masks),
the NoiseProjector, the reduction and the final fc keep their (random) initial values.

Fidelity notes:
* The NoiseProjector is a randomly initialized, never trained module that their checkpoints do not store (it is created
  on the first forward pass). It holds a Linear(64^4, 1024) layer (17.2e9 weights, 68 GB), which no GPU here can hold.
  Here every projector weight is a deterministic function of its index (an integer hash -> the PyTorch default
  uniform init), regenerated in chunks in the forward and backward passes. Same architecture and init distribution;
  identical on every machine and between training, scoring and attacking (their released code re-draws the projector
  in every process).
* CLIP ViT-L/14 is the transformers copy of OpenAI's weights (pooler_output = ln_post(class token), their hook).
* Their run_denoiser receives the CLIP-normalized frames; its x 255 rule (batch maximum <= 1) never fires on their
  batches and is kept off here (it would fire on single dark clips and blow up the fourth-order features). Their R3 step detaches the first-pass output, which does not change the value; the attack path here does not
  detach, so gradients are exact.
* Their training shuffles and R3 masks are random at test time too. Deterministic scoring (readouts, the realized path)
  seeds them per frame index; the attack path draws them fresh at every step (expectation over the randomness).
"""
from __future__ import annotations

import math
import os
import sys

from phantom import config

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
SEED = 418                               # their training and validation seed
D = 1024
MMBSN_KW = dict(pd_a=5, pd_b=2, pd_pad=2, R3=True, R3_T=8, R3_p=0.16, in_ch=3, bsn_base_ch=128, DCL1_num=2,
                DCL2_num=7, mask_type="o_a45")        # their config/SIDD.yaml


def third_party_dir() -> str:
    return os.path.join(config.data_dir(), "third_party", "semantic_adv")


# ---------------------------------------------------------------------------------------- deterministic weights
_M32 = 0xFFFFFFFF


def _hash32(x):
    """lowbias32 integer hash on int64 tensors holding uint32 values."""
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & _M32
    x = x ^ (x >> 15)
    x = (x * 0x846CA68B) & _M32
    return x ^ (x >> 16)


def hashed_uniform(key: int, start: int, n: int, bound: float, device):
    """n values U(-bound, bound), element k = f(key, start + k); identical on every device."""
    import torch
    idx = torch.arange(start, start + n, device=device, dtype=torch.int64)
    k = _hash32(torch.tensor(key & _M32, dtype=torch.int64))
    u = _hash32(_hash32(idx & _M32) ^ (idx >> 32) ^ k.to(device)).float() / 4294967296.0
    return (2 * u - 1) * bound


def torch_arange(n: int, device):
    import torch
    return torch.arange(n, device=device, dtype=torch.int64)


def hashed_index_uniform(key: int, idx, bound: float):
    """U(-bound, bound) values hashed from (key, idx) for an int64 index tensor."""
    import torch
    k = _hash32(torch.tensor(key & _M32, dtype=torch.int64)).to(idx.device)
    u = _hash32(_hash32(idx & _M32) ^ (idx >> 32) ^ k).float() / 4294967296.0
    return (2 * u - 1) * bound


def _hashed_linear(lin, key: int):
    """PyTorch's default Linear init (U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for weight and bias) from the hash."""
    import torch
    with torch.no_grad():
        b = 1 / math.sqrt(lin.in_features)
        w = torch.empty_like(lin.weight).view(-1)
        step = 1 << 26
        for s in range(0, w.numel(), step):
            w[s:s + step] = hashed_uniform(key, s, min(step, w.numel() - s), b, w.device)
        lin.bias.copy_(hashed_uniform(key + 1, 0, lin.out_features, b, lin.bias.device))


class _Fourth:
    """y = W vec(f (x) f (x) f (x) f) + bias with W [1024, 64^4] regenerated from the hash in chunks (never stored)."""
    KEY = 4000

    PARTS = 4                                               # sub-blocks per column block (memory)

    _ROWKEY = {}

    @staticmethod
    def chunk(i: int, n: int, device, part: int = 0, parts: int = 1):
        """Columns of W [D, n^4] for first index i (their row-major vec index i * n^3 + ...), sub-block part of parts:
        W[:, i * n^3 + part * n^3 / parts : ...]. Element (o, c) = U(-b, b) from hash32(c ^ rowkey(o)), c < 2^32."""
        import torch
        cols = n ** 3 // parts
        c0 = i * n ** 3 + part * cols
        b = 1 / math.sqrt(n ** 4)
        key = (str(device), D)
        if key not in _Fourth._ROWKEY:
            o = torch_arange(D, "cpu")
            _Fourth._ROWKEY[key] = _hash32(_hash32(o ^ _Fourth.KEY) ^ 0x9E3779B9).to(device)[:, None]
        x = (torch_arange(cols, device) + c0)[None, :] ^ _Fourth._ROWKEY[key]
        u = _hash32(x).float()
        return u.mul_(2 * b / 4294967296.0).sub_(b)

    @staticmethod
    def apply(fc):
        import torch

        class F4(torch.autograd.Function):
            @staticmethod
            def forward(ctx, f):
                ctx.save_for_backward(f)
                b, n = f.shape
                f3 = (f[:, :, None, None] * f[:, None, :, None] * f[:, None, None, :]).reshape(b, -1)
                y = torch.zeros(b, D, device=f.device, dtype=torch.float32)
                pp, cols = _Fourth.PARTS, n ** 3 // _Fourth.PARTS
                f3 = f3.float()
                for i in range(n):                          # vec index = i * 64^3 + vec(f3) index (their reshape)
                    for q in range(pp):
                        w = _Fourth.chunk(i, n, f.device, q, pp)
                        y += f[:, i:i + 1].float() * (f3[:, q * cols:(q + 1) * cols] @ w.t())
                return y

            @staticmethod
            def backward(ctx, gy):
                f, = ctx.saved_tensors
                b, n = f.shape
                f = f.float()
                f3 = (f[:, :, None, None] * f[:, None, :, None] * f[:, None, None, :]).reshape(b, -1)
                gf = torch.zeros_like(f)
                g3 = torch.zeros_like(f3)
                pp, cols = _Fourth.PARTS, n ** 3 // _Fourth.PARTS
                for i in range(n):
                    for q in range(pp):
                        w = _Fourth.chunk(i, n, f.device, q, pp)
                        sl = slice(q * cols, (q + 1) * cols)
                        gf[:, i] += (gy * (f3[:, sl] @ w.t())).sum(1)
                        g3[:, sl] += f[:, i:i + 1] * (gy @ w)
                g3 = g3.view(b, n, n, n)
                gf += torch.einsum("bjkl,bk,bl->bj", g3, f, f)
                gf += torch.einsum("bjkl,bj,bl->bk", g3, f, f)
                gf += torch.einsum("bjkl,bj,bk->bl", g3, f, f)
                return gf

        bias = hashed_uniform(_Fourth.KEY + 1, 0, D, 1 / math.sqrt(fc.shape[1] ** 4), fc.device)
        return F4.apply(fc) + bias


def build_projector(device):
    """Their NoiseProjector(output_dim=1024, order=4) with hashed default-init weights."""
    import torch
    import torch.nn as nn

    class NoiseProjector(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(),
                                      nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
                                      nn.AdaptiveAvgPool2d((1, 1)))
            self.fc_mean, self.fc_cov, self.fc_third = nn.Linear(64, D), nn.Linear(64 * 64, D), nn.Linear(64 ** 3, D)

        def forward(self, x):
            feat = self.conv(x).view(x.size(0), -1)
            out = self.fc_mean(feat)
            c = feat - feat.mean(dim=1, keepdim=True)
            out = out + self.fc_cov((c[:, :, None] * c[:, None, :]).reshape(c.size(0), -1))
            out = out + self.fc_third((c[:, :, None, None] * c[:, None, :, None] * c[:, None, None, :])
                                      .reshape(c.size(0), -1))
            return out + _Fourth.apply(c)

    p = NoiseProjector()
    with torch.no_grad():
        for key, conv in ((100, p.conv[0]), (200, p.conv[2])):     # Conv2d default init: U(+-1/sqrt(fan_in))
            fan_in = conv.in_channels * 9
            b = 1 / math.sqrt(fan_in)
            conv.weight.copy_(hashed_uniform(key, 0, conv.weight.numel(), b, "cpu").view_as(conv.weight))
            conv.bias.copy_(hashed_uniform(key + 1, 0, conv.out_channels, b, "cpu"))
    p = p.to(device)
    for key, lin in ((1000, p.fc_mean), (2000, p.fc_cov), (3000, p.fc_third)):
        _hashed_linear(lin, key)
    for q in p.parameters():
        q.requires_grad_(False)
    return p.eval()


# ---------------------------------------------------------------------------------------- MM-BSN denoiser
def _pd_down(x, f, pad):
    import torch.nn.functional as F
    b, c, w, h = x.shape
    u = F.pixel_unshuffle(x, f)
    if pad:
        u = F.pad(u, (pad, pad, pad, pad))
    return u.view(b, c, f, f, w // f + 2 * pad, h // f + 2 * pad).permute(0, 1, 2, 4, 3, 5).reshape(
        b, c, w + 2 * f * pad, h + 2 * f * pad)


def _pd_up(x, f, pad):
    import torch.nn.functional as F
    b, c, w, h = x.shape
    s = x.view(b, c, f, w // f, f, h // f).permute(0, 1, 2, 4, 3, 5).reshape(b, c * f * f, w // f, h // f)
    if pad:
        s = s[..., pad:-pad, pad:-pad]
    return F.pixel_shuffle(s, f)


def build_denoiser(device):
    """Their BSN wrapper around MMBSN (model/get_model.py), with the SIDD weights."""
    import torch
    import torch.nn as nn
    root = os.path.join(third_party_dir(), "D3_imp")
    if root not in sys.path:
        sys.path.insert(0, root)
    from model.MMBSN import MMBSN                      # their network code (imports torch and model.masks only)

    class BSN(nn.Module):
        def __init__(self):
            super().__init__()
            self.bsn = MMBSN(3, 3, MMBSN_KW["bsn_base_ch"], MMBSN_KW["DCL1_num"], MMBSN_KW["DCL2_num"],
                             MMBSN_KW["mask_type"])

    m = BSN()
    st = torch.load(os.path.join(third_party_dir(), "ckpt", "MMBSN_SIDD_o_a45.pth"), map_location="cpu")
    m.load_state_dict(st["model_weight"]["denoiser"])
    for q in m.parameters():
        q.requires_grad_(False)
    return m.eval().to(device)


def denoise(m, x, gen=None):
    """BSN.denoise (pd_b = 2, R3 with 8 masks of rate 0.16), without their detach (same value, exact gradient).
    gen seeds the R3 masks (deterministic scoring); None draws them fresh."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    kw = MMBSN_KW
    b, c, h, w = x.shape
    if h % kw["pd_b"] or w % kw["pd_b"]:
        raise ValueError("frames must be divisible by pd_b")
    p, f = kw["pd_pad"], kw["pd_b"]
    if torch.is_grad_enabled() and x.requires_grad:           # one blind-spot pass in memory at a time
        def net(z):
            return checkpoint(m.bsn, z, use_reentrant=False)
    else:
        net = m.bsn
    first = _pd_up(net(_pd_down(x, f, p)), f, p)
    out = 0
    for _ in range(kw["R3_T"]):
        u = torch.rand(x.shape, generator=gen, device="cpu").to(x.device) if gen is not None else torch.rand_like(x)
        mask = u < kw["R3_p"]
        tmp = torch.where(mask, x, first)
        tmp = F.pad(tmp, (p, p, p, p), mode="reflect")
        out = out + net(tmp)[:, :, p:-p, p:-p]
    return out / kw["R3_T"]


# ---------------------------------------------------------------------------------------- branches and head
def shuffle_patches(x, patch: int = 14, gen=None):
    """Their shuffle_patches: permute the patches, rotate each by k * 90 degrees, flip each axis with p = 0.5
    (vectorized; gen seeds it, None draws fresh)."""
    import torch
    import torch.nn.functional as F
    b, c, hh, ww = x.shape
    r = (lambda *s: torch.rand(*s, generator=gen, device="cpu").to(x.device)) if gen is not None else \
        (lambda *s: torch.rand(*s, device=x.device))
    pt = F.unfold(x, kernel_size=patch, stride=patch)
    n = pt.size(-1)
    pt = pt.transpose(1, 2).reshape(b, n, c, patch, patch)
    perm = torch.argsort(r(n))
    pt = pt[:, perm]
    k = (r(b, n) * 4).long().clamp(max=3)
    fh, fw = r(b, n) < 0.5, r(b, n) < 0.5
    outs = pt
    for kk in (1, 2, 3):
        outs = torch.where((k == kk)[..., None, None, None], torch.rot90(pt, kk, dims=(3, 4)), outs)
    outs = torch.where(fh[..., None, None, None], torch.flip(outs, dims=[3]), outs)
    outs = torch.where(fw[..., None, None, None], torch.flip(outs, dims=[4]), outs)
    outs = outs.reshape(b, n, -1).transpose(1, 2)
    return F.fold(outs, output_size=(hh, ww), kernel_size=patch, stride=patch)


def normalize_frames(x01, size: int = 224):
    """Their eval transform on our frames: resize to 224 x 224 (bilinear, antialiased as PIL), CLIP normalization."""
    import torch
    import torch.nn.functional as F
    x = x01 if x01.shape[-1] == size else F.interpolate(x01, size=(size, size), mode="bilinear", antialias=True,
                                                        align_corners=False).clamp(0, 1)
    m = torch.tensor(CLIP_MEAN, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(CLIP_STD, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


class Backbone:
    """Frozen parts: CLIP ViT-L/14, MM-BSN, NoiseProjector. branches(xn) -> [N, 3, 1024] (shuffled, original, noise)."""

    def __init__(self, device):
        from phantom import fare
        self.device = device
        self.clip = fare.load_openai(device)
        self.den = build_denoiser(device)
        self.proj = build_projector(device)

    def penultimate(self, xn):
        return self.clip.vision_model(pixel_values=xn).pooler_output

    def branches(self, xn, gen=None, scale=False):
        """scale: their run_denoiser x 255 rule, off by default (see noise_map)."""
        import torch
        e_s = self.penultimate(shuffle_patches(xn, 14, gen))
        e_o = self.penultimate(xn)
        noise = self.noise_map(xn, gen, scale)
        return torch.stack([e_s, e_o, self.proj(noise)], dim=1)

    def noise_map(self, xn, gen=None, scale=False):
        """|xn - MM-BSN(xn)| (their run_extractnoise input), drawing the R3 masks after the shuffle as branches does.
        Their run_denoiser multiplies by 255 when the BATCH maximum is <= 1; on their batches of 64 CLIP-normalized
        images that never fires, but on one dark clip it would (and then the fourth-order term explodes, to ~1e10), so
        the rule is kept off (scale=False), matching their effective behaviour and our training features."""
        import torch
        xin = xn * 255.0 if scale else xn
        return torch.abs(xn.float() - denoise(self.den, xin.float(), gen).float())

    def clip_branches(self, xn, gen=None):
        """(e_s, e_o): the shuffled and original CLIP features; with noise_map then proj, the same draws in the same
        order as branches (lets a caller batch the deterministic projector over several clips)."""
        return self.penultimate(shuffle_patches(xn, 14, gen)), self.penultimate(xn)


def build_head(device):
    """attention_head, reduction, fc as in their model, seeded with their seed; attention_head re-initialized
    N(0, 0.02) as their Trainer does (head_type attention, init_gain 0.02)."""
    import importlib.util
    import torch
    import torch.nn as nn
    path = os.path.join(third_party_dir(), "D3_imp", "models", "transformer_attention.py")
    spec = importlib.util.spec_from_file_location("semadv_transformer_attention", path)
    mod = importlib.util.module_from_spec(spec)               # their module file alone (its package __init__ pulls
    spec.loader.exec_module(mod)                              # in their whole CLIP stack); it imports torch only
    TransformerAttention = mod.TransformerAttention

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(SEED)
            self.attention_head = TransformerAttention(input_dim=D, num_branches=3, last_dim=D)
            self.reduction = nn.Linear(D, D // 4, bias=False)
            self.fc = nn.Linear(2 * D, 1)
            for q in self.attention_head.parameters():
                nn.init.normal_(q, 0.0, 0.02)
            for q in list(self.reduction.parameters()) + list(self.fc.parameters()):
                q.requires_grad_(False)                      # their optimizer holds attention_head only

        @staticmethod
        def dct_moments(x, eps=1e-5):
            """Their DCTMomentPooling: DCT-II along the branch axis, then mean, var, skew, kurtosis."""
            n = x.shape[1]
            k = torch.arange(n, device=x.device).float().unsqueeze(1)
            i = torch.arange(n, device=x.device).float().unsqueeze(0)
            dct = torch.cos(math.pi / n * (i + 0.5) * k)
            dct[0] *= math.sqrt(1.0 / n)
            dct[1:] *= math.sqrt(2.0 / n)
            z = torch.einsum("kn,bnd->bkd", dct, x)
            mean = z.mean(1)
            zc = z - mean.unsqueeze(1)
            var = (zc ** 2).mean(1)
            std = torch.sqrt(var + eps)
            return torch.cat([mean, var, (zc ** 3).mean(1) / (std ** 3 + eps), (zc ** 4).mean(1) / (std ** 4 + eps)], 1)

        def forward(self, feats):
            import torch.nn.functional as F
            mom = F.normalize(self.dct_moments(self.reduction(feats)), dim=1)
            att = self.attention_head(feats)
            if att.dim() == 3:
                att = att.mean(1)
            return self.fc(torch.cat([F.normalize(att, dim=1), mom], 1))[:, 0]

    return Head().to(device)


__all__ = ["Backbone", "build_head", "normalize_frames", "shuffle_patches", "denoise", "hashed_uniform", "SEED",
           "third_party_dir"]
