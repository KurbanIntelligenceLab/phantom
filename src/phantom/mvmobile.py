"""MV-MobileNet: our re-implementation of the motion-vector detector of Groenquist et al. (Electronic Imaging 2024,
"Efficient temporally-aware DeepFake detection using H.264 motion vectors"), retrained on our benchmarks.

As in the paper: per frame, six channels, the displacements of blocks predicted from a past reference and from a
future reference (past-x, past-y, future-x, future-y) and two information masks marking where a past or a future
vector exists; displacements standardized over the blocks that carry one (missing blocks set to zero, which the masks
tell apart from zero motion); vectors upsampled bilinearly and masks by nearest neighbour to 224 x 224; a MobileNetV3
(small) with a six-channel first convolution and a scalar output, trained per frame with binary cross-entropy and Adam
for 8 epochs, keeping the checkpoint with the best validation loss; the clip score averages the frame logits.
Deviations, forced by our harness: vectors of whole 16 x 16 macroblocks only (phantom.codec.parse_motion, as for
Codec-MV and MV-CNN), full 512 x 512 frames instead of face crops, and all 10 inter frames of the 11-frame clip instead
of 100 random frames. One model per dataset and fold, trained on the other folds (experiments/mvmobile_train.py).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from phantom import config

SIZE = 224
FRAMES = slice(1, None)            # frame 0 is the intra-coded I-frame and carries no vectors


def structure(mv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Past and future masks [T, G, G] (bool) of a parsed motion field [T, G, G, 5] (field 0: reference direction,
    negative for a past and positive for a future reference)."""
    src = np.asarray(mv)[..., 0]
    return src < 0, src > 0


def channels(dx, dy, past, fut, stats):
    """(dx, dy) [..., T, G, G] (numpy or torch, differentiable), masks [..., T, G, G] and stats (mx, sx, my, sy)
    -> [..., T, 6, G, G] float32 on the grid (standardized vectors split by reference direction, then the masks)."""
    import torch
    dx, dy = torch.as_tensor(dx, dtype=torch.float32), torch.as_tensor(dy, dtype=torch.float32)
    pm = torch.as_tensor(past, dtype=torch.float32, device=dx.device)
    fm = torch.as_tensor(fut, dtype=torch.float32, device=dx.device)
    mx, sx, my, sy = (float(v) for v in stats)
    vx, vy = (dx - mx) / sx, (dy - my) / sy
    return torch.stack([vx * pm, vy * pm, vx * fm, vy * fm, pm, fm], dim=-3)


def upsample(x):
    """[N, 6, G, G] -> [N, 6, SIZE, SIZE]: vectors bilinear, masks nearest neighbour."""
    import torch
    import torch.nn.functional as F
    v = F.interpolate(x[:, :4], size=(SIZE, SIZE), mode="bilinear", align_corners=False)
    m = F.interpolate(x[:, 4:], size=(SIZE, SIZE), mode="nearest")
    return torch.cat([v, m], dim=1)


def net():
    import torch.nn as nn
    from torchvision.models import mobilenet_v3_small
    m = mobilenet_v3_small(weights=None)
    first = m.features[0][0]
    m.features[0][0] = nn.Conv2d(6, first.out_channels, kernel_size=first.kernel_size, stride=first.stride,
                                 padding=first.padding, bias=False)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
    return m


def clip_logit(model, ch):
    """ch [B, T, 6, G, G] (grid channels) -> [B] clip logits, the mean over the inter frames."""
    b, t = ch.shape[:2]
    x = ch[:, FRAMES].reshape(-1, *ch.shape[2:])
    return model(upsample(x))[:, 0].reshape(b, -1).mean(dim=1)


def fit_stats(dx: np.ndarray, dy: np.ndarray, avail: np.ndarray) -> Tuple[float, float, float, float]:
    """Mean and standard deviation of dx and dy over the blocks that carry a vector."""
    vx, vy = dx[avail].astype(np.float64), dy[avail].astype(np.float64)
    return float(vx.mean()), float(vx.std() + 1e-6), float(vy.mean()), float(vy.std() + 1e-6)


def train(ch: np.ndarray, y: np.ndarray, epochs: int = 8, batch: int = 256, lr: float = 1e-3, val_frac: float = 0.1,
          seed: int = 0, device: str = "cpu"):
    """Per-frame training on grid channels ch [N, T, 6, G, G] (float16) and clip labels y; validation on held-out
    clips (clip-level loss of the mean logit); returns the model at its best validation loss and a log."""
    import torch
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    idx = rng.permutation(len(ch))
    n_val = max(1, int(val_frac * len(ch)))
    va, tr = idx[:n_val], idx[n_val:]
    frames = np.arange(ch.shape[1])[FRAMES]
    pairs = np.array([(i, f) for i in tr for f in frames])                 # one sample per (clip, inter frame)
    model = net().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    pos = float(y[tr].mean())
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-6), device=device))
    yv = torch.from_numpy(y[va].astype(np.float32)).to(device)
    best, log = (np.inf, None, -1, 0.0), []
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(pairs))
        for j in range(0, len(order), batch):
            p = pairs[order[j:j + batch]]
            xb = torch.from_numpy(ch[p[:, 0], p[:, 1]].astype(np.float32)).to(device)
            yb = torch.from_numpy(y[p[:, 0]].astype(np.float32)).to(device)
            opt.zero_grad()
            loss_fn(model(upsample(xb))[:, 0], yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            sv = torch.cat([clip_logit(model, torch.from_numpy(ch[va[j:j + 64]].astype(np.float32)).to(device))
                            for j in range(0, len(va), 64)])
            vloss = float(loss_fn(sv, yv))
        auc = float(roc_auc_score(y[va], sv.cpu().numpy()))
        log.append({"epoch": epoch, "val_loss": vloss, "val_auc": auc})
        if vloss < best[0]:
            best = (vloss, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch, auc)
    model.load_state_dict(best[1])
    model.eval()
    return model, {"best_epoch": best[2], "best_val_loss": best[0], "best_val_auc": best[3], "log": log}


__all__ = ["SIZE", "structure", "channels", "upsample", "net", "clip_logit", "fit_stats", "train"]
