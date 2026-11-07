"""MV-CNN: a small CNN over the canonical macroblock motion field (paper Sec. 3.1).

Input: the block displacements (dx, dy) of the T frames, ``[T, G, G]`` each, scaled by 1/16 and
stacked into 2T channels on the G x G macroblock grid (frame 0 is intra-coded and all zero).
Output: one logit, higher for generated clips. One model per dataset and fold, trained on the
other folds (``train``), so a clip's score never comes from a model that saw its prompt.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from phantom import config

MV_SCALE = 16.0


def net(t: int = config.T):
    import torch.nn as nn
    c = 2 * t
    return nn.Sequential(
        nn.Conv2d(c, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
        nn.Conv2d(64, 64, 3, padding=1, stride=2), nn.BatchNorm2d(64), nn.ReLU(),
        nn.Conv2d(64, 128, 3, padding=1, stride=2), nn.BatchNorm2d(128), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, 1))


def stack(dx, dy):
    """(dx, dy) [..., T, G, G] (numpy or torch) -> model input [..., 2T, G, G] (torch float32)."""
    import torch
    dx, dy = torch.as_tensor(dx, dtype=torch.float32), torch.as_tensor(dy, dtype=torch.float32)
    return torch.cat([dx, dy], dim=-3) / MV_SCALE


def train(x: np.ndarray, y: np.ndarray, epochs: int = 30, batch: int = 256, lr: float = 1e-3,
          val_frac: float = 0.1, seed: int = 0, device: str = "cpu") -> Tuple[object, dict]:
    """Fit on stacked inputs ``x`` [N, 2T, G, G] and labels ``y``; early stopping on a random
    validation split (best validation AUC). Returns the model (eval mode) and a training log."""
    import torch
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    idx = rng.permutation(len(x))
    n_val = max(1, int(val_frac * len(x)))
    va, tr = idx[:n_val], idx[n_val:]
    xt, yt = torch.from_numpy(x[tr]).to(device), torch.from_numpy(y[tr].astype(np.float32)).to(device)
    xv = torch.from_numpy(x[va]).to(device)
    model = net(x.shape[1] // 2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    pos = float(yt.mean())
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-6), device=device))
    best = (-1.0, None, 0)
    log = []
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(xt), device=device)
        for j in range(0, len(xt), batch):
            b = perm[j:j + batch]
            opt.zero_grad()
            loss_fn(model(xt[b])[:, 0], yt[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            sv = torch.cat([model(xv[j:j + 1024])[:, 0] for j in range(0, len(xv), 1024)]).cpu().numpy()
        auc = float(roc_auc_score(y[va], sv))
        log.append({"epoch": epoch, "val_auc": auc})
        if auc > best[0]:
            best = (auc, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch)
    model.load_state_dict(best[1])
    model.eval()
    return model, {"best_val_auc": best[0], "best_epoch": best[2], "epochs": log}


__all__ = ["net", "stack", "train", "MV_SCALE"]
