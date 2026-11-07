"""Detector head of the proposed method: appearance head + drift head on robust frame embeddings, with a certified
floor (paper method, 2026-10-15).

Input: the T frame embeddings of a clip from a robust encoder (phantom.fare), each L2-normalized, ``[B, T, D]``.
  appearance a = w . mean_t(e_t) + b                       (D + 1 parameters)
  drift      m = u . [mean_t h_t, max_t h_t] + c,  h = relu(conv1d_k(e_{t+1} - e_t))
             (conv: D -> H channels, kernel k, spectrally normalized so its reshaped weight has norm <= 1)
  score      s = a + m
Certified floor: if an attack moves every frame embedding by at most r (l2), then
  |delta a| <= ||w|| r                                   (mean of shifts has norm <= r)
  |delta m| <= ||u|| sqrt(1/T' + 1) sqrt(k) * 2 r sqrt(T-1)
(differences move <= 2r each, so the difference sequence moves <= 2r sqrt(T-1); the conv operator norm is at most
sqrt(k) times the reshaped-weight norm; relu is 1-Lipschitz; over T' conv outputs the mean contributes 1/sqrt(T') and
the max at most 1). ``floor(r)`` returns s - D(r): no attack within r can push the score below it.
"""
from __future__ import annotations

import math


def head(dim: int = 768, hidden: int = 128, k: int = 3, t: int = 11, drift: bool = True):
    import torch
    import torch.nn as nn
    from torch.nn.utils.parametrizations import spectral_norm

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.app = nn.Linear(dim, 1)
            self.drift = drift
            if drift:
                self.conv = spectral_norm(nn.Conv1d(dim, hidden, k))
                self.out = nn.Linear(2 * hidden, 1)
            self.k, self.t = k, t

        def parts(self, e):
            a = self.app(e.mean(1))[:, 0]
            if not self.drift:
                return a, torch.zeros_like(a)
            d = (e[:, 1:] - e[:, :-1]).transpose(1, 2)            # [B, D, T-1]
            h = torch.relu(self.conv(d))                          # [B, H, T']
            m = self.out(torch.cat([h.mean(2), h.amax(2)], 1))[:, 0]
            return a, m

        def forward(self, e):
            a, m = self.parts(e)
            return a + m

        def sensitivity(self):
            """D(1) as a differentiable tensor (with the conv's current norm): the most a per-frame l2 shift of 1 can
            move the score, so (s - tau) / sensitivity() is a certified radius in embedding distance."""
            d = self.app.weight.norm()
            if self.drift:
                tp = self.t - 1 - self.k + 1
                w = self.conv.weight.reshape(self.conv.weight.shape[0], -1)
                d = d + self.out.weight.norm() * math.sqrt(1 / tp + 1) * math.sqrt(self.k) * \
                    torch.linalg.matrix_norm(w, ord=2) * 2 * math.sqrt(self.t - 1)
            return d

        def bound(self, r: float) -> float:
            """D(r): the most any per-frame l2 shift of at most r can lower (or raise) the score."""
            d = float(self.app.weight.norm()) * r
            if self.drift:
                tp = self.t - 1 - self.k + 1
                w = self.conv.weight.reshape(self.conv.weight.shape[0], -1)
                sig = float(torch.linalg.matrix_norm(w, ord=2))     # ~1 after spectral normalization
                d += float(self.out.weight.norm()) * math.sqrt(1 / tp + 1) * math.sqrt(self.k) * sig * \
                    2 * r * math.sqrt(self.t - 1)
            return d

    return Head()


__all__ = ["head"]
