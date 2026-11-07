"""Readouts, operating points and clean metrics.

Contract
--------
* ``Readout.fit(F, y, reducer)`` fits the official VidAudit readout
  (``vidaudit.audit.protocol.build_readout``: median imputation -> standardization -> optional
  PCA -> balanced L2 logistic regression, C = 1, seed 42) and stores it as the affine map it
  computes: ``score(f) = impute(f) @ w + b``, equal to the fitted pipeline's
  ``decision_function`` (tests/test_readout.py). Scores are higher for generated clips; a clip is
  flagged when ``score >= tau``.
* ``Readout.score`` (numpy) and ``Readout.score_torch`` (differentiable) compute that same map,
  including median imputation of NaN features, so a gradient is always taken on the score that
  is reported.
* ``threshold_at_fpr(real_scores, fpr)`` returns the smallest threshold whose false-positive rate
  on the given real clips does not exceed `fpr` (maximal true-positive rate at that FPR).
* ``OrReadout`` joins two readouts by OR (Fusion-OR): a clip is flagged when either channel scores
  at or above its own threshold; its score is max_c (s_c - tau_c) / scale_c, so the clip is flagged
  iff score >= 0. ``or_thresholds`` picks the two thresholds at one per-channel FPR such that the
  union meets the target FPR. ``load_readout`` restores either kind from its dict.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np


@dataclass
class Readout:
    median: np.ndarray
    w: np.ndarray
    b: float

    @classmethod
    def fit(cls, features: np.ndarray, labels: np.ndarray, reducer: str = "none") -> "Readout":
        from vidaudit.audit.protocol import build_readout
        f = np.asarray(features, float)
        return cls.from_sklearn(build_readout(f.shape[1], reducer=reducer).fit(f, np.asarray(labels, int)))

    @classmethod
    def from_sklearn(cls, pipe) -> "Readout":
        """Collapse a fitted impute -> scale [-> PCA] -> logistic-regression pipeline."""
        steps = pipe.named_steps
        if set(steps) - {"impute", "scale", "reduce", "clf"} or not hasattr(steps["clf"], "coef_"):
            raise ValueError(f"not an affine readout: {list(steps)}")
        median = np.asarray(steps["impute"].statistics_, float)
        if not np.isfinite(median).all():
            raise ValueError("a feature is missing in every training clip")
        v, b = steps["clf"].coef_.ravel().astype(float), float(steps["clf"].intercept_[0])
        if "reduce" in steps:
            if not hasattr(steps["reduce"], "components_"):
                raise ValueError("only a PCA reducer collapses to an affine map")
            v = steps["reduce"].components_.T @ v
            b -= float(steps["reduce"].mean_ @ v)
        scale = steps["scale"]
        b -= float((scale.mean_ / scale.scale_) @ v)
        return cls(median, v / scale.scale_, b)

    @classmethod
    def identity(cls) -> "Readout":
        """For pipelines whose head already outputs a score (MV-CNN)."""
        return cls(np.zeros(1), np.ones(1), 0.0)

    def score(self, features: np.ndarray) -> np.ndarray:
        f = np.atleast_2d(np.asarray(features, float))
        return np.where(np.isnan(f), self.median, f) @ self.w + self.b

    def score_torch(self, feats):
        import torch
        t = lambda a: torch.as_tensor(a, dtype=feats.dtype, device=feats.device)
        f = torch.where(torch.isnan(feats), t(self.median).expand_as(feats), feats)
        return f @ t(self.w) + t(self.b)

    def to_dict(self) -> dict:
        return {"median": self.median.tolist(), "w": self.w.tolist(), "b": self.b}

    @classmethod
    def from_dict(cls, d: dict) -> "Readout":
        return cls(np.asarray(d["median"], float), np.asarray(d["w"], float), float(d["b"]))


@dataclass
class OrReadout:
    parts: list            # [Readout, Readout]
    dims: list             # feature dimensions of the channels, in order (features are concatenated)
    taus: list
    scales: list

    def _channels(self, f, score):
        out, a = [], 0
        for r, d, t, s in zip(self.parts, self.dims, self.taus, self.scales):
            out.append((score(r, f[..., a:a + d]) - t) / s)
            a += d
        return out

    def score(self, features: np.ndarray) -> np.ndarray:
        f = np.atleast_2d(np.asarray(features, float))
        return np.maximum.reduce(self._channels(f, lambda r, x: r.score(x)))

    def score_torch(self, feats):
        import torch
        c = self._channels(feats, lambda r, x: r.score_torch(x))
        return torch.stack(c).amax(0)

    def to_dict(self) -> dict:
        return {"type": "or", "parts": [r.to_dict() for r in self.parts], "dims": list(self.dims),
                "taus": [float(t) for t in self.taus], "scales": [float(s) for s in self.scales]}

    @classmethod
    def from_dict(cls, d: dict) -> "OrReadout":
        return cls([Readout.from_dict(p) for p in d["parts"]], list(d["dims"]), list(d["taus"]),
                   list(d["scales"]))


def load_readout(d: dict):
    return OrReadout.from_dict(d) if d.get("type") == "or" else Readout.from_dict(d)


def or_thresholds(real_a: np.ndarray, real_b: np.ndarray, fpr: float, iters: int = 50):
    """Per-channel thresholds at a common per-channel FPR alpha, the largest alpha whose union FPR
    on the real clips stays within `fpr`."""
    a, b = np.asarray(real_a, float), np.asarray(real_b, float)
    union = lambda al: float(np.mean((a >= threshold_at_fpr(a, al)) | (b >= threshold_at_fpr(b, al))))
    lo, hi = 0.0, fpr
    for _ in range(iters):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if union(mid) <= fpr else (lo, mid)
    return threshold_at_fpr(a, lo), threshold_at_fpr(b, lo)


def threshold_at_fpr(real_scores: np.ndarray, fpr: float) -> float:
    """Smallest tau with mean(real >= tau) <= fpr; above every real score if none qualifies."""
    s = np.sort(np.asarray(real_scores, float))[::-1]
    if s.size == 0 or not np.isfinite(s).all():
        raise ValueError("need finite real scores")
    allowed = int(np.floor(fpr * s.size + 1e-9))
    above = float(np.nextafter(s[0], np.inf))
    if allowed == 0:
        return above
    # candidate thresholds: distinct score values; keep the lowest one within budget
    vals, first = np.unique(s[::-1], return_index=True)          # ascending distinct values
    count_ge = s.size - first                                      # reals with score >= value
    ok = count_ge <= allowed
    return float(vals[ok].min()) if ok.any() else above


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(np.asarray(labels, int), np.asarray(scores, float)))


def save_json(path: str, obj: dict) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


__all__ = ["Readout", "OrReadout", "load_readout", "or_thresholds", "threshold_at_fpr", "auc", "save_json"]
