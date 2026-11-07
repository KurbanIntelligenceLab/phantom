"""The record every attack returns."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Result:
    evaded: bool
    score: float               # realized score of the returned clip (lowest seen if not evaded)
    queries: int               # realized queries spent by this run
    x: Optional[object] = None  # float clip [T, 3, H, W] (the evading one, else the best seen)
    extra: dict = field(default_factory=dict)


def project(x, x0, eps: float):
    """Project onto the l_inf ball of radius eps around x0, intersected with [0, 1]."""
    return x.clamp(min=x0 - eps, max=x0 + eps).clamp_(0.0, 1.0)
