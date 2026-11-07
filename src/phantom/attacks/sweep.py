"""Cost-to-evade (P8): the smallest grid budget at which an attack realizes an evasion.

``cost_to_evade(run, target)`` calls ``run(target, eps)`` at the budgets ``config.BUDGETS`` (gray
levels, ascending) and stops at the first realized evasion. Every claimed evasion is re-checked
with ``target.verify`` (realized score below tau and realized l_inf distance within the budget);
a failed check raises, because it means an attack's bookkeeping is wrong. The result holds the
cost (inf when no budget evades), the queries spent at that budget, the evading clip and a
per-budget trace.

``cost_from_distance(levels)`` puts a distance-minimizing attack (HopSkipJump) on the same grid:
the smallest budget at least as large as the realized distance it reached.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Sequence

from phantom import config


def cost_to_evade(run: Callable, target, budgets: Sequence[int] = config.BUDGETS) -> dict:
    trace = []
    for b in sorted(budgets):
        t0 = time.perf_counter()
        r = run(target, b / 255.0)
        rec = {"budget": b, "evaded": bool(r.evaded), "score": float(r.score),
               "queries": int(r.queries), "seconds": round(time.perf_counter() - t0, 3)}
        trace.append(rec)
        if r.evaded:
            score, levels = target.verify(r.x)
            if not (score < target.tau and levels <= b):
                raise RuntimeError(f"claimed evasion at {b}/255 does not verify: realized score "
                                   f"{score:.6g} vs tau {target.tau:.6g}, l_inf {levels} levels")
            rec["linf_levels"] = levels
            return {"cte": b, "queries": int(r.queries), "x": r.x, "trace": trace}
    return {"cte": math.inf, "queries": None, "x": None, "trace": trace}


def cost_from_distance(levels: float, budgets: Sequence[int] = config.BUDGETS) -> float:
    fit = [b for b in sorted(budgets) if b >= levels]
    return fit[0] if fit else math.inf


__all__ = ["cost_to_evade", "cost_from_distance"]
