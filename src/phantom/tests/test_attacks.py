"""Known-answer controls for the attack library (toy detectors, no models).

Linear toy: the minimal budget is known in closed form, exact first-order attacks must hit it
and no attack may beat it (a projection or realization bug would). Step toy: phantom robustness
by construction, i.e. the exact gradient is zero, so PGD from the clean clip never moves, while
query attacks evade at one gray level.
"""
from __future__ import annotations

import math

import numpy as np

from phantom.attacks import FAMILIES, Result, Target, cost_to_evade, hsja
from phantom.readout import Readout
from phantom.tests import toys


def _linear_target(seed=0, budget=3):
    pipe = toys.LinearToy(seed=seed)
    x0 = toys.mid_gray_clip(seed=seed)
    s0 = float(pipe.realized(x0)[0])
    l1 = float(pipe.w.abs().sum()) / 255
    tau = s0 - (budget - 0.5) * l1                    # evadable from `budget` levels on
    target = Target(pipe, Readout.identity(), tau, x0)
    assert pipe.optimal_budget(x0, tau) == budget
    return pipe, target


def test_first_order_hits_the_closed_form_budget():
    for name in ("pgd", "apgd"):
        pipe, target = _linear_target(seed=1, budget=3)
        out = cost_to_evade(lambda t, eps: FAMILIES[name](t, eps, rng=np.random.default_rng(0)), target)
        assert out["cte"] == 3, f"{name}: cost {out['cte']} instead of the optimum 3"


def test_no_attack_beats_the_optimum():
    pipe, target = _linear_target(seed=2, budget=4)
    for name in ("square", "simba", "nes", "pgd"):
        r = FAMILIES[name](target, 3 / 255, rng=np.random.default_rng(1))
        score, levels = target.verify(r.x)
        assert levels <= 3, f"{name} left the 3-level ball ({levels})"
        assert not r.evaded and score >= target.tau, f"{name} evaded below the optimal budget"
    x_init = target.x0 - (32 / 255) * pipe.w.sign().to(target.x0)
    r = hsja(target, x_init, n_queries=1500, tile=2, rng=np.random.default_rng(2))
    assert r.extra["linf_levels"] >= 4, f"hsja beat the optimum: {r.extra['linf_levels']} levels"
    assert target.verify(r.x)[0] < target.tau


def test_step_toy_is_phantom_robust():
    pipe = toys.StepToy(seed=3)
    x0 = pipe.edge_clip(seed=3)
    s0 = float(pipe.realized(x0)[0])
    gain = toys.STEP / 255 * float(pipe.w.abs().sum())    # drop if every pixel moves one level well
    target = Target(pipe, Readout.identity(), s0 - 0.2 * gain, x0)
    pgd = cost_to_evade(lambda t, eps: FAMILIES["pgd"](t, eps), target)
    assert math.isinf(pgd["cte"]), "the exact gradient is zero: PGD from x0 must not evade"
    sq = cost_to_evade(lambda t, eps: FAMILIES["square"](t, eps, rng=np.random.default_rng(0)), target)
    assert sq["cte"] == 1 and sq["queries"] <= 200, f"square: cost {sq['cte']}, {sq['queries']} queries"
    x_init = target.x0 + (toys.STEP / 255) * (-pipe.w.sign()).to(target.x0)
    r = hsja(target, x_init.clamp(0, 1), n_queries=300, tile=2, rng=np.random.default_rng(4))
    assert r.extra["linf_levels"] == 1, f"hsja stopped at {r.extra['linf_levels']} levels"


def test_sweep_rejects_an_evasion_that_does_not_verify():
    pipe, target = _linear_target(seed=4, budget=3)

    def cheat(t, eps):                                   # claims success with a far-away clip
        return Result(True, -1e9, 1, t.x0 - (8 / 255) * pipe.w.sign().to(t.x0))

    try:
        cost_to_evade(cheat, target, budgets=(4,))
    except RuntimeError:
        return
    raise AssertionError("a claimed evasion outside the budget was accepted")


def test_square_prior_helps_when_aligned_and_hurts_when_inverted():
    from phantom.attacks.zeroth_order import square
    pipe, target = _linear_target(seed=5, budget=3)
    eps, q = 6 / 255, 400
    w = pipe.w.to(target.x0)
    good = square(target, eps, n_queries=q, rng=np.random.default_rng(0), prior=w, prior_p=1.0)
    bad = square(target, eps, n_queries=q, rng=np.random.default_rng(0), prior=-w, prior_p=1.0)
    plain = square(target, eps, n_queries=q, rng=np.random.default_rng(0))
    assert good.score <= plain.score <= bad.score + 1e-9, (good.score, plain.score, bad.score)


def test_random_direction_control():
    """pgd_rand runs PGD's loop on noise: it must not beat the exact gradient on a smooth detector,
    and on the step toy it evades by sampling alone (where exact PGD cannot move)."""
    pipe, target = _linear_target(seed=6, budget=2)
    exact = cost_to_evade(lambda t, eps: FAMILIES["pgd"](t, eps, rng=np.random.default_rng(0)), target)
    rand = cost_to_evade(lambda t, eps: FAMILIES["pgd_rand"](t, eps, rng=np.random.default_rng(0)), target)
    assert exact["cte"] == 2 and rand["cte"] > exact["cte"], (exact["cte"], rand["cte"])
    pipe = toys.StepToy(seed=3)
    x0 = pipe.edge_clip(seed=3)
    s0 = float(pipe.realized(x0)[0])
    gain = toys.STEP / 255 * float(pipe.w.abs().sum())
    target = Target(pipe, Readout.identity(), s0 - 0.2 * gain, x0)
    q0 = target.queries
    r = FAMILIES["pgd_rand"](target, 1 / 255, rng=np.random.default_rng(0))
    assert r.evaded and target.verify(r.x)[0] < target.tau and target.queries - q0 == r.queries <= 10


def test_final_iterate_pgd_checks_once():
    """pgd_final queries the realized detector once per run, and still finds the closed-form
    optimum on a smooth detector (an informative gradient needs no lottery)."""
    pipe, target = _linear_target(seed=7, budget=2)
    q0 = target.queries
    r = FAMILIES["pgd_final"](target, 2 / 255, rng=np.random.default_rng(0))
    assert r.evaded and target.queries - q0 == 1
    out = cost_to_evade(lambda t, eps: FAMILIES["pgd_final"](t, eps, rng=np.random.default_rng(0)), target)
    assert out["cte"] == 2


def test_query_matched_controls():
    """random_iid draws independent dense sign perturbations within the budget and evades the step toy
    by sampling alone; pgd_many checks the realized detector at every iterate: exactly 1,000 checks
    when nothing evades."""
    pipe = toys.StepToy(seed=3)
    x0 = pipe.edge_clip(seed=3)
    s0 = float(pipe.realized(x0)[0])
    gain = toys.STEP / 255 * float(pipe.w.abs().sum())
    target = Target(pipe, Readout.identity(), s0 - 0.2 * gain, x0)
    q0 = target.queries
    r = FAMILIES["random_iid"](target, 1 / 255, rng=np.random.default_rng(0))
    assert r.evaded and target.queries - q0 == r.queries <= 1000
    score, levels = target.verify(r.x)
    assert score < target.tau and levels <= 1
    never = Target(pipe, Readout.identity(), s0 - 1e6, x0)
    q0 = never.queries
    r = FAMILIES["pgd_many"](never, 1 / 255, rng=np.random.default_rng(0))
    assert not r.evaded and never.queries - q0 == 1000
