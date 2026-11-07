#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
auditrobust_metrics.py
=======================
Reference implementation of the robustness quantities defined in the paper
"Auditing Robustness: Adaptive Evasion of AI-Generated Video Detectors and the
Codec-Motion Substrate as a Robust Anchor."

This module COMPUTES the C7 quantities from real measurements you provide
(detector scores, per-clip evasion budgets, perturbation norms, etc.). It does
NOT fabricate any result. The __main__ block runs a SYNTHETIC smoke test that
demonstrates the expected behavior of each function and verifies the one
mathematical property the paper proves (the OR-fusion robustness floor,
Proposition 1). The synthetic data is clearly labeled as synthetic; replace it
with your measured arrays to produce the paper's tables.

Dependencies: numpy only (tested with numpy 2.x).

Quantities implemented
----------------------
  roc_auc(scores, labels)                  ROC-AUC via the rank (Mann-Whitney) estimator
  attack_success_rate(...)                 fraction of flagged-generated clips driven below threshold
  cost_to_evade_from_budgets(...)          smallest budget reaching success rate rho (Def. 1)
  cost_to_evade_perclip(...)               rho-quantile of per-clip minimal evasion budgets
  auc_under_attack(...)                    AUC at each budget on the grid
  bootstrap_ci(...)                        percentile bootstrap CI for any per-clip statistic (C5)
  empirical_lipschitz_gain(...)            quantile of ||d feat|| / ||d pixels|| (estimates L, Assumption 1, E3a)
  boundary_margin(...)                     low-quantile distance to boundary (estimates gamma, Assumption 2)
  within_class_cost_bound(gamma, L)        the gamma/L within-class cost bound of Proposition 1
  masking_check(...)                       obfuscated-gradients audit: require WB success >= BB success
  or_fusion_perclip_budget(...)            per-clip OR-fusion evasion budget = max over channels
  verify_or_floor(...)                     numerically checks the containment floor (Theorem 1 / Prop 2)
"""

from __future__ import annotations
import numpy as np


# ----------------------------------------------------------------------
# Detection quality
# ----------------------------------------------------------------------
def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC-AUC with higher score = class 1 (generated). Rank estimator; ties at 0.5.

    scores : (N,) real-valued detector scores
    labels : (N,) in {0,1}; 1 == generated (positive)
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(int)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    avg = sums / counts
    ranks = avg[inv]
    sum_pos = ranks[labels == 1].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def recall_at_fpr(scores: np.ndarray, labels: np.ndarray, fpr_target: float) -> float:
    """True-positive rate at a fixed false-positive rate (deployable operating point)."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(int)
    neg = scores[labels == 0]
    pos = scores[labels == 1]
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    thr = np.quantile(neg, 1.0 - fpr_target)  # threshold giving <= fpr_target on negatives
    return float((pos >= thr).mean())


# ----------------------------------------------------------------------
# Attack success and cost-to-evade (Definition 1)
# ----------------------------------------------------------------------
def attack_success_rate(post_attack_scores: np.ndarray,
                        threshold: float,
                        originally_flagged: np.ndarray | None = None) -> float:
    """Fraction of (originally-flagged) generated clips driven below threshold.

    post_attack_scores : (M,) detector scores on perturbed generated clips
    threshold          : decision threshold t (flag generated if score >= t)
    originally_flagged : optional (M,) bool; restrict to clips correctly flagged pre-attack
    """
    s = np.asarray(post_attack_scores, dtype=float)
    if originally_flagged is not None:
        mask = np.asarray(originally_flagged).astype(bool)
        s = s[mask]
        if s.size == 0:
            return float("nan")
    return float((s < threshold).mean())


def cost_to_evade_from_budgets(budgets: np.ndarray,
                               success_rates: np.ndarray,
                               rho: float = 0.5) -> float:
    """Smallest budget at which attack success reaches rho (Def. 1), linearly interpolated.

    budgets        : (K,) increasing perturbation budgets
    success_rates  : (K,) attack success at each budget (need not be monotone; we
                     use the running max to respect that more budget cannot reduce
                     an attacker's reachable success)
    Returns np.inf if rho is never reached on the grid.
    """
    b = np.asarray(budgets, dtype=float)
    sr = np.maximum.accumulate(np.asarray(success_rates, dtype=float))
    if sr[-1] < rho:
        return float("inf")
    k = int(np.argmax(sr >= rho))
    if k == 0:
        return float(b[0])
    # linear interpolation between (b[k-1], sr[k-1]) and (b[k], sr[k])
    s0, s1 = sr[k - 1], sr[k]
    if s1 == s0:
        return float(b[k])
    frac = (rho - s0) / (s1 - s0)
    return float(b[k - 1] + frac * (b[k] - b[k - 1]))


def cost_to_evade_perclip(per_clip_min_budget: np.ndarray, rho: float = 0.5) -> float:
    """Cost-to-evade as the rho-quantile of per-clip minimal evasion budgets.

    per_clip_min_budget : (N,) smallest budget that evades each clip (np.inf if
                          the clip is never evaded within the searched range).
    """
    e = np.asarray(per_clip_min_budget, dtype=float)
    return float(np.quantile(e, rho, method="linear"))


def auc_under_attack(scores_by_budget: dict,
                     labels: np.ndarray) -> dict:
    """AUC at each budget. scores_by_budget maps budget -> (N,) scores (generated
    clips perturbed at that budget; real clips left clean). Returns budget -> AUC."""
    return {b: roc_auc(s, labels) for b, s in sorted(scores_by_budget.items())}


# ----------------------------------------------------------------------
# Uncertainty (C5): percentile bootstrap
# ----------------------------------------------------------------------
def bootstrap_ci(per_clip_values: np.ndarray,
                 stat_fn=np.mean,
                 B: int = 1000,
                 alpha: float = 0.05,
                 seed: int = 0) -> tuple:
    """Percentile bootstrap CI for stat_fn over per-clip values.

    Returns (point_estimate, lo, hi). For AUC, pass paired (scores, labels) and a
    stat_fn closure; here we keep the simple per-value case used for budgets/gains.
    """
    x = np.asarray(per_clip_values, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(x)
    boot = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        boot[b] = stat_fn(x[idx])
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(stat_fn(x)), float(lo), float(hi)


def bootstrap_auc_ci(scores: np.ndarray, labels: np.ndarray,
                     B: int = 1000, alpha: float = 0.05, seed: int = 0) -> tuple:
    """Percentile bootstrap CI for ROC-AUC (paired resample of clips)."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(int)
    rng = np.random.default_rng(seed)
    n = len(scores)
    boot = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        boot[b] = roc_auc(scores[idx], labels[idx])
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return roc_auc(scores, labels), float(lo), float(hi)


# ----------------------------------------------------------------------
# Assumption 1 test (E3a): realized Lipschitz gain of a feature map
# ----------------------------------------------------------------------
def empirical_lipschitz_gain(feat_clean: np.ndarray,
                             feat_perturbed: np.ndarray,
                             pixel_delta_norm: np.ndarray,
                             q: float = 0.5) -> float:
    """Quantile of the ratio ||feat(v+d) - feat(v)|| / ||d|| over fine perturbations.

    This estimates the gain L of Assumption 1 (Appendix D). A SMALL value means the feature
    map suppresses the perturbation (the robustness mechanism of the codec-MV substrate).
    Compare codec-MV vs deep. q=0.5 gives the median; use a higher q (e.g. 0.95) for a more
    conservative L as in the paper.

    feat_clean, feat_perturbed : (N, F) feature vectors
    pixel_delta_norm           : (N,) ||delta|| in the chosen pixel norm
    """
    fc = np.asarray(feat_clean, dtype=float)
    fp = np.asarray(feat_perturbed, dtype=float)
    dn = np.asarray(pixel_delta_norm, dtype=float)
    feat_change = np.linalg.norm(fp - fc, axis=1)
    ratios = feat_change / np.maximum(dn, 1e-12)
    return float(np.quantile(ratios, q))


def boundary_margin(dist_to_boundary: np.ndarray, q: float = 0.1) -> float:
    """Estimate the feature-space margin gamma (Assumption 2, Appendix D) as a low quantile
    of the (nonnegative) distances from clean generated features to the decision boundary."""
    d = np.abs(np.asarray(dist_to_boundary, dtype=float))
    return float(np.quantile(d, q))


def within_class_cost_bound(gamma: float, L: float) -> float:
    """The within-class cost-to-evade lower bound gamma / L of Proposition 1.

    A larger value means fine perturbations must be larger to evade the channel. For the
    codec-MV channel L is small, so gamma/L is comparatively large; for deep channels L is
    large, so gamma/L is tiny. This is a CONDITIONAL bound (within the fine-perturbation
    class); the unrestricted cost-to-evade is measured directly (E2)."""
    return float(gamma / max(L, 1e-12))


# ----------------------------------------------------------------------
# Obfuscated-gradients audit (E3b): WB must be >= BB
# ----------------------------------------------------------------------
def masking_check(wb_success: float, bb_success: float, tol: float = 1e-6) -> dict:
    """Return the WB-minus-BB gap and whether a robustness claim is admissible.

    A claim is admissible only if the white-box surrogate attack is at least as
    successful as the strongest black-box/transfer attack at the same budget. If
    BB > WB, the white-box attack is masked and the result must be rejected until
    the attack is strengthened (Athalye et al.).
    """
    gap = float(wb_success - bb_success)
    return {"wb_success": float(wb_success),
            "bb_success": float(bb_success),
            "wb_minus_bb": gap,
            "admissible": bool(gap >= -tol)}


# ----------------------------------------------------------------------
# OR-fusion and the Proposition 1 floor
# ----------------------------------------------------------------------
def or_fusion_perclip_budget(channel_budgets: list[np.ndarray]) -> np.ndarray:
    """Per-clip OR-fusion evasion budget.

    Under a monotone single-direction perturbation, evading the disjunctive
    fusion requires evading EVERY channel, so the per-clip budget is the elementwise
    MAX of the per-channel budgets. (In general directions the true budget is >= this,
    so this is a lower bound, consistent with Proposition 1 being a >= statement.)
    """
    arrs = [np.asarray(a, dtype=float) for a in channel_budgets]
    return np.maximum.reduce(arrs)


def verify_or_floor(channel_budgets: list[np.ndarray], rho: float = 0.5) -> dict:
    """Numerically verify Proposition 1 at the population level:
        cost_to_evade(OR) >= max_k cost_to_evade(channel_k).
    Returns the per-channel costs, the OR cost, and the boolean check."""
    per_channel = [cost_to_evade_perclip(a, rho) for a in channel_budgets]
    or_budget = or_fusion_perclip_budget(channel_budgets)
    or_cost = cost_to_evade_perclip(or_budget, rho)
    return {"per_channel_cost": per_channel,
            "or_cost": or_cost,
            "max_channel_cost": float(max(per_channel)),
            "floor_holds": bool(or_cost >= max(per_channel) - 1e-9)}


# ======================================================================
# SYNTHETIC SMOKE TEST  (demonstration only; NOT paper results)
# ======================================================================
def _smoke_test() -> None:
    rng = np.random.default_rng(7)
    print("=" * 70)
    print("SYNTHETIC SMOKE TEST  -- demonstration of expected behavior.")
    print("These numbers are simulated, not measured. Replace inputs with your")
    print("real arrays (E1-E7 in the runbook) to produce the paper's tables.")
    print("=" * 70)

    N = 4000
    labels = np.r_[np.ones(N // 2), np.zeros(N // 2)].astype(int)

    # (1) Clean detection: a 'deep' detector and a weaker 'codec-MV' detector.
    deep_clean = np.where(labels == 1, rng.normal(2.5, 1.0, N), rng.normal(0.0, 1.0, N))
    mv_clean = np.where(labels == 1, rng.normal(1.0, 1.0, N), rng.normal(0.0, 1.0, N))
    auc_deep = roc_auc(deep_clean, labels)
    auc_mv = roc_auc(mv_clean, labels)
    print(f"\n[clean AUC]  deep={auc_deep:.3f}   codec-MV={auc_mv:.3f}"
          "   (deep is the stronger clean detector, as expected)")
    pe, lo, hi = bootstrap_auc_ci(mv_clean, labels, B=500)
    print(f"[C5 bootstrap] codec-MV AUC={pe:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")

    # (2) Cost-to-evade: per-clip minimal budget to evade each channel.
    #     Deep flips at tiny budgets; codec-MV needs large, perceptible budgets.
    eps_grid = np.linspace(0, 1.0, 41)
    deep_budget = np.abs(rng.normal(0.03, 0.01, N // 2))   # tiny
    mv_budget = np.abs(rng.normal(0.45, 0.12, N // 2))     # large
    c_deep = cost_to_evade_perclip(deep_budget, rho=0.5)
    c_mv = cost_to_evade_perclip(mv_budget, rho=0.5)
    print(f"\n[cost-to-evade @rho=0.5]  deep={c_deep:.3f}   codec-MV={c_mv:.3f}"
          f"   (ratio MV/deep = {c_mv / c_deep:.1f}x)")

    # success-rate curves from the per-clip budgets, then cost via the grid API
    sr_deep = np.array([(deep_budget <= e).mean() for e in eps_grid])
    sr_mv = np.array([(mv_budget <= e).mean() for e in eps_grid])
    print(f"[grid API check]   deep={cost_to_evade_from_budgets(eps_grid, sr_deep):.3f}"
          f"   codec-MV={cost_to_evade_from_budgets(eps_grid, sr_mv):.3f}")

    # (3) Assumption 1 (E3a): codec-MV feature map should have a much smaller gain.
    F = 13
    delta_norm = np.abs(rng.normal(0.02, 0.005, N))
    deep_fc = rng.normal(0, 1, (N, 768))
    deep_fp = deep_fc + rng.normal(0, 1, (N, 768)) * delta_norm[:, None] * 8.0  # high gain
    mv_fc = rng.normal(0, 1, (N, F))
    mv_fp = mv_fc + rng.normal(0, 1, (N, F)) * delta_norm[:, None] * 0.4        # low gain
    g_deep = empirical_lipschitz_gain(deep_fc, deep_fp, delta_norm)
    g_mv = empirical_lipschitz_gain(mv_fc, mv_fp, delta_norm)
    print(f"\n[Assumption 1 / E3a]  gain(deep)={g_deep:.2f}   gain(codec-MV)={g_mv:.2f}"
          f"   (codec-MV gain << deep gain, as Assumption 1 requires)")

    # (3b) Proposition 1: the within-class cost bound gamma/L (gamma = boundary margin).
    gamma_mv = boundary_margin(np.abs(rng.normal(1.2, 0.4, N)), q=0.1)
    gamma_deep = boundary_margin(np.abs(rng.normal(1.2, 0.4, N)), q=0.1)
    bound_mv = within_class_cost_bound(gamma_mv, g_mv)
    bound_deep = within_class_cost_bound(gamma_deep, g_deep)
    print(f"[Proposition 1]  within-class bound gamma/L:  codec-MV={bound_mv:.3f}"
          f"   deep={bound_deep:.5f}   (codec-MV bound >> deep bound)")

    # (3c) Proposition 3: a channel's FPR and cost-to-evade move together with its threshold.
    real_scores = rng.normal(0.0, 1.0, N)
    gen_scores = rng.normal(2.0, 1.0, N)              # generated clips score higher
    t_lo, t_hi = 0.5, 1.5                             # raising the threshold cuts false positives
    alpha_lo = float((real_scores >= t_lo).mean())
    alpha_hi = float((real_scores >= t_hi).mean())
    gap_lo = float(np.maximum(gen_scores - t_lo, 0.0).mean())   # score-space cost-to-evade proxy
    gap_hi = float(np.maximum(gen_scores - t_hi, 0.0).mean())
    print(f"[Proposition 3]  raise threshold {t_lo}->{t_hi}:  FPR {alpha_lo:.3f}->{alpha_hi:.3f}"
          f"   mean score-gap {gap_lo:.3f}->{gap_hi:.3f}   (both fall together)")

    # (4) Obfuscated-gradients audit (E3b): WB must be >= BB.
    good = masking_check(wb_success=0.61, bb_success=0.44)
    bad = masking_check(wb_success=0.30, bb_success=0.55)
    print(f"\n[masking check]  admissible case: gap={good['wb_minus_bb']:+.2f} "
          f"admissible={good['admissible']}")
    print(f"[masking check]  MASKED case:      gap={bad['wb_minus_bb']:+.2f} "
          f"admissible={bad['admissible']}  (correctly rejected)")

    # (6) Theorem 1 / Proposition 2: OR-fusion containment floor.  Verify numerically.
    res = verify_or_floor([mv_budget[: N // 2], deep_budget[: N // 2]], rho=0.5)
    print(f"\n[Theorem 1 / Prop 2]  per-channel costs={[round(c,3) for c in res['per_channel_cost']]}"
          f"  OR cost={res['or_cost']:.3f}  >= max channel={res['max_channel_cost']:.3f} ?"
          f"  -> {res['floor_holds']}")

    # ---- self-tests of the proven / definitional properties (real maths) ----
    assert 0.0 <= auc_deep <= 1.0 and 0.0 <= auc_mv <= 1.0
    assert c_mv > c_deep, "synthetic codec-MV should cost more to evade than deep"
    assert g_mv < g_deep, "codec-MV gain should be smaller (Assumption 1)"
    assert bound_mv > bound_deep, "Proposition 1: codec-MV within-class bound gamma/L > deep"
    assert alpha_hi <= alpha_lo and gap_hi <= gap_lo, "Proposition 3: FPR and cost fall together"
    assert good["admissible"] and not bad["admissible"], "masking check logic"
    assert res["floor_holds"], "OR-fusion containment floor (Theorem 1) must hold by construction"
    # extra: OR floor must hold across many random draws (population statement)
    for s in range(50):
        r = np.random.default_rng(s)
        a = np.abs(r.normal(0.3, 0.2, 1500))
        b = np.abs(r.normal(0.1, 0.05, 1500))
        assert verify_or_floor([a, b], rho=0.5)["floor_holds"]
        assert verify_or_floor([a, b], rho=0.9)["floor_holds"]
    print("\nAll self-tests passed (definitional, Proposition-1 bound, and containment-floor "
          "properties hold).")
    print("Smoke test complete.\n")


if __name__ == "__main__":
    _smoke_test()
