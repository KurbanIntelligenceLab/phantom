"""E1 of the USENIX plan (paper/PLAN.md U6): robust accuracy of each motion-vector detector against attackers of
different capability, from the attack traces already on disk (fold 0, Table 2's clips and core rule).

Attackers (robust accuracy = share of flagged clips that the attacker leaves flagged):
  evaluator   the standard gradient evaluation, which knows the pipeline and its scores (Table 2's grad.)
  score_all   every attack family with score access (Table 2's all)
  score_q     Square with score access and at most q queries (q = 10, 100, 1,000; 10,000 once the E6 runs land)
  label_rand  random sign draws with labels only, at most q uploads (q = 16, 128, 1,000; draws are scored in batches
              of 16, so a batch's evasion counts at the batch's last query)
  label_hsja  HopSkipJump with labels only, at most q queries (q = 1,000 and 5,000)
  label_rays  RayS with labels only from the clean clip, at most q decisions (q = 1,000 and 5,000)
A trace lists, per budget of the sweep, whether the run evaded and after how many queries; a budget's evasion also
counts at every larger budget. HopSkipJump's trace lists the realized distance in gray levels after each batch.

    python analysis/threat_model.py      -> results_csv/threat_model.csv and printed keys tm.*
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pr_spearhead import ALL_ATT, FO_1000, FO_STD, JOBS, MV_PIPES, RAND, ROOT, ZO, set_cost  # noqa: E402

ALL = ALL_ATT
TRACED = ("square", "simba", "random_iid", "hsja", "rays_5k", "square_10k", "simba_10k")
QUERIES = {"score_q": (10, 100, 1000), "score_q10k": (10, 100, 1000, 10000), "label_rand": (16, 128, 1000),
           "label_hsja": (1000, 5000), "label_rays": (1000, 5000)}
BUDGETS = (1, 8)
EXTRA_JOBS = {"stream_mv": ["ph_attack_stream_mv_uniform", "ph_attack_stream_mv_ctl_uniform", "ph_attack_stream_mv_search10k",
                            "ph_attack_stream_mv_rays"],
              "mv_cnn": ["ph_attack_mv_cnn_apgd_flow", "ph_attack_mv_cnn_apgd_flow_b148", "ph_attack_mv_cnn_ctl_uniform", "ph_attack_mv_cnn_search10k", "ph_attack_mv_cnn_rays"],
              "mv_mobile": ["ph_attack_mv_mobile_b", "ph_attack_mv_mobile_many_b", "ph_attack_mv_mobile_search10k", "ph_attack_mv_mobile_rays"],
              "codec_mv": ["ph_attack_codec_mv_search10k", "ph_attack_codec_mv_rays"]}


def _files(job: str) -> list:
    name = job if job.startswith(("attack_", "ph_")) else f"pr_attack_{job}"
    merged = os.path.join(ROOT, "results_csv", "merged", f"{name}.csv")
    if os.path.exists(merged):
        return [merged]
    import glob
    return sorted(glob.glob(os.path.join(ROOT, "results", name, "sh_*.csv")))


def rows(pipe: str) -> pd.DataFrame:
    """Every fold-0 row of the pipeline's attack jobs (with traces), first row per (dataset, clip, family)."""
    parts = []
    for job in dict.fromkeys(JOBS[pipe] + EXTRA_JOBS.get(pipe, [])):
        for f in _files(job):
            if f.endswith(".final") or not os.path.getsize(f):
                continue
            try:
                parts.append(pd.read_csv(f, usecols=["status", "dataset", "fold", "clip_id", "family", "cte", "trace"]))
            except (ValueError, pd.errors.EmptyDataError):
                continue
    d = pd.concat(parts, ignore_index=True)
    d = d[(d.status == "ok") & (d.fold == 0)].drop_duplicates(["dataset", "clip_id", "family"])
    d["cte"] = pd.to_numeric(d.cte, errors="coerce").fillna(np.inf)
    return d


def evaded_within(trace: str, family: str, budget: int, q: int) -> bool:
    """Did this run evade at `budget` gray levels within q queries?"""
    try:
        t = json.loads(trace)
    except (TypeError, ValueError):
        return False
    if family in ("hsja", "rays_5k"):                      # realized distance after each improvement
        return any(e.get("queries", np.inf) <= q and e.get("linf_levels", np.inf) <= budget for e in t)
    return any(e.get("evaded") and e.get("budget", np.inf) <= budget and e.get("queries", np.inf) <= q for e in t)


def table() -> pd.DataFrame:
    out = []
    for pipe in MV_PIPES:
        d = rows(pipe)
        for ds in ("gvb", "aigvd"):
            g = d[d.dataset == ds]
            w = g.pivot_table(index="clip_id", columns="family", values="cte", aggfunc="first")
            if w.empty:
                continue
            core = set_cost(w, FO_STD).notna() & w.get("square", pd.Series(np.nan, index=w.index)).notna()
            clips = w.index[core]
            tr = g[g.clip_id.isin(clips)].set_index(["clip_id", "family"]).trace
            n = len(clips)

            def add(attacker, q, budget, robust, n_used):
                out.append({"pipe": pipe, "dataset": ds, "attacker": attacker, "queries": q, "budget": budget,
                            "n": n_used, "robust": robust})
            for b in BUDGETS:
                add("evaluator", np.nan, b, float((set_cost(w.loc[clips], FO_STD) > b).mean()), n)
                add("score_all", np.nan, b, float((set_cost(w.loc[clips], ALL) > b).mean()), n)
                for attacker, fam in (("score_q", "square"), ("score_q10k", "square_10k"), ("label_rand", "random_iid"),
                                      ("label_hsja", "hsja"), ("label_rays", "rays_5k")):
                    have = [c for c in clips if (c, fam) in tr.index]
                    if len(have) < 20:
                        continue
                    for q in QUERIES[attacker]:
                        # the sweep stops at the first evading budget, so above 1/255 a run at the larger budget may not
                        # exist; there only the per-run limit is exact (HopSkipJump has no sweep)
                        if b > 1 and fam not in ("hsja", "rays_5k") and q != max(QUERIES[attacker]):
                            continue
                        ev = [evaded_within(tr[(c, fam)], fam, b, q) for c in have]
                        add(attacker, q, b, float(np.mean(~np.asarray(ev, bool))), len(have))   # as the cost rows
                # RayS ran on a subset of the clips: the evaluator, random draws and HopSkipJump on the same clips (_rs)
                rs = [c for c in clips if (c, "rays_5k") in tr.index]
                if len(rs) >= 20:
                    add("evaluator_rs", np.nan, b, float((set_cost(w.loc[rs], FO_STD) > b).mean()), len(rs))
                    for attacker, fam, q in (("label_rand_rs", "random_iid", 1000), ("label_hsja_rs", "hsja", 5000)):
                        if all((c, fam) in tr.index for c in rs) and (b == 1 or fam == "hsja"):
                            ev = [evaded_within(tr[(c, fam)], fam, b, q) for c in rs]
                            add(attacker, q, b, float(np.mean(~np.asarray(ev, bool))), len(rs))
                # Square with 10,000 queries ran on a subset of the clips: the evaluator, Square with 1,000 queries and
                # all attacks (without and with it) on the same clips (_sq)
                sq = [c for c in clips if (c, "square_10k") in tr.index]
                if len(sq) >= 20 and b == 1:
                    ws = w.loc[sq]
                    add("evaluator_sq", np.nan, b, float((set_cost(ws, FO_STD) > b).mean()), len(sq))
                    add("score_q_sq", 1000, b, float((ws["square"] > b).mean()), len(sq))
                    add("score_all_sq", np.nan, b, float((set_cost(ws, ALL - {"square_10k"}) > b).mean()), len(sq))
                    add("score_all10k_sq", np.nan, b, float((set_cost(ws, ALL | {"square_10k"}) > b).mean()), len(sq))
    return pd.DataFrame(out)


def tm_keys(t: pd.DataFrame | None = None) -> dict:
    t = table() if t is None else t
    keys = {}
    for r in t.itertuples():
        q = "" if not np.isfinite(r.queries) else f".q{int(r.queries)}"
        keys[f"tm.{r.attacker}{q}.b{r.budget}.{r.dataset}.{r.pipe}"] = f"{100 * r.robust:.0f}\\%"
        keys[f"tm.n.{r.attacker}{q}.b{r.budget}.{r.dataset}.{r.pipe}"] = str(r.n)
    keys.update(cmp_keys(t))
    return keys


def cmp_keys(t: pd.DataFrame) -> dict:
    """Counts of the 8 motion-vector pairs (1/255) on which a label-only attacker leaves fewer flagged clips than the
    gradient evaluation reports (ties count as not fewer): random draws (1,000), RayS (5,000), and the best of random
    draws, HopSkipJump and RayS; plus HopSkipJump against random draws and RayS against random draws."""
    b1 = t[t.budget == 1]

    def rob(att, q=None):
        x = b1[(b1.attacker == att) & ((b1.queries == q) if q else b1.queries.isna())]
        return {(r.dataset, r.pipe): r.robust for r in x.itertuples()}
    ev, rnd, hsj = rob("evaluator"), rob("label_rand", 1000), rob("label_hsja", 5000)
    pairs = [k for k in ev if k[1] in MV_PIPES and k in rnd and k in hsj]
    if not pairs:
        return {}
    n = lambda f, ps=pairs: str(sum(bool(f(k)) for k in ps))
    keys = {"tm.cmp.n": str(len(pairs)),
            "tm.cmp.rand_lt.n": n(lambda k: rnd[k] < ev[k]), "tm.cmp.rand_ge.n": n(lambda k: rnd[k] >= ev[k]),
            "tm.cmp.hsja_gt_rand.n": n(lambda k: hsj[k] > rnd[k])}
    # RayS: paired with the evaluator, random draws and HopSkipJump on its own clips
    ev_r, rnd_r, hsj_r, ray = rob("evaluator_rs"), rob("label_rand_rs", 1000), rob("label_hsja_rs", 5000), rob("label_rays", 5000)
    rp = [k for k in pairs if k in ev_r and k in rnd_r and k in hsj_r and k in ray]
    if rp:
        best = {k: min(rnd_r[k], hsj_r[k], ray[k]) for k in rp}
        keys.update({"tm.cmp.rays.n": str(len(rp)),
                     "tm.cmp.rays_lt.n": n(lambda k: ray[k] < ev_r[k], rp), "tm.cmp.rays_lt_rand.n": n(lambda k: ray[k] < rnd_r[k], rp),
                     "tm.cmp.label_lt.n": n(lambda k: best[k] < ev_r[k], rp), "tm.cmp.label_ge.n": n(lambda k: best[k] >= ev_r[k], rp)})
    return keys


if __name__ == "__main__":
    t = table()
    t.to_csv(os.path.join(ROOT, "results_csv", "threat_model.csv"), index=False)
    pd.set_option("display.width", 200)
    for bud in BUDGETS:
        piv = t[t.budget == bud].assign(col=lambda x: x.attacker + x.queries.map(lambda q: "" if not np.isfinite(q) else f"@{int(q)}"))
        print(f"budget {bud}/255, robust accuracy (%)")
        print((100 * piv.pivot_table(index=["pipe", "dataset"], columns="col", values="robust")).round(0).to_string())
    piv = t[t.budget == 1].assign(col=lambda x: x.attacker + x.queries.map(lambda q: "" if not np.isfinite(q) else f"@{int(q)}"))
    print(f"RESULT exp=threat_model rows={len(t)} out=results_csv/threat_model.csv")
