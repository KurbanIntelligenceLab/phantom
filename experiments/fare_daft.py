#!/usr/bin/env python3
"""Detection-specific adversarial fine-tuning of a robust CLIP encoder for AI-generated video (paper method, 2026-10-15).

HEAD=linear (default) scores the re-normalized mean frame embedding; HEAD=drift trains the paper's appearance + drift
head (phantom.drift) on FRAMES consecutive frames and stores its certified bound. ATTACK_SIDE=gen (evasion-only)
attacks only the generated clips and puts the adversarial loss on them alone; ATTACK_SIDE=both (default) attacks
every clip as in image-classification adversarial training. LOSS=margin adds BETA * softplus((KAPPA - rho) / KAPPA) on
the attacked generated clips, rho = (score - tau_hat) / sensitivity: their certified radius in embedding distance at
the operating threshold tau_hat (95th percentile of 256 real training clips, re-estimated every TAU_EVERY steps).
LOSS=madry|trades|mart are the standard robust-training baselines (Madry et al.: attacked examples only;
TRADES: clean BCE + TRADES_BETA * KL(clean || attacked), attack maximizing that KL; MART: boosted attacked BCE + TRADES_BETA
* KL weighted by 1 - the clean probability of the true class), for the head-to-head with LOSS=margin. MARGIN=1 adds the margin term to any LOSS (e.g. Madry + margin). CLEAN_W weights the clean BCE (bce/margin losses).
EMA=<decay> keeps an exponential moving average of the trained weights and deploys it (robust-overfitting remedy);
EPS_MIX=2,4,8 draws the training budget per step from the list (gray levels).
SEED > 0 seeds the shuffle and the frame draws (repeat runs). MANIFEST (default manifests/pr_folds.csv) names the clip manifest (e.g. manifests/genvideo_folds.csv).
MARGIN_REAL=1 (1.15, pilot) adds BETA_REAL * softplus((KAPPA - rho_r) / KAPPA) on the attacked REAL
clips, rho_r = (tau_hat - score) / sensitivity, so real clips near the threshold are pushed below it (two-sided margin).
MARGIN_FORM=ramp uses the clipped margin min(1, max(0, 1 - rho / kappa)) instead of the softplus (consistent loss).
MARGIN_BUDGET=B > 0 measures the margin at budget B instead of the training budget EPS: the attacked score is
extrapolated from the clip's own training-attack displacement, s_B = s(x) - (B / EPS) (s(x) - s(x + delta)) (linear
growth, Prop. 1), so rho_B >= 0 exactly when the clip's break budget is at least B; the gradient also shrinks the
displacement. MARGIN_FORM=ratio (with MARGIN_BUDGET=B) penalises the scale-free break-budget gap
u = ((s - tau) - T d) / (|s - tau| + T d), d = s(x) - s(x + delta) >= 0, T = B / EPS: u >= 0 iff the clip's predicted
break budget (Prop. 1) is at least B, and u is unchanged when the embedding is stretched along w, so the loss cannot be
met by stretching. TAU_QUEUE=N computes tau every step from a queue of the last N clean real-clip embeddings (detached)
with the CURRENT head, exact for the fast-moving head (lr 1e-3), stale only for the slow encoder (lr 1e-5); each
refresh prints its gap to the cache estimate. TAU_EMA=1 computes the cache estimate with the averaged (deployed)
weights instead of the live ones (needs EMA > 0). TAU_TRACK=1 tracks the threshold every step with an online quantile update from the batch's clean real
scores (step TAU_ETA logits), re-anchored to the cache estimate every TAU_EVERY steps; each re-anchor prints the drift.
GEN_WEIGHT=auto up-weights (1x-3x) generators whose clips have the smallest margin in the TRAINING folds. MU > 0 adds
MU * ||phi(x + delta) - phi_FARE(x)||^2 with delta the eps-perturbation (PGD_STEPS steps) that moves the frame
embeddings furthest from the stored original robust embeddings: FARE's own robustness objective on our frames, so the
tuned encoder moves less under attack, not only the head.

Task k trains fold FOLDS[k % n] of dataset DATASETS[k // n]: a frozen robust encoder (phantom.fare MODEL) whose last
BLOCKS transformer blocks, final norm and projection are unfrozen, plus a linear head on the clip embedding (the
re-normalized mean of the normalized frame embeddings of FRAMES random frames, as phantom.pipelines.FareLP), warm
started from experiments/fare_probe.py's fold head. Each step: an l_inf PGD attack (PGD_STEPS sign steps, budget EPS
gray levels, on the canonical 512 x 512 frames, both classes, maximizing the loss), then
  loss = BCE(clean) + BCE(adversarial) + LAMBDA * mean ||phi(x) - phi_FARE(x)||^2
where phi_FARE(x) are the stored clean frame embeddings of the original robust encoder (experiments/fare_embed.py):
the preservation term keeps the robust features (FARE's own objective) while the detector learns to resist attacks.
Checkpoints every CKPT_EVERY steps (resumed on restart); progress line every PRINT_EVERY steps; AMP=1 (default) runs
the forward passes in fp16 autocast with a gradient scaler; the first steps print their data and compute time. Afterwards every clip
of the fold is embedded with the fine-tuned encoder (all frames), and a JSON document in the experiments/fare_probe.py
format (head weights, tau, attack set, scores) is written to $OUT, so the stage-4 harness attacks it end to end
(PIPE=fare_lp FARE_MODEL=MODEL FARE_PROBE=<this job> FARE_PROBE_SHARD=k FARE_FT=<checkpoint>).
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from phantom import clips, config, drift, fare
from phantom.io import private_tmp, read_manifest
from phantom.readout import threshold_at_fpr

VERSION = "1.15"


def interleaved_order(df, seed):
    rng = np.random.default_rng(seed)
    parts = [g.iloc[rng.permutation(len(g))].assign(_rank=np.arange(len(g))) for _, g in df.groupby("generator")]
    return pd.concat(parts).sort_values(["_rank", "generator"]).drop(columns="_rank")


def stored_embeddings(name):
    """clip_id -> stored clean frame embeddings [T, 768] (float16) of the original encoder."""
    d = os.path.join(config.data_dir(), "phantom", os.environ.get("EMB_DIR", "fare"))
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "emb_*.npz"))):
        z = np.load(f, allow_pickle=True)
        for cid, e in zip(z["clip_id"], z[name]):
            out[str(cid)] = e
    return out


class Clips:
    """Torch dataset: (frames float [F, 3, H, W] in [0, 1], stored embeddings [F, 768], label, frame idx)."""

    def __init__(self, rows, emb, frames, seed, consecutive=False):
        self.rows, self.emb, self.frames, self.seed = rows.reset_index(drop=True), emb, frames, seed
        self.consecutive = consecutive

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import torch
        r = self.rows.iloc[i]
        rng = np.random.default_rng(self.seed + i)
        if self.consecutive:                                       # the drift head needs neighbouring frames
            s0 = int(rng.integers(0, config.T - self.frames + 1))
            idx = np.arange(s0, s0 + self.frames)
        else:
            idx = np.sort(rng.choice(config.T, self.frames, replace=False))
        x = clips.to_tensor(clips.load_clip(r.path))[idx]
        return (x, torch.from_numpy(self.emb[r.clip_id][idx].astype(np.float32)), float(r.label),
                float(getattr(r, "gw", 1.0)))


def clip_logit(enc, head, x):
    """x [B, F, 3, H, W] -> (logits [B], normalized frame embeddings [B, F, 768]). A linear head scores the
    re-normalized mean embedding (experiments/fare_probe.py); a phantom.drift head scores the frame sequence."""
    b, f = x.shape[:2]
    e = fare.embed(enc, x.reshape(b * f, *x.shape[2:])).view(b, f, -1)
    if isinstance(head, torch_nn().Linear):
        m = e.mean(1)
        return head(m / m.norm(dim=-1, keepdim=True))[:, 0], e
    return head(e), e


def bern_kl(p, q, eps=1e-6):
    """KL(Bernoulli(p) || Bernoulli(q)), elementwise."""
    import torch
    p, q = p.clamp(eps, 1 - eps), q.clamp(eps, 1 - eps)
    return p * torch.log(p / q) + (1 - p) * torch.log((1 - p) / (1 - q))


def torch_nn():
    import torch.nn as nn
    return nn


def main() -> int:
    import torch
    out, task = os.environ["OUT"], int(os.environ.get("TASK_ID", "0"))
    name = os.environ.get("MODEL", "fare4")
    datasets = os.environ.get("DATASETS", "aigvd,gvb").split(",")
    folds = [int(f) for f in os.environ.get("FOLDS", "0").split(",")]
    ds, fold = datasets[task // len(folds)], folds[task % len(folds)]
    eps = float(os.environ.get("EPS", "4")) / 255.0
    blocks, frames = int(os.environ.get("BLOCKS", "4")), int(os.environ.get("FRAMES", "4"))
    batch, epochs = int(os.environ.get("BATCH", "8")), float(os.environ.get("EPOCHS", "2"))
    pgd_steps, lam = int(os.environ.get("PGD_STEPS", "2")), float(os.environ.get("LAMBDA", "1.0"))
    lr = float(os.environ.get("LR", "1e-5"))
    ckpt_every, print_every = int(os.environ.get("CKPT_EVERY", "200")), int(os.environ.get("PRINT_EVERY", "100"))
    tag = os.environ.get("TAG", f"{name}_e{int(round(eps * 255))}_b{blocks}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seed = int(os.environ.get("SEED", "0"))                     # SEED > 0: a seeded repeat (shuffle, init draws)
    if seed:
        torch.manual_seed(seed)
        np.random.seed(seed)
    ck = os.path.join(config.data_dir(), "phantom", "fare_daft", tag, ds, f"fold{fold}.pt")
    os.makedirs(os.path.dirname(ck), exist_ok=True)
    print(f"EXP=fare_daft version={VERSION} task={task} model={name} dataset={ds} fold={fold} eps={eps * 255:.0f} "
          f"blocks={blocks} frames={frames} batch={batch} epochs={epochs} pgd_steps={pgd_steps} lambda={lam} lr={lr} "
          f"device={dev} ckpt={ck}", flush=True)
    man = read_manifest()
    man = man[man.dataset == ds]
    emb = stored_embeddings(name)
    man = man[man.clip_id.isin(emb.keys())]
    probe = json.load(open(f"results/{os.environ.get('PROBE_JOB', f'fare_probe_{name}')}/sh_0000.json"))[
        "datasets"][ds]["folds"][str(fold)]
    enc = fare.load_openai(dev) if name == "openai" else fare.load(name, dev)   # openai: the non-robust twin
    if hasattr(enc, "blocks"):                                     # phantom.vit_oc (Delta-CLIP)
        tail = list(enc.blocks[-blocks:]) + [enc.ln_post]
        extra = [enc.proj]
    else:                                                          # transformers CLIP (FARE)
        layers = enc.vision_model.encoder.layers
        tail, extra = list(layers[-blocks:]) + [enc.vision_model.post_layernorm, enc.visual_projection], []
    train_params = []
    for mod in tail:
        for q in mod.parameters():
            q.requires_grad_(True)
            train_params.append(q)
    for q in extra:
        q.requires_grad_(True)
        train_params.append(q)
    trainable_names = {n for n, q in enc.named_parameters() if q.requires_grad}
    head_type = os.environ.get("HEAD", "linear")
    if head_type == "drift":
        head = drift.head(t=frames).to(dev)
        with torch.no_grad():                                      # warm start the appearance part from the probe
            head.app.weight.copy_(torch.tensor(probe["probe_w"], device=dev)[None])
            head.app.bias.fill_(probe["probe_b"])
    else:
        head = torch.nn.Linear(len(probe["probe_w"]), 1).to(dev)
        with torch.no_grad():
            head.weight.copy_(torch.tensor(probe["probe_w"], device=dev)[None])
            head.bias.fill_(probe["probe_b"])
    side = os.environ.get("ATTACK_SIDE", "both")               # gen: evasion-only (attack generated clips only)
    opt = torch.optim.AdamW([{"params": train_params, "lr": lr}, {"params": head.parameters(), "lr": 1e-3}],
                            weight_decay=1e-4)
    tr = man[man.fold != fold].copy()
    gw_mode = os.environ.get("GEN_WEIGHT", "none")
    if gw_mode == "auto":                       # up-weight generators whose clips sit closest to the threshold,
        allp = json.load(open(f"results/{os.environ.get('PROBE_JOB', f'fare_probe_{name}')}/sh_0000.json"))[
            "datasets"][ds]["folds"]                # the warm-start probe's out-of-fold scores (PROBE_JOB)
        rows = []                               # measured on the TRAINING folds only (their out-of-fold scores)
        for fk, fr in allp.items():
            if int(fk) == fold:
                continue
            sc = pd.DataFrame(fr["scores"]).assign(margin=lambda q: q.score - fr["tau"])
            rows.append(sc[sc.label == 1][["clip_id", "margin"]])
        mg = pd.concat(rows).merge(man[["clip_id", "generator"]], on="clip_id")
        med = mg.groupby("generator").margin.median()
        gw = (mg.margin.median() / med.clip(lower=1e-3)).clip(1.0, 3.0)
        tr["gw"] = np.where(tr.label == 1, tr.generator.map(gw).fillna(1.0), 1.0)
        print("progress generator_weights " + " ".join(f"{k}={v:.2f}" for k, v in gw.sort_values().items()), flush=True)
    else:
        tr["gw"] = 1.0
    loader = torch.utils.data.DataLoader(Clips(tr, emb, frames, seed=fold * 100000 + seed * 7919, consecutive=head_type == "drift"),
                                         batch_size=batch, shuffle=True,
                                         num_workers=int(os.environ.get("WORKERS", "6")), drop_last=True,
                                         persistent_workers=True)
    total = int(epochs * len(loader))
    step = 0
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev)
        enc.load_state_dict(st["enc"], strict=False), head.load_state_dict(st["head"]), opt.load_state_dict(st["opt"])
        step = st["step"]
        print(f"progress resumed step={step}/{total}", flush=True)
    amp = dev == "cuda" and os.environ.get("AMP", "1") == "1"            # fp16 autocast (V100 tensor cores)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema_decay = float(os.environ.get("EMA", "0"))          # > 0: exponential moving average of the trained weights
    ema_src = train_params + list(head.parameters())         # (robust-overfitting remedy); the final model is the EMA
    ema = None
    if ema_decay > 0:
        st_e = torch.load(ck, map_location=dev).get("ema") if os.path.exists(ck) else None
        ema = [t.to(dev) for t in st_e] if st_e else [q.detach().clone() for q in ema_src]
    eps_mix = [float(e) / 255.0 for e in os.environ["EPS_MIX"].split(",")] if os.environ.get("EPS_MIX") else None
    mix_rng = np.random.default_rng(fold + 17)                # EPS_MIX: training budget drawn per step from the list
    pos = float(tr.label.mean())
    pw = torch.tensor((1 - pos) / max(pos, 1e-6), device=dev)
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")
    t0, run = time.time(), {"clean": 0.0, "adv": 0.0, "pres": 0.0, "n": 0}

    def save():
        trainable = {k: v for k, v in enc.state_dict().items() if k in trainable_names}
        tmp = ck + ".part"
        torch.save({"enc": trainable, "head": head.state_dict(), "opt": opt.state_dict(), "step": step,
                    "blocks": blocks, "model": name, "ema": [t.cpu() for t in ema] if ema else None}, tmp)
        os.replace(tmp, ck)

    loss_mode = os.environ.get("LOSS", "bce")
    use_margin = loss_mode == "margin" or os.environ.get("MARGIN") == "1"   # MARGIN=1: the margin term on any loss
    tau_q = float(os.environ.get("TAU_Q", "0.95"))                             # operating quantile of real scores (0.96: a 4% plug-in share)
    margin_form = os.environ.get("MARGIN_FORM", "softplus")                  # softplus | ramp (clipped, consistent)
    m_budget = float(os.environ.get("MARGIN_BUDGET", "0"))                   # > 0: margin at this budget (gray levels)
    tau_track = os.environ.get("TAU_TRACK", "0") == "1"                     # online threshold between re-anchors
    tau_eta = float(os.environ.get("TAU_ETA", "0.2"))
    tau_queue_n = int(os.environ.get("TAU_QUEUE", "0"))
    tau_ema = os.environ.get("TAU_EMA", "0") == "1"                        # threshold of the averaged weights                     # > 0: tau from a queue of real embeddings
    ratio_temp = float(os.environ.get("RATIO_TEMP", "0.25"))
    real_queue = []
    clean_w = float(os.environ.get("CLEAN_W", "1.0"))                         # weight of the clean BCE (bce/margin)
    mu = float(os.environ.get("MU", "0"))
    trades_beta = float(os.environ.get("TRADES_BETA", "6.0"))
    kappa, beta = float(os.environ.get("KAPPA", "0.15")), float(os.environ.get("BETA", "1.0"))
    margin_real = os.environ.get("MARGIN_REAL") == "1"                       # 1.15: margin also on attacked real clips
    beta_real = float(os.environ.get("BETA_REAL", str(beta)))
    tau_every = int(os.environ.get("TAU_EVERY", "100"))
    real_rows = tr[tr.label == 0]
    tau_ds = Clips(real_rows.sample(min(256, len(real_rows)), random_state=fold), emb, frames, seed=7,
                   consecutive=head_type == "drift")

    tau_cache = ([(tau_ds[i][0] * 255).round().to(torch.uint8) for i in range(len(tau_ds))]
                 if use_margin else [])                  # decoded once, kept as 8-bit frames

    def estimate_tau():
        """95th percentile of the current scores of 256 real training clips (the operating threshold); with TAU_EMA,
        of the averaged weights' scores (swapped in for the estimate, then restored)."""
        enc.eval()
        sc = []
        swap = tau_ema and ema is not None
        with torch.no_grad():
            if swap:
                live = [q.detach().clone() for q in ema_src]
                for q, e_ in zip(ema_src, ema):
                    q.copy_(e_)
            for j in range(0, len(tau_cache), 16):
                xb = torch.stack(tau_cache[j:j + 16]).to(dev).float() / 255
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    sc.append(clip_logit(enc, head, xb)[0].float())
            if swap:
                for q, l_ in zip(ema_src, live):
                    q.copy_(l_)
        return float(torch.quantile(torch.cat(sc), tau_q))

    tau_hat = estimate_tau() if use_margin else 0.0
    t_data = time.time()
    while step < total:
        for x, e_ref, y, gwt in loader:
            if step >= total:
                break
            t_load = time.time() - t_data
            t_c = time.time()
            x, e_ref, y, gwt = x.to(dev), e_ref.to(dev), y.to(dev).float(), gwt.to(dev).float()  # labels collate as float64
            w = torch.where(y > 0, pw, torch.ones_like(y)) * gwt
            enc.eval()
            gmask = (y > 0).float().view(-1, 1, 1, 1, 1) if side == "gen" else torch.ones_like(y).view(-1, 1, 1, 1, 1)
            eps_t = float(mix_rng.choice(eps_mix)) if eps_mix else eps
            d = (torch.rand_like(x) * 2 - 1) * eps_t * gmask
            if loss_mode in ("trades", "mart"):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    p_clean = torch.sigmoid(clip_logit(enc, head, x)[0].float())
            for _ in range(pgd_steps):
                d.requires_grad_(True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    lg, _ = clip_logit(enc, head, (x + d).clamp(0, 1))
                if loss_mode in ("trades", "mart"):
                    obj = bern_kl(p_clean, torch.sigmoid(lg.float())).sum()
                else:
                    obj = (w * bce(lg.float(), y)).sum()
                g, = torch.autograd.grad(obj, d)
                with torch.no_grad():
                    d = (d + eps_t / 2 * g.sign()).clamp(-eps_t, eps_t) * gmask
            xa = (x + d.detach()).clamp(0, 1)
            if mu > 0:                                                # encoder robustness (FARE's objective on our
                de = (torch.rand_like(x) * 2 - 1) * eps               # frames): the perturbation that moves the
                for _ in range(pgd_steps):                            # embedding furthest from the original robust
                    de.requires_grad_(True)                           # one
                    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                        _, ee = clip_logit(enc, head, (x + de).clamp(0, 1))
                    g, = torch.autograd.grad(((ee.float() - e_ref) ** 2).sum(), de)
                    with torch.no_grad():
                        de = (de + eps / 2 * g.sign()).clamp(-eps, eps)
                xe = (x + de.detach()).clamp(0, 1)
            enc.train()
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                lc, ec = clip_logit(enc, head, x)
                la, _ = clip_logit(enc, head, xa)
            lc, la, ec = lc.float(), la.float(), ec.float()
            pres = ((ec - e_ref) ** 2).sum(-1).mean()
            if side == "gen":                                        # adversarial term on the generated clips only
                adv = (w * bce(la, y) * (y > 0)).sum() / (y > 0).sum().clamp_min(1)
            else:
                adv = (w * bce(la, y)).mean()
            if loss_mode == "madry":                                 # Madry et al.: attacked examples only
                loss = (w * bce(la, y)).mean() + lam * pres
            elif loss_mode == "trades":                              # Zhang et al.: clean + beta KL(clean || adv)
                kl = bern_kl(torch.sigmoid(lc), torch.sigmoid(la))
                loss = (w * bce(lc, y)).mean() + trades_beta * kl.mean() + lam * pres
            elif loss_mode == "mart":                                # Wang et al.: boosted adv loss + KL weighted by
                kl = bern_kl(torch.sigmoid(lc), torch.sigmoid(la))   # (1 - clean prob of the true class)
                p_true = torch.where(y > 0, torch.sigmoid(lc), 1 - torch.sigmoid(lc))
                loss = (w * bce(la, y)).mean() + trades_beta * (kl * (1 - p_true)).mean() + lam * pres
            else:
                loss = clean_w * (w * bce(lc, y)).mean() + adv + lam * pres
            if mu > 0:
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    _, ee = clip_logit(enc, head, xe)
                loss = loss + mu * ((ee.float() - e_ref) ** 2).sum(-1).mean()
            if use_margin and tau_queue_n > 0 and head_type == "linear" and (y == 0).any():
                with torch.no_grad():                         # tau of the CURRENT head on recent real embeddings
                    pm = ec[y == 0].mean(1)
                    real_queue.extend(list((pm / pm.norm(dim=-1, keepdim=True)).detach()))
                    del real_queue[:-tau_queue_n]
                    if len(real_queue) >= min(128, tau_queue_n):
                        qs = head(torch.stack(real_queue).to(head.weight.dtype))[:, 0].float()
                        tau_hat = float(torch.quantile(qs, tau_q))
            if use_margin and tau_track and (y == 0).any():  # online quantile: P(real > tau) -> 1 - TAU_Q
                above = (lc[y == 0].detach() > tau_hat).float().mean().item()
                tau_hat += tau_eta * (above - (1 - tau_q))
            if use_margin and (y > 0).any():          # certified-radius margin at the operating point
                sens = head.weight.norm() if head_type == "linear" else head.sensitivity()
                s_m = la[y > 0]
                if m_budget > 0:                      # margin at budget B, extrapolated from this clip's displacement
                    s_m = lc[y > 0] - (m_budget / (eps * 255)) * (lc[y > 0] - la[y > 0])
                rad = (s_m - tau_hat) / sens.clamp_min(1e-6)
                if margin_form == "ratio":                          # scale-free break-budget gap (see header)
                    T = (m_budget or 8.0) / (eps * 255)
                    s_c, s_a = lc[y > 0], la[y > 0]
                    dsp = (s_c - s_a).clamp_min(0.0)
                    u = ((s_c - tau_hat) - T * dsp) / ((s_c - tau_hat).abs() + T * dsp + 1e-3)
                    pen = torch.nn.functional.softplus(-u / ratio_temp)
                elif margin_form == "ramp":                           # clipped margin loss: adversarially consistent
                    pen = (1 - rad / kappa).clamp(0, 1)              # (Frank & Niles-Weed, NeurIPS 2023, Thm 4)
                else:
                    pen = torch.nn.functional.softplus((kappa - rad) / kappa)
                loss = loss + beta * (w[y > 0] * pen).mean()
            if use_margin and margin_real and (y == 0).any():   # two-sided: attacked REAL clips kept below tau_hat
                sens_r = head.weight.norm() if head_type == "linear" else head.sensitivity()
                rad_r = (tau_hat - la[y == 0]) / sens_r.clamp_min(1e-6)
                loss = loss + beta_real * torch.nn.functional.softplus((kappa - rad_r) / kappa).mean()
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                with torch.no_grad():
                    for e_, q_ in zip(ema, ema_src):
                        e_.mul_(ema_decay).add_(q_.detach(), alpha=1 - ema_decay)
            step += 1
            if use_margin and step % tau_every == 0:
                fresh = estimate_tau()
                if step % print_every == 0 or step <= 5 * tau_every:
                    print(f"progress tau_refresh step={step} held={tau_hat:.3f} fresh={fresh:.3f} "
                          f"drift={fresh - tau_hat:+.3f}", flush=True)
                tau_hat = fresh
                enc.train()
            if step <= 5 or step == 20:
                torch.cuda.synchronize() if dev == "cuda" else None
                print(f"timing step={step} load_s={t_load:.2f} compute_s={time.time() - t_c:.2f}", flush=True)
            t_data = time.time()
            run["clean"] += float((w * bce(lc, y)).mean().detach())
            run["adv"] += float(adv.detach())
            run["pres"] += float(pres.detach())
            run["n"] += 1
            if step % print_every == 0:
                n = run["n"]
                print(f"progress step={step}/{total} pct={100 * step / total:.0f} tau_hat={tau_hat:.3f} "
                      f"clean_loss={run['clean'] / n:.4f} "
                      f"adv_loss={run['adv'] / n:.4f} pres={run['pres'] / n:.4f} elapsed_s={time.time() - t0:.0f}",
                      flush=True)
                run = {"clean": 0.0, "adv": 0.0, "pres": 0.0, "n": 0}
            if step % ckpt_every == 0:
                save()
    if ema is not None:                                        # the deployed model is the EMA of the weights
        with torch.no_grad():
            for e_, q_ in zip(ema, ema_src):
                q_.copy_(e_)
    save()
    # embed every clip of the fold with the fine-tuned encoder (all frames) and score it with the fine-tuned head
    enc.eval()
    te = man[man.fold == fold].merge(read_manifest()[["dataset", "clip_id"]],
                                     on=["dataset", "clip_id"])
    scores = []
    with torch.no_grad():
        for r in te.itertuples(index=False):
            x = clips.to_tensor(clips.load_clip(r.path)).to(dev)[None]
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                scores.append(float(clip_logit(enc, head, x)[0][0].float()))
    te = te.assign(score=scores)
    y, s = te.label.to_numpy(), te.score.to_numpy()
    tau = float(threshold_at_fpr(s[y == 0], config.FPR))
    flagged = interleaved_order(te[(te.label == 1) & (te.score >= tau)], seed=fold).head(config.N_ATTACK)
    r = {"readout": {"median": [0.0], "w": [1.0], "b": 0.0}, "tau": tau,
         "tau_strict": float(threshold_at_fpr(s[y == 0], config.FPR_STRICT)), "auc": float(roc_auc_score(y, s)),
         "tpr": float(np.mean(s[y == 1] >= tau)), "head_type": head_type, "ft_checkpoint": ck,
         "probe_w": (head.weight if head_type == "linear" else head.app.weight)[0].detach().cpu().double().tolist(),
         "probe_b": float((head.bias if head_type == "linear" else head.app.bias)[0]), "attack_set": flagged.clip_id.tolist(),
         "attack_scores": flagged.score.astype(float).tolist(),
         "scores": {"clip_id": te.clip_id.tolist(), "score": te.score.astype(float).tolist(),
                    "label": te.label.astype(int).tolist()}}
    if head_type == "drift":
        head.t = config.T                                          # the bound at test time covers all frames
        r["bound"] = {str(rr): head.bound(rr) for rr in (0.03, 0.06, 0.115, 0.2)}
        r["cert_tpr"] = {k: float(np.mean(s[y == 1] - v >= tau)) for k, v in r["bound"].items()}
    doc = {"pipe": "fare_lp", "model": name, "tag": tag, "version": VERSION, "datasets": {ds: {"folds": {str(fold): r}}}}
    tmp = private_tmp(out)
    with open(tmp, "w") as f:
        json.dump(doc, f)
    os.replace(tmp, out)
    print(f"RESULT tag={tag} dataset={ds} fold={fold} auc={r['auc']:.4f} tpr={r['tpr']:.4f} "
          f"attack_set={len(r['attack_set'])} seconds={time.time() - t0:.0f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
