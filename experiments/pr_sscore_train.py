#!/usr/bin/env python3
"""Experiment harness, review 8b.1 (E4): train the learned end-to-end surrogate of MV-CNN (pixels -> logit).

Task k trains the surrogate for dataset ("aigvd", "gvb")[k] on the realized versions written by
pr_sscore_data (results/pr_sscore_data/sscore_*.npz; clips of folds 1-4, never the attacked fold
0). Pixels are regenerated with phantom.surrogate_data.perturb from (clip, kind, level, seed); clean
clips are read once into memory. A seeded 10% of clips is held out. Each step is one clip's group of
versions; the loss is the MSE of the standardized logit plus LAMBDA (env, default 5) times the MSE of
each version's change relative to the clip's clean version, the local slope a gradient attack follows.
Keeps the epoch with the best held-out within-clip change correlation; saves
$DATA_DIR/phantom/surrogates/sscore/<dataset>/fold0.pt ({model, mean, std, val}); one CSV row per epoch
to $OUT.
"""
from __future__ import annotations

import csv
import glob
import os
import sys
import time

import numpy as np
import pandas as pd

from phantom import clips
from phantom.io import private_tmp
from phantom.surrogate_data import perturb
from phantom.surrogates import sscore_net, sscore_path

VERSION = "1.1"
COLUMNS = ["dataset", "epoch", "train_loss", "val_corr", "val_delta_corr", "seconds"]


def main() -> int:
    import torch
    out, task = os.environ["OUT"], int(os.environ.get("TASK_ID", "0"))
    ds = ("aigvd", "gvb")[task]
    epochs, lam = int(os.environ.get("EPOCHS", "25")), float(os.environ.get("LAMBDA", "5"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    name = os.environ.get("PIPE", "mv_cnn")
    data_job = os.environ.get("DATA_JOB", "pr_sscore_data")
    for f in sorted(glob.glob(f"results/{data_job}/sscore_*.npz")):
        z = np.load(f)
        for i in range(len(z["logit"])):
            rows.append((str(z["clip_id"][i]), str(z["kind"][i]), int(z["level"][i]), int(z["seed"][i]),
                         float(z["logit"][i])))
    d = pd.DataFrame(rows, columns=["clip_id", "kind", "level", "seed", "logit"])
    meta = pd.read_csv("manifests/pr_folds.csv")
    meta = meta[meta.dataset == ds].set_index("clip_id")
    d = d[d.clip_id.isin(meta.index)]
    ids = np.array(sorted(d.clip_id.unique()))
    rng = np.random.default_rng(0)
    val_ids = set(rng.choice(ids, size=max(1, len(ids) // 10), replace=False))
    print(f"EXP=sscore_train version={VERSION} pipe={name} data={data_job} dataset={ds} clips={len(ids)} val={len(val_ids)} "
          f"rows={len(d)} epochs={epochs} lambda={lam} device={dev}", flush=True)
    t0 = time.time()
    x0 = {c: clips.load_clip(meta.loc[c].path) for c in ids}         # read each clip once
    print(f"loaded {len(x0)} clips in {time.time() - t0:.0f}s", flush=True)
    train = d[~d.clip_id.isin(val_ids)]
    mean, std = float(train.logit.mean()), float(train.logit.std() + 1e-8)
    groups = {c: g.reset_index(drop=True) for c, g in d.groupby("clip_id")}
    net = sscore_net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    train_ids = [c for c in ids if c not in val_ids]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(train_ids))

    def batch(c):
        g = groups[c]
        xs = np.stack([perturb(x0[c], k, lv, sd) for k, lv, sd in zip(g.kind, g.level, g.seed)])
        x = torch.from_numpy(xs).to(dev).permute(0, 1, 4, 2, 3).float() / 255.0       # [V, T, 3, H, W]
        y = torch.tensor(((g.logit - mean) / std).to_numpy(), dtype=torch.float32, device=dev)
        clean = int(np.flatnonzero(g.kind.to_numpy() == "clean")[0])
        return x, y, clean

    best, log = -np.inf, []
    path = sscore_path(ds, 0, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for ep in range(epochs):
        net.train(); t1 = time.time(); losses = []
        for c in rng.permutation(train_ids):
            x, y, clean = batch(c)
            p = net(x)[:, 0]
            loss = ((p - y) ** 2).mean() + lam * (((p - p[clean]) - (y - y[clean])) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            losses.append(float(loss))
        net.eval(); P, Y, DP, DY = [], [], [], []
        with torch.no_grad():
            for c in sorted(val_ids):
                x, y, clean = batch(c)
                p = net(x)[:, 0]
                P += p.tolist(); Y += y.tolist()
                DP += (p - p[clean]).tolist(); DY += (y - y[clean]).tolist()
        corr = float(np.corrcoef(P, Y)[0, 1]); dcorr = float(np.corrcoef(DP, DY)[0, 1])
        rec = {"dataset": ds, "epoch": ep, "train_loss": float(np.mean(losses)), "val_corr": corr,
               "val_delta_corr": dcorr, "seconds": round(time.time() - t1, 1)}
        log.append(rec)
        print(f"progress epoch {ep + 1}/{epochs} loss={rec['train_loss']:.4f} val_corr={corr:.3f} "
              f"val_delta_corr={dcorr:.3f} best={max(best, dcorr):.3f}", flush=True)
        if dcorr > best:
            best = dcorr
            tmp = private_tmp(path, ".pt")
            torch.save({"model": net.state_dict(), "mean": mean, "std": std, "val": rec}, tmp)
            os.replace(tmp, path)
    print(f"RESULT exp=pr_sscore_train dataset={ds} best_val_delta_corr={best:.4f} "
          f"final_val_corr={log[-1]['val_corr']:.4f} model={path}", flush=True)
    tmp = private_tmp(out)
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(log)
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
