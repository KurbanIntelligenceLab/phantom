#!/usr/bin/env python3
"""Experiment harness, X7: train the learned codec-stage surrogates S1 / S2 (phantom.surrogates).

Task k -> (dataset, fold) = k // 5, k % 5 over the sorted datasets. For surrogate KIND (env, s1|s2)
and each training-set size in SIZES (env, default 1000,5000,20000), trains on clips of the OTHER
folds (the 128^2 cache of pr_cache, $DATA_DIR/phantom/cache128) to regress Codec-MV's realized
13 statistics (results/pr_feat_codec_mv), z-scored with the training mean and standard deviation
(missing statistics are masked out of the loss). A fixed set of VAL clips of the training folds,
disjoint from every training subset, selects the best epoch. Saves
$DATA_DIR/phantom/surrogates/<kind>/<dataset>/fold<k>_n<size>.pt ({model, mean, std, ...}) and one
CSV row per size to $OUT (validation MSE and R^2 per statistic).
"""
from __future__ import annotations

import csv
import glob
import math
import os
import sys
import time

import numpy as np
import pandas as pd

from phantom import config, temporalspec
from phantom.io import private_tmp
from phantom.surrogates import NETS, learned_path

VERSION = "1.0"
VAL = 500
STEPS = 3000
BATCH = 32


def load_cache(dataset: str):
    """Only this dataset's cache files (sh_<k>_<dataset>.npz); older mixed shards (sh_<k>.npz) are
    read and filtered. Each file is read once, into memory."""
    frames, ids = [], []
    for path in sorted(glob.glob(os.path.join(config.data_dir(), "phantom", "cache128", "sh_*.npz"))):
        tag = os.path.basename(path)[:-4].split("_")
        if ".part." in path or (len(tag) == 3 and tag[2] != dataset):
            continue
        with np.load(path) as z:
            keep = z["dataset"] == dataset
            frames.append(z["frames"][keep])
            ids += list(z["clip_id"][keep])
    return np.concatenate(frames), {cid: i for i, cid in enumerate(ids)}


def main() -> int:
    import torch
    out, kind = os.environ["OUT"], os.environ.get("KIND", "s1")
    sizes = [int(s) for s in os.environ.get("SIZES", "1000,5000,20000").split(",")]
    task = int(os.environ["TASK_ID"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folds = pd.read_csv("manifests/pr_folds.csv")
    datasets = sorted(folds.dataset.unique())
    ds, fold = datasets[task // config.N_FOLDS], task % config.N_FOLDS
    feats = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("results/pr_feat_codec_mv/sh_*.csv"))])
    cols = list(temporalspec.FEATURE_NAMES)
    df = folds[(folds.dataset == ds) & (folds.fold != fold)].merge(feats, on=["dataset", "clip_id"])
    df = df[df.valid == 1]
    frames, index = load_cache(ds)
    df = df[df.clip_id.isin(index)].sample(frac=1.0, random_state=fold).reset_index(drop=True)
    val, pool = df.iloc[:VAL], df.iloc[VAL:]
    print(f"EXP=pr_surrogate_train version={VERSION} kind={kind} dataset={ds} fold={fold} "
          f"pool={len(pool)} val={len(val)} sizes={sizes} device={device}", flush=True)

    def batch_x(ids):
        x = torch.from_numpy(frames[[index[c] for c in ids]]).to(device)          # [B, T, H, W, 3] u8
        return x.permute(0, 1, 4, 2, 3).float().div_(255)

    rows = []
    for n in sizes:
        tr = pool.iloc[:min(n, len(pool))]
        y_tr = tr[cols].to_numpy(float)
        mean, std = np.nanmean(y_tr, 0), np.nanstd(y_tr, 0) + 1e-8
        z = lambda y: torch.from_numpy((y - mean) / std).to(device)
        y_tr_z, y_val_z = z(y_tr), z(val[cols].to_numpy(float))
        torch.manual_seed(fold)
        net = NETS[kind]().to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        epochs = int(min(60, max(5, math.ceil(STEPS * BATCH / len(tr)))))
        best, t0 = (math.inf, None, -1), time.time()
        for epoch in range(epochs):
            net.train()
            perm = np.random.default_rng(epoch).permutation(len(tr))
            for j in range(0, len(tr), BATCH):
                b = perm[j:j + BATCH]
                target = y_tr_z[b]
                mask = torch.isfinite(target)
                pred = net(batch_x(tr.clip_id.iloc[b])).double()
                loss = ((pred - torch.nan_to_num(target)) ** 2 * mask).sum() / mask.sum().clamp(min=1)
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                pv = torch.cat([net(batch_x(val.clip_id.iloc[j:j + 64])).double() for j in range(0, len(val), 64)])
            mask = torch.isfinite(y_val_z)
            mse = float((((pv - torch.nan_to_num(y_val_z)) ** 2) * mask).sum() / mask.sum())
            if mse < best[0]:
                best = (mse, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, epoch, pv.cpu())
            print(f"progress kind={kind} n={len(tr)} epoch={epoch + 1}/{epochs} val_mse={mse:.4f} "
                  f"best={best[0]:.4f} elapsed_s={time.time() - t0:.0f}", flush=True)
        yv, pv = y_val_z.cpu().numpy(), best[3].numpy()
        r2 = [float(1 - np.nansum((yv[:, j] - pv[:, j]) ** 2) / np.nansum((yv[:, j] - np.nanmean(yv[:, j])) ** 2))
              for j in range(len(cols))]
        path = learned_path(kind, ds, fold, n)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = private_tmp(path)
        torch.save({"model": best[1], "mean": torch.as_tensor(mean), "std": torch.as_tensor(std),
                    "n": len(tr), "best_epoch": best[2],
                    "val_mse": best[0], "r2": r2, "version": VERSION}, tmp)
        os.replace(tmp, path)
        rows.append({"kind": kind, "dataset": ds, "fold": fold, "n": len(tr), "epochs": epochs,
                     "best_epoch": best[2], "val_mse": best[0], "r2_mean": float(np.mean(r2)),
                     **{f"r2_{c}": v for c, v in zip(cols, r2)}})
        print(f"RESULT exp=pr_surrogate_train kind={kind} dataset={ds} fold={fold} n={len(tr)} "
              f"val_mse={best[0]:.4f} r2_mean={np.mean(r2):.3f}", flush=True)
    tmp = private_tmp(out)
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
