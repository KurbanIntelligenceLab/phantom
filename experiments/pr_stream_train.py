#!/usr/bin/env python3
"""Experiment harness, STREAM stage 2: train STREAM (env MODEL=stream) or its motion-vector model
(MODEL=stream_mv) per dataset and fold with the release's recipe, and score the held-out fold.

Task k -> (dataset, fold) = (("aigvd", "gvb")[k // 5], k % 5). Training clips are the valid clips of
the other folds (packs of pr_stream_rep), minus a seeded 10% validation split; the model with the
best validation AUC is kept. The recipe is train.py's: Adam (eps 1e-3, weight decay 1e-4, none on
biases), lr 1e-3 with its per-layer multipliers (stream.param_groups), batch 40 with drop_last,
ImageNet-initialized ResNet-18 encoders, 8 segments, its sampling (each item replaced by a random
clip with probability 0.5) and augmentation (multi-scale crop, horizontal flip), and the step
schedule's constant first phase (EPOCHS, default 30, ends long before its first step at epoch 200).
A checkpoint after every epoch makes a walltime kill resumable. Writes the model to
$DATA_DIR/phantom/stream/<MODEL>/<dataset>/fold<k>.pt (+ .json log) and the held-out clips' logit
margins to $OUT (dataset, clip_id, valid, error, <MODEL>_0), the feature-table schema of
pr_features.py, so pr_readouts.py runs unchanged with PIPE=<MODEL>.
"""
from __future__ import annotations

import csv
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd

from phantom import config, stream
from phantom.io import job_dir, model_tag, private_tmp
from phantom.readout import auc

VERSION = "1.0"          # recipe unchanged by the loader fix: keeps checkpoints resumable
# The attacker's replica (USENIX plan E1, 2026-11-03): env SEED_OFFSET shifts every seed and env MODEL_TAG names the
# weights fold<k><tag>.pt, so a replica trains on the same folds with other seeds next to the detector itself.
SEED_OFFSET = int(os.environ.get("SEED_OFFSET", "0"))
BATCH, LR, VAL_FRAC = 40, 1e-3, 0.1


def load(ds: str, folds, keys):
    """Stacked representations of the valid clips of `folds` (the packs of pr_stream_rep), filled
    into arrays allocated once (concatenating would hold the training set twice)."""
    rows = pd.concat([pd.read_csv(p) for p in sorted(
        os.path.join(job_dir("pr_stream_rep"), f) for f in os.listdir(job_dir("pr_stream_rep"))
        if f.startswith("sh_") and f.endswith(".csv"))], ignore_index=True)
    rows = rows[(rows.dataset == ds) & rows.fold.isin(folds)]
    d = os.path.join(config.data_dir(), "phantom", "stream", "rep")
    packs = sorted(rows.pack.unique())
    n = int(rows.valid.sum())
    arrays, ids, labels, frames, at = None, [], [], None, 0
    for pack in packs:
        with np.load(os.path.join(d, f"{pack}.npz")) as z:
            k = len(z["clip_id"])
            if arrays is None:
                frames = z["frames"]
                arrays = {key: np.empty((n,) + z[key].shape[1:], np.uint8) for key in keys}
            for key in keys:
                arrays[key][at:at + k] = z[key]
            ids += list(z["clip_id"])
            labels += list(z["label"])
            at += k
        print(f"progress loaded pack={pack} clips={at}/{n}", flush=True)
    if at != n:
        raise RuntimeError(f"packs hold {at} clips, the shard tables {n}")
    invalid = rows[rows.valid == 0]
    return arrays, np.array(ids), np.array(labels, np.int64), frames, invalid


class Items:
    """train.py's CoviarDataSet for representation "stream" over in-memory representations."""

    def __init__(self, arrays, labels, frames, idx, train, keys):
        self.a, self.y, self.idx, self.train, self.keys = arrays, labels, idx, train, keys
        self.pos = {int(f): i for i, f in enumerate(frames)}
        self.rng = random.Random()

    def __len__(self):
        return len(self.idx)

    def rep(self, i):
        r = {"frames": np.array(sorted(self.pos)), "n": config.T}
        for k in self.keys:
            r[k] = (np.repeat(self.a[k][i][None], len(self.pos), 0) if k == "iframe" else self.a[k][i])
        return r

    def __getitem__(self, j):
        import torch
        if self.train:
            if self.rng.random() < 0.5:
                j = self.rng.randrange(len(self.idx))
            x = stream.train_sample(self.rep(self.idx[j]), self.rng, n=config.T, keys=self.keys)
        else:
            x = stream.test_sample(self.rep(self.idx[j]), keys=self.keys)
        return x, torch.tensor(self.y[self.idx[j]])


def seed_worker(wid):
    import torch
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = random.Random(torch.initial_seed() % 2 ** 32)


def margins(model, loader, device):
    import torch
    model.eval()
    out, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model({k: v.to(device, non_blocking=True) for k, v in x.items()})
            out.append((logits[:, 1] - logits[:, 0]).float().cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(out), np.concatenate(ys)


def main() -> int:
    import torch
    out, task = os.environ["OUT"], int(os.environ.get("TASK_ID", "0"))
    kind = os.environ.get("MODEL", "stream")
    keys = stream.KEYS[kind]
    epochs = int(os.environ.get("EPOCHS", "30"))
    workers = int(os.environ.get("WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    ds, fold = ("aigvd", "gvb")[task // config.N_FOLDS], task % config.N_FOLDS
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"EXP=pr_stream_train version={VERSION} model={kind} dataset={ds} fold={fold} epochs={epochs} "
          f"batch={BATCH} lr={LR} segments={stream.SEGMENTS} device={device} workers={workers}", flush=True)
    t0 = time.time()
    arrays, ids, labels, frames, _ = load(ds, [f for f in range(config.N_FOLDS) if f != fold], keys)
    rs = np.random.default_rng(fold + SEED_OFFSET)
    perm = rs.permutation(len(ids))
    n_val = max(1, int(VAL_FRAC * len(ids)))
    va, tr = perm[:n_val], perm[n_val:]
    print(f"loaded n_train={len(tr)} n_val={len(va)} pos_frac={labels[tr].mean():.3f} "
          f"elapsed_s={time.time() - t0:.0f}", flush=True)

    torch.manual_seed(fold + SEED_OFFSET)
    dl = dict(num_workers=workers, pin_memory=True, worker_init_fn=seed_worker, persistent_workers=workers > 0)
    train_loader = torch.utils.data.DataLoader(Items(arrays, labels, frames, tr, True, keys), batch_size=BATCH,
                                               shuffle=True, drop_last=(kind == "stream"), **dl)
    val_loader = torch.utils.data.DataLoader(Items(arrays, labels, frames, va, False, keys), batch_size=BATCH,
                                             shuffle=False, **dl)
    model = stream.net(kind, pretrained=True).to(device)
    opt = torch.optim.Adam(stream.param_groups(model, kind, LR), eps=1e-3)
    crit = torch.nn.CrossEntropyLoss()

    d = os.path.join(config.data_dir(), "phantom", "stream", kind, ds)
    os.makedirs(d, exist_ok=True)
    ckpt = os.path.join(d, f"fold{fold}{model_tag()}.ckpt")
    start, best, log = 0, {"auc": -1.0, "epoch": -1, "state": None}, []
    if os.path.exists(ckpt):
        c = torch.load(ckpt, map_location="cpu", weights_only=False)
        if c.get("version") == VERSION and c.get("epochs") == epochs:
            model.load_state_dict(c["model"])
            opt.load_state_dict(c["opt"])
            start, best, log = c["epoch"], c["best"], c["log"]
            print(f"resumed epoch={start} best_val_auc={best['auc']:.4f}", flush=True)
    for epoch in range(start, epochs):
        model.train()
        te, loss_sum, n = time.time(), 0.0, 0
        for x, y in train_loader:
            x = {k: v.to(device, non_blocking=True) for k, v in x.items()}
            y = y.to(device, non_blocking=True)
            loss = crit(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum, n = loss_sum + float(loss) * len(y), n + len(y)
        s, yv = margins(model, val_loader, device)
        a = auc(s, yv)
        log.append({"epoch": epoch, "train_loss": loss_sum / max(n, 1), "val_auc": a})
        if a > best["auc"]:
            best = {"auc": a, "epoch": epoch, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        tmp = private_tmp(ckpt)
        torch.save({"version": VERSION, "epochs": epochs, "epoch": epoch + 1, "model": model.state_dict(),
                    "opt": opt.state_dict(), "best": best, "log": log}, tmp)
        os.replace(tmp, ckpt)
        print(f"progress epoch={epoch + 1}/{epochs} train_loss={loss_sum / max(n, 1):.4f} val_auc={a:.4f} "
              f"best_val_auc={best['auc']:.4f} epoch_s={time.time() - te:.0f}", flush=True)

    model.load_state_dict(best["state"])
    path = os.path.join(d, f"fold{fold}{model_tag()}.pt")
    tmp = private_tmp(path)
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, path)
    with open(os.path.join(d, f"fold{fold}{model_tag()}.json"), "w") as f:
        json.dump({"version": VERSION, "n_train": int(len(tr)), "n_val": int(len(va)), "best_val_auc": best["auc"],
                   "best_epoch": best["epoch"], "epochs": log}, f)

    del arrays, train_loader, val_loader
    arrays, ids_te, labels_te, frames_te, invalid = load(ds, [fold], keys)
    test_loader = torch.utils.data.DataLoader(Items(arrays, labels_te, frames_te, np.arange(len(ids_te)), False, keys),
                                              batch_size=BATCH, shuffle=False, num_workers=workers, pin_memory=True)
    s, yt = margins(model, test_loader, device)
    tmp = private_tmp(out)
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "clip_id", "valid", "error", f"{kind}_0"])
        for cid, v in zip(ids_te, s):
            w.writerow([ds, cid, 1, "", f"{v:.9g}"])
        for row in invalid.itertuples(index=False):
            w.writerow([ds, row.clip_id, 0, row.error, ""])
    os.replace(tmp, out)
    print(f"RESULT exp=pr_stream_train model={kind} dataset={ds} fold={fold} n_train={len(tr)} "
          f"best_val_auc={best['auc']:.4f} best_epoch={best['epoch']} test_auc={auc(s, yt):.4f} "
          f"n_test={len(ids_te)} elapsed_s={time.time() - t0:.0f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
