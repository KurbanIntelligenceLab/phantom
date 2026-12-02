#!/usr/bin/env python3
"""Total compute of the project, for the paper's compute statement (supplement, Compute and Software).

Reads slurmboard's local job-history archive (sacct records harvested per cluster, read-only) and keeps
every task whose submission ran from this project's directory: all runs, including exploratory, failed,
timed-out and cancelled ones, since all of them used the allocation. GPU-hours are elapsed time times the
GPUs requested; CPU-hours are elapsed time times allocated cores, for tasks without a GPU.

    python analysis/compute_hours.py     # prints a summary, writes results_csv/compute/compute_hours.csv
compute_keys() returns the paper keys (compute.*); pr_fill.py calls it and falls back to the CSV when
the archive is not on this machine.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import sys

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HISTORY = os.path.expanduser("~/.local/share/slurmboard/history")
CLUSTERS = ("cluster", "cluster")
OUT = os.path.join(ROOT, "results_csv", "compute", "compute_hours.csv")
GPU_TYPE = {("cluster", "gpu"): "A100-40GB", ("cluster", "v100"): "V100-32GB"}
RUN_DIR = os.environ.get("RUN_DIR", "")  # the cluster folder the runs were submitted from; empty counts every task


def tasks() -> pd.DataFrame:
    rows = []
    for cl in CLUSTERS:
        db = os.path.join(HISTORY, f"{cl}.db")
        if not os.path.exists(db):
            continue
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        sub = {}
        for jid, workdir, line, part in con.execute("select jobid, workdir, submit_line, partition from submit"):
            if workdir and workdir.rstrip("/").endswith(RUN_DIR):
                m = re.search(r"--gpus(?:-per-task|-per-node)?=(?:\w+:)?(\d+)", line or "")
                sub[jid] = (int(m.group(1)) if m else 0, part)
        for jid, name, state, elapsed, data in con.execute("select jobid, name, state, elapsed_s, data from jobs"):
            base = jid.split("_")[0]
            if base not in sub:
                continue
            gpus, part = sub[base]
            cpus = json.loads(data).get("alloc_cpus") or 1
            rows.append({"cluster": cl, "partition": part, "job": name, "state": state.split()[0],
                         "elapsed_h": (elapsed or 0) / 3600, "gpus": gpus, "cpus": cpus})
    d = pd.DataFrame(rows, columns=["cluster", "partition", "job", "state", "elapsed_h", "gpus", "cpus"])
    d["gpu_h"] = d.elapsed_h * d.gpus
    d["cpu_h"] = d.elapsed_h * d.cpus * (d.gpus == 0)
    d["gpu_type"] = [GPU_TYPE.get((c, p), "other") if g else "" for c, p, g in zip(d.cluster, d.partition, d.gpus)]
    return d


def summary(d: pd.DataFrame) -> pd.DataFrame:
    s = d.groupby(["cluster", "partition", "gpu_type"], dropna=False)[["gpu_h", "cpu_h"]].sum().reset_index()
    s["n_tasks"] = d.groupby(["cluster", "partition", "gpu_type"], dropna=False).size().to_numpy()
    tot = {"cluster": "all", "partition": "all", "gpu_type": "", "gpu_h": s.gpu_h.sum(), "cpu_h": s.cpu_h.sum(),
           "n_tasks": len(d)}
    return pd.concat([s, pd.DataFrame([tot])], ignore_index=True)


def compute_keys() -> dict:
    d = tasks() if os.path.isdir(HISTORY) else None
    if d is not None and len(d):                 # the scheduler's history is here: refresh the summary
        s = summary(d)
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        s.to_csv(OUT, index=False)
    elif os.path.exists(OUT):                    # elsewhere (e.g. the code release): the shipped summary
        s = pd.read_csv(OUT)
    else:
        return {}
    tot = s[s.cluster == "all"].iloc[0]
    gpu = s[s.cluster != "all"]
    share = lambda t: gpu[gpu.gpu_type == t].gpu_h.sum() / max(tot.gpu_h, 1e-9)
    r100 = lambda v: f"{int(round(v, -2)):,}".replace(",", "{,}")
    return {"compute.gpuh": r100(tot.gpu_h), "compute.cpuh": r100(tot.cpu_h),
            "compute.v100share": f"{100 * share('V100-32GB'):.0f}\\%",
            "compute.a100share": f"{100 * share('A100-40GB'):.0f}\\%"}


def main() -> int:
    d = tasks()
    s = summary(d)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    s.to_csv(OUT, index=False)
    print(s.round(0).to_string(index=False))
    tot = s.iloc[-1]
    print(f"RESULT exp=compute_hours tasks={len(d)} gpu_h={tot.gpu_h:.0f} cpu_h={tot.cpu_h:.0f} -> {os.path.relpath(OUT, ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
