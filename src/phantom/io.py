"""Crash- and duplicate-safe output for job drivers.

A cluster task can be killed, requeued, or (scheduler bug, 2026-10-01) run twice at once. Drivers
therefore write to a temp file private to their host and process and rename it over the target,
so a target file is always either absent or complete, whatever the number of writers.
"""
from __future__ import annotations

import os
import socket


def private_tmp(path: str, suffix: str = "") -> str:
    """A temp path next to `path`, unique to this host and process (`suffix` keeps an extension)."""
    return f"{path}.part.{socket.gethostname()}.{os.getpid()}{suffix}"


class Resume:
    """Row-by-row progress for a task's $OUT. Rows go to a part file private to this process, flushed as written, and a
    re-run starts from the complete rows of every earlier part file of the same $OUT, so a killed or timed-out task
    loses at most the item in progress. finish() writes $OUT (earlier rows first) by atomic rename and removes the part
    files. A part file's last line is dropped unless it ends in a newline (a write cut by the kill)."""

    def __init__(self, out: str, columns: list):
        import csv
        import glob
        import io as _io
        self.out, self.columns, self.prev = out, list(columns), []
        self._old = [p for p in sorted(glob.glob(out + ".part.*")) if not p.endswith((".npz", ".final"))]
        for p in self._old:
            with open(p, newline="") as f:
                text = f.read()
            if not text.endswith("\n"):
                text = text[:text.rfind("\n") + 1]
            self.prev += [r for r in csv.DictReader(_io.StringIO(text))
                          if None not in r and all(r.get(c) is not None for c in self.columns)]
        self.path = private_tmp(out)
        self._fh = open(self.path, "w", newline="")
        self._w = csv.DictWriter(self._fh, fieldnames=self.columns, extrasaction="ignore")
        self._w.writeheader()
        self._fh.flush()
        self.n_new = 0

    def count(self, **match) -> int:
        """Earlier rows whose columns equal `match` (compared as strings)."""
        return sum(all(str(r.get(k)) == str(v) for k, v in match.items()) for r in self.prev)

    def write(self, row: dict) -> None:
        self._w.writerow(row)
        self._fh.flush()
        self.n_new += 1

    def finish(self, empty_row: dict | None = None) -> None:
        import csv
        if not self.prev and not self.n_new and empty_row is not None:
            self.write(empty_row)
        self._fh.close()
        with open(self.path, newline="") as f:
            new = list(csv.DictReader(f))
        tmp = private_tmp(self.out, ".final")
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.columns, extrasaction="ignore")
            w.writeheader()
            w.writerows(self.prev + new)
        os.replace(tmp, self.out)
        for p in self._old + [self.path]:
            if os.path.exists(p):
                os.remove(p)


def dataset_map() -> dict:
    """Env DATASET_MAP ("aigvd:pooled,gvb:pooled") renames datasets, e.g. to train one model on both benchmarks."""
    return dict(x.split(":") for x in os.environ.get("DATASET_MAP", "").split(",") if x)


def read_manifest():
    """The clip manifest (env MANIFEST, default manifests/pr_folds.csv) with DATASET_MAP applied."""
    import pandas as pd
    m = pd.read_csv(os.environ.get("MANIFEST", "manifests/pr_folds.csv"))
    return m.assign(dataset=m.dataset.replace(dataset_map())) if dataset_map() else m


def job_json(job: str, shard: int = 0) -> str:
    """Path of a job's JSON shard: results/<job>/ when this checkout made it, else inputs/<job>/, where shards that
    another checkout made are shipped with the code (results/ is never pushed; for example the readouts trained before this project split from its parent)."""
    name = f"sh_{int(shard):04d}.json"
    made = os.path.join("results", job, name)
    return made if os.path.exists(made) else os.path.join("inputs", job, name)


def job_dir(job: str) -> str:
    """A job's results folder: results/<job>/ when this checkout made it, else the shipped copy in inputs/<job>/."""
    made = os.path.join("results", job)
    return made if os.path.isdir(made) else os.path.join("inputs", job)


def model_tag() -> str:
    """Suffix of the detector weights to load and train (env MODEL_TAG, e.g. "_r1" for the attacker's replica; empty
    for the detector itself): fold<k><tag>.pt."""
    return os.environ.get("MODEL_TAG", "")


__all__ = ["private_tmp", "dataset_map", "read_manifest", "job_json", "job_dir", "model_tag"]
