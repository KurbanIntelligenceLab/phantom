"""Run every ``test_*`` function in ``phantom/tests/test_*.py``; exit 1 if any fails.

    source experiments/local_env.sh && python -m phantom.tests.run_tests [--csv out.csv] [name ...]

Optional names restrict the run to matching test modules (e.g. ``temporalspec``); ``--csv``
also writes one ``module,test,status,seconds`` row per test (status PASS, FAIL or SKIP). Modules that
set ``NEEDS_MODELS = True`` load detector weights and run only with ``PHANTOM_MODEL_TESTS=1``
(the pr_selftest cluster job); elsewhere they are reported as skipped.
"""
from __future__ import annotations

import csv
import importlib
import os
import pkgutil
import sys
import time
import traceback

import phantom.tests as pkg


def main(argv) -> int:
    args = argv[1:]
    out = None
    if "--csv" in args:
        i = args.index("--csv")
        out, args = args[i + 1], args[:i] + args[i + 2:]
    wanted = args
    with_models = os.environ.get("PHANTOM_MODEL_TESTS") == "1"
    failures, count, rows = 0, 0, []
    for mod in sorted(m.name for m in pkgutil.iter_modules(pkg.__path__)):
        if not mod.startswith("test_") or (wanted and not any(w in mod for w in wanted)):
            continue
        module = importlib.import_module(f"phantom.tests.{mod}")
        tests = sorted(n for n in dir(module) if n.startswith("test_"))
        if getattr(module, "NEEDS_MODELS", False) and not with_models:
            print(f"SKIP {mod} (loads detector weights; set PHANTOM_MODEL_TESTS=1)", flush=True)
            rows += [(mod, name, "SKIP", 0.0) for name in tests]
            continue
        for name in tests:
            count += 1
            t0 = time.time()
            try:
                getattr(module, name)()
                status = "PASS"
            except Exception:
                failures += 1
                status = "FAIL"
                traceback.print_exc()
            rows.append((mod, name, status, round(time.time() - t0, 1)))
            print(f"{status} {mod}.{name} ({rows[-1][3]}s)", flush=True)
    print(f"{count - failures}/{count} passed")
    if out:
        with open(out, "w", newline="") as f:
            csv.writer(f).writerows([("module", "test", "status", "seconds")] + rows)
    return 1 if failures or not count else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
