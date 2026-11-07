"""Print the paper's headline robust accuracies from paper/results.tex (written by analysis/pr_fill.py)."""
import re

VALUES = dict(re.findall(r"\\setR\{([^}]*)\}\{(.*)\}\s*$", open("paper/results.tex").read(), re.M))
DETECTORS = [("stream_mv", "STREAM-MV"), ("mv_mobile", "MV-MobileNet"), ("mv_cnn", "MV-CNN"), ("codec_mv", "Codec-MV")]
BENCHMARKS = [("gvb", "GenVidBench"), ("aigvd", "AIGVDBench")]


def value(key: str) -> str:
    return VALUES.get(key, "--").replace("\\%", "%")


print("Share of flagged clips still flagged at 1/255 (robust accuracy, fold 0)")
print(f"{'detector':<14}{'benchmark':<13}{'gradient':>9}{'searches':>10}{'all':>6}{'phantom':>9}")
for pipe, name in DETECTORS:
    for ds, bench in BENCHMARKS:
        grad, srch, allv = (value(f"sp.racc1.{s}.{ds}.{pipe}") for s in ("fo", "kib", "all"))
        gap = (f"{int(grad.rstrip('%')) - int(allv.rstrip('%'))} pts" if grad.endswith("%") and allv.endswith("%")
               else "--")
        print(f"{name:<14}{bench:<13}{grad:>9}{srch:>10}{allv:>6}{gap:>9}")
print("gradient = PGD and APGD through every proxy; searches = Square and SimBA with 1,000 queries; "
      "all = every attack together")
