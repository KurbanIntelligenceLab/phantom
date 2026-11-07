#!/usr/bin/env bash
# Fetch the GenVideo benchmark (DeMamba, arXiv 2405.19707; ModelScope cccnju, CC-BY-NC-SA-4.0) into
# $DATA_DIR/genvideo: the test set GenVideo-Val.zip (10 generators + MSR-VTT reals) from cccnju/Gen-Video, and the
# training data for the "train on Pika" protocol from cccnju/GenVideo-100K (pika.tar.gz + the first of three
# real-video archive parts, Real_part_aa, extracted as far as it goes). Resumable (curl -C -), exact-size checked.
# Prints the free space first and one RESULT line per archive; writes an inventory CSV to $OUT.
set -uo pipefail
root="$DATA_DIR/genvideo"; mkdir -p "$root/raw" "$root/val" "$root/train/pika" "$root/train/real"
echo "EXP=genvideo_fetch version=1.0 root=$root"; df -h "$DATA_DIR" | tail -1
fetch() {  # repo file expected_bytes
  local repo=$1 f=$2 want=$3 dst="$root/raw/$2"
  for try in 1 2 3 4 5 6; do
    curl -sS -L -C - --retry 5 --retry-delay 20 -o "$dst" "https://modelscope.cn/api/v1/datasets/$repo/repo?Revision=master&FilePath=$f"
    have=$(stat -c %s "$dst" 2>/dev/null || echo 0)
    [ "$have" = "$want" ] && { echo "RESULT fetched=$f bytes=$have"; return 0; }
    echo "progress $f have=$have want=$want try=$try"; sleep 30
  done
  echo "ERROR $f incomplete" >&2; return 1
}
fetch cccnju/Gen-Video GenVideo-Val.zip 13934051816 || exit 1
fetch cccnju/GenVideo-100K pika.tar.gz 5944470204 || exit 1
fetch cccnju/GenVideo-100K Real_part_aa 32212254720 || exit 1
python - "$root" <<'PY'
import sys, zipfile; root = sys.argv[1]
zipfile.ZipFile(f"{root}/raw/GenVideo-Val.zip").extractall(f"{root}/val")
print("RESULT extracted=GenVideo-Val.zip", flush=True)
PY
tar xzf "$root/raw/pika.tar.gz" -C "$root/train/pika" && echo "RESULT extracted=pika.tar.gz"
magic=$(head -c 2 "$root/raw/Real_part_aa" | od -An -tx1 | tr -d ' ')
if [ "$magic" = "1f8b" ]; then tar xzf "$root/raw/Real_part_aa" -C "$root/train/real" 2>"$root/raw/real_tar.err"
else tar xf "$root/raw/Real_part_aa" -C "$root/train/real" 2>"$root/raw/real_tar.err"; fi
echo "RESULT extracted=Real_part_aa (first part of a split archive; the last file may be truncated) tar_tail=$(tail -1 "$root/raw/real_tar.err" | head -c 120)"
python - "$root" "$OUT" <<'PY'
import os, sys, csv
root, out = sys.argv[1], sys.argv[2]
rows = []
for top in ("val", "train"):
    for dirpath, _, files in os.walk(os.path.join(root, top)):
        vids = [f for f in files if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm", ".gif"))]
        if vids:
            rows.append({"dir": os.path.relpath(dirpath, root), "videos": len(vids),
                         "gb": round(sum(os.path.getsize(os.path.join(dirpath, f)) for f in vids) / 1e9, 2)})
for r in rows: print(f"RESULT inventory dir={r['dir']} videos={r['videos']} gb={r['gb']}", flush=True)
tmp = out + ".part"
with open(tmp, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["dir", "videos", "gb"]); w.writeheader(); w.writerows(rows)
os.replace(tmp, out)
PY
