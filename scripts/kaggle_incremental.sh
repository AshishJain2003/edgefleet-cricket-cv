#!/bin/bash
# Incremental Kaggle perception run: only clips that have no cache yet are uploaded and processed
# (saves GPU quota). Afterwards the new caches are merged into cache/clips and pass 1b runs locally.
#   usage: bash scripts/kaggle_incremental.sh <tag>      e.g. bash scripts/kaggle_incremental.sh 2
#          ONLY_PREFIX=ext_lc__ bash scripts/kaggle_incremental.sh 4   (stage only matching clip ids)
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=${1:?give a run tag, e.g. 2}
PY=.venv/bin/python
KG=.venv/bin/kaggle
USER=ashishjain941
DS=edgefleet-cricket-clips$TAG
STAGE=data/clips_stage$TAG

$PY scripts/cut_clips.py                                   # cuts any newly labelled deliveries
rm -rf "$STAGE" && mkdir -p "$STAGE/src"
$PY - "$STAGE" <<'EOF'
import csv, shutil, sys
from pathlib import Path
stage = Path(sys.argv[1])
rows = list(csv.DictReader(open("data/clips/clips.csv")))
for ext in sorted(Path("data/clips").glob("external*.csv")):
    rows += list(csv.DictReader(open(ext)))
rows = [r for r in rows if r["label"] not in ("skip", "replay")]
import os
only = tuple(os.environ.get("ONLY_PREFIX", "").split(","))  # optional: comma-separated clip-id prefixes
# optional: EXCLUDE="ext_lc__:wide" leaves out rows whose clip id starts with ext_lc__ and label is wide
excl = [tuple(x.split(":")) for x in os.environ.get("EXCLUDE", "").split(",") if ":" in x]
new = [r for r in rows if r["clip_id"].startswith(only)
       and not any(r["clip_id"].startswith(p) and r["label"] == l for p, l in excl)
       and not (Path("cache/clips") / r["clip_id"] / "meta.json").exists()]
for r in new:
    shutil.copy(f"data/clips/{r['clip_id']}.mp4", stage / f"{r['clip_id']}.mp4")
with open(stage / "clips.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(new)
print(f"{len(new)} new clips staged")
EOF
cp -R src/cricketcv "$STAGE/src/"
find "$STAGE/src" -name __pycache__ -prune -exec rm -rf {} \;
cat > "$STAGE/dataset-metadata.json" <<EOF
{"title": "$DS", "id": "$USER/$DS", "licenses": [{"name": "other"}]}
EOF
for attempt in 1 2 3; do   # large uploads are sometimes dropped by the server (HTTP 499): retry
  if $KG datasets create -p "$STAGE" --dir-mode zip -q 2>&1 | tee /dev/stderr | grep -q -i "error"; then
    echo "upload attempt $attempt failed"; sleep 30
  else break; fi
  [ "$attempt" = 3 ] && { echo "dataset upload failed 3 times"; exit 1; }
done
until $KG datasets status "$USER/$DS" 2>/dev/null | grep -q ready; do sleep 20; done

KDIR=train/kaggle_analyze_run$TAG
rm -rf "$KDIR" && mkdir -p "$KDIR"
cp train/kaggle_analyze/analyze_clips.py "$KDIR/"
sed -e "s/edgefleet-cricket-analyze/edgefleet-cricket-analyze-$TAG/g" -e "s/edgefleet-cricket-clips\"/$DS\"/" \
    train/kaggle_analyze/kernel-metadata.json > "$KDIR/kernel-metadata.json"
$KG kernels push -p "$KDIR"
sleep 60
while $KG kernels status "$USER/edgefleet-cricket-analyze-$TAG" 2>/dev/null | grep -q -E "RUNNING|QUEUED"; do sleep 60; done
$KG kernels status "$USER/edgefleet-cricket-analyze-$TAG"
mkdir -p "runs/kaggle_analyze_$TAG"
$KG kernels output "$USER/edgefleet-cricket-analyze-$TAG" -p "runs/kaggle_analyze_$TAG" --file-pattern "cache.zip" -q
unzip -q -o "runs/kaggle_analyze_$TAG/cache.zip" -d cache/clips
$PY scripts/clip_appearance.py
echo "incremental run $TAG complete: $(ls cache/clips | wc -l) clips cached"
