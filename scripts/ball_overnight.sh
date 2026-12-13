#!/bin/bash
# Chain: wait for Kaggle ball training -> fetch weights/metrics -> run Kaggle ball inference on all clips
# -> fetch and merge ball_raw.parquet into cache/clips/<clip_id>/ and cache/demos/<demo>/ (frame offsets).
set -u
cd "$(dirname "$0")/.."
KG=.venv/bin/kaggle
wait_kernel() {
  while true; do
    s=$($KG kernels status "$1" 2>&1 | tail -1)
    case "$s" in *RUNNING*|*QUEUED*) sleep 120;; *) echo "$s"; break;; esac
  done
}
echo "[$(date)] waiting for training"; wait_kernel ashishjain941/edgefleet-cricket-ball
mkdir -p runs/kaggle_ball
$KG kernels output ashishjain941/edgefleet-cricket-ball -p runs/kaggle_ball --file-pattern "^(output/ball_best\.pt|output/ball_val_metrics\.json|output/ball/results\.csv|output/ball/.*\.png)$" -q
cp runs/kaggle_ball/output/ball_best.pt weights/ball_best.pt && cp runs/kaggle_ball/output/ball_val_metrics.json reports/metrics/ball_val.json
cat reports/metrics/ball_val.json
echo "[$(date)] pushing inference"; $KG kernels push -p train/kaggle_ball_infer
sleep 60; wait_kernel ashishjain941/edgefleet-cricket-ball-infer
mkdir -p runs/kaggle_ball_infer
$KG kernels output ashishjain941/edgefleet-cricket-ball-infer -p runs/kaggle_ball_infer --file-pattern "ball_cache\.zip" -q
rm -rf runs/kaggle_ball_infer/unz && mkdir -p runs/kaggle_ball_infer/unz && unzip -q -o runs/kaggle_ball_infer/ball_cache.zip -d runs/kaggle_ball_infer/unz
.venv/bin/python - <<'PY'
import json, shutil
from pathlib import Path
import pandas as pd
U = Path("runs/kaggle_ball_infer/unz"); off = json.load(open("data/ball_demos_offsets.json")); n = 0
for d in U.iterdir():
    if d.name.startswith("demo__"):
        name = d.name[len("demo__"):]; dst = Path("cache/demos") / name
        df = pd.read_parquet(d / "ball_raw.parquet"); df["frame"] += off[name]["start"]
        df.to_parquet(dst / "ball_raw.parquet", index=False); shutil.copy(d / "ball_meta.json", dst / "ball_meta.json")
    else:
        dst = Path("cache/clips") / d.name
        if not dst.exists():
            continue
        shutil.copy(d / "ball_raw.parquet", dst / "ball_raw.parquet"); shutil.copy(d / "ball_meta.json", dst / "ball_meta.json")
    n += 1
print("merged", n)
PY
echo "[$(date)] ball pipeline complete"
