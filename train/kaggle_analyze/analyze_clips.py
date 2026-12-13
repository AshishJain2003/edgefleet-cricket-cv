"""Kaggle GPU job: pass-1 perception (detection+tracking, umpire pose, CLIP, camera motion) on every
delivery clip, using the fine-tuned detector produced by the `edgefleet-cricket-detector` kernel.

Inputs (attached Kaggle sources):
  dataset  edgefleet-cricket-clips   -> clips/*.mp4, clips.csv, src/ (this repo's package)
  kernel   edgefleet-cricket-detector -> output/detector_best.pt
Output: /kaggle/working/cache.zip  (one folder per clip, see src/cricketcv/analyze.py)
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.234", "open_clip_torch"],
               check=True)

INP = Path("/kaggle/input")
clips_csv = next(INP.rglob("clips.csv"))
CLIPS = clips_csv.parent
SRC = next(p for p in INP.rglob("cricketcv") if p.is_dir()).parent
sys.path.insert(0, str(SRC))
weights = next(INP.rglob("detector_best.pt"))
print("clips:", CLIPS, "src:", SRC, "weights:", weights)

import csv  # noqa: E402

from cricketcv.analyze import Analyzer  # noqa: E402

OUT = Path("/kaggle/working/cache")
OUT.mkdir(parents=True, exist_ok=True)
an = Analyzer(str(weights), pose_weights="yolo26s-pose.pt", device=0)
rows = list(csv.DictReader(open(clips_csv)))
extra = sorted(p for p in CLIPS.glob("*.mp4") if p.stem not in {r["clip_id"] for r in rows})
t0 = time.time()
for i, name in enumerate([r["clip_id"] for r in rows] + [p.stem for p in extra]):
    d = OUT / name
    if (d / "meta.json").exists():
        continue
    an.det.predictor = None  # fresh tracker state per clip
    an.run(CLIPS / f"{name}.mp4", d)
    if i % 10 == 0:
        print(f"{i + 1} clips done, {time.time() - t0:.0f}s", flush=True)
shutil.make_archive("/kaggle/working/cache", "zip", OUT)
shutil.rmtree(OUT)
print("done", time.time() - t0)
