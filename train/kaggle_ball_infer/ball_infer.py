"""Kaggle GPU job: run the fine-tuned ball detector over every delivery clip (and the demo excerpts).

Inputs : clip datasets edgefleet-cricket-clips{,2,5,6,8,9} (mp4 + clips.csv with the split of each clip),
         edgefleet-ball-demos (demo excerpts), and the output of kernel edgefleet-cricket-ball (ball_best.pt).
Output : /kaggle/working/ball_cache.zip with <clip_id>/ball_raw.parquet + ball_meta.json
         Test clips and demos: every frame (stride 1). Train clips: every 2nd frame (features only).
Same logic as src/cricketcv/ball.py BallDetector.run (inlined so the job has no code dependency).
"""
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.234"], check=True)
import cv2  # noqa: E402
import pandas as pd  # noqa: E402
from ultralytics import YOLO  # noqa: E402

INP = Path("/kaggle/input")
W = next(INP.rglob("ball_best.pt"))
print("weights:", W, flush=True)
model = YOLO(str(W))
split = {}
for p in INP.rglob("clips.csv"):
    for r in csv.DictReader(open(p)):
        split[r["clip_id"]] = r.get("split", "train")
videos = {}
for p in INP.rglob("*.mp4"):
    videos.setdefault(p.stem, p)
print("videos:", len(videos), "with split:", sum(k in split for k in videos), flush=True)
OUT = Path("/kaggle/working/ball_cache")
OUT.mkdir(parents=True, exist_ok=True)
IMGSZ, CONF, MAXDET, BATCH = 1280, 0.08, 5, 16


def run(path, out, stride):
    cap = cv2.VideoCapture(str(path))
    rows, buf, idx, fi = [], [], [], 0

    def flush():
        for f, r in zip(idx, model.predict(buf, imgsz=IMGSZ, conf=CONF, max_det=MAXDET, device=0,
                                           verbose=False, half=True)):
            for x1, y1, x2, y2, cf, _ in r.boxes.data.cpu().numpy():
                rows.append((f, float(x1), float(y1), float(x2), float(y2), float(cf)))
        buf.clear()
        idx.clear()

    while True:
        ok, img = cap.read()
        if not ok:
            break
        if fi % stride == 0:
            buf.append(img)
            idx.append(fi)
            if len(buf) >= BATCH:
                flush()
        fi += 1
    if buf:
        flush()
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["frame", "x1", "y1", "x2", "y2", "conf"]).to_parquet(out / "ball_raw.parquet",
                                                                                       index=False)
    json.dump(dict(stride=stride, imgsz=IMGSZ, conf=CONF), open(out / "ball_meta.json", "w"))
    return fi


t0, nf = time.time(), 0
order = sorted(videos, key=lambda k: (not k.startswith("demo__"), split.get(k, "train") != "test", k))
for i, k in enumerate(order):
    stride = 1 if (k.startswith("demo__") or split.get(k) == "test") else 2
    nf += run(videos[k], OUT / k, stride)
    if i % 50 == 0:
        print(f"{i}/{len(order)} {k} frames={nf} {time.time() - t0:.0f}s", flush=True)
shutil.make_archive("/kaggle/working/ball_cache", "zip", OUT)
shutil.rmtree(OUT)
print("done", len(order), "videos", nf, "frames", f"{time.time() - t0:.0f}s")
