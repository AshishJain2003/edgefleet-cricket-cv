"""Kaggle GPU job: fine-tune a COCO-pretrained YOLO as a single-class cricket-BALL detector.

Input : Kaggle dataset `edgefleet-cricket-ball` (data/ball from scripts/merge_ball_sets.py)
Output: /kaggle/working/output/ball_best.pt + ball_val_metrics.json (all val, and broadcast-only val)

The ball is tiny in broadcast footage (about 10-20 px in a 1280x720 frame), so training and inference
use imgsz=1280. Training is capped by wall-clock time (TIME_H) so the GPU budget is predictable.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.234"], check=True)
from ultralytics import YOLO  # noqa: E402

IN = next(Path("/kaggle/input").rglob("data.yaml")).parent
WORK = Path("/kaggle/working/ball")
OUT = Path("/kaggle/working/output")
OUT.mkdir(parents=True, exist_ok=True)
if WORK.exists():
    shutil.rmtree(WORK)
shutil.copytree(IN, WORK)
for z in list(WORK.rglob("*.zip")):  # --dir-mode zip uploads may arrive zipped
    shutil.unpack_archive(z, z.parent / z.stem)
    z.unlink()
for sub in ("images", "labels"):
    for split in ("train", "val"):
        nested = WORK / sub / split / split
        if nested.exists():
            for p in nested.iterdir():
                shutil.move(str(p), WORK / sub / split / p.name)
            nested.rmdir()
print("train imgs:", len(list((WORK / "images/train").glob("*.jpg"))),
      "val imgs:", len(list((WORK / "images/val").glob("*.jpg"))), flush=True)

(WORK / "data.yaml").write_text(f"path: {WORK}\ntrain: images/train\nval: images/val\nnames:\n  0: ball\n")
(WORK / "data_bc.yaml").write_text(f"path: {WORK}\ntrain: images/train\nval: val_broadcast.txt\nnames:\n  0: ball\n")

EPOCHS = int(os.environ.get("EPOCHS", 60))
IMGSZ = int(os.environ.get("IMGSZ", 1280))
TIME_H = float(os.environ.get("TIME_H", 2.4))


def pick(cands):
    for c in cands:
        try:
            m = YOLO(c)
            print("using", c, flush=True)
            return m, c
        except Exception as e:
            print("unavailable:", c, type(e).__name__)
    raise RuntimeError("no weights")


model, mname = pick(["yolo26s.pt", "yolo11s.pt"])
model.train(data=str(WORK / "data.yaml"), epochs=EPOCHS, time=TIME_H, imgsz=IMGSZ, batch=8, patience=12,
            seed=0, deterministic=True, close_mosaic=5, fliplr=0.5, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
            scale=0.3, degrees=0.0, cos_lr=True, project=str(OUT), name="ball", exist_ok=True, device=0,
            workers=4, plots=True)

best = OUT / "ball" / "weights" / "best.pt"
shutil.copy(best, OUT / "ball_best.pt")
res = dict(base_model=mname, imgsz=IMGSZ, time_cap_h=TIME_H)
for tag, y in (("val_all", "data.yaml"), ("val_broadcast", "data_bc.yaml")):
    m = YOLO(str(best)).val(data=str(WORK / y), imgsz=IMGSZ, split="val", plots=False, conf=0.001)
    res[tag] = dict(mAP50=float(m.box.map50), mAP50_95=float(m.box.map), precision=float(m.box.mp),
                    recall=float(m.box.mr))
print(json.dumps(res, indent=2))
(OUT / "ball_val_metrics.json").write_text(json.dumps(res, indent=2))
shutil.rmtree(OUT / "ball" / "weights", ignore_errors=True)  # keep plots/csv, drop duplicate weights
