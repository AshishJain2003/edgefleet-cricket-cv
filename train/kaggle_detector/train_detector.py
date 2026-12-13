"""Kaggle GPU job: fine-tune a YOLO detector on 4 cricket appearance classes.

classes: 0 batter, 1 wicketkeeper, 2 umpire, 3 other

Steps
 1. copy the merged public dataset (Kaggle dataset `edgefleet-cricket-det`) to a writable dir
 2. pseudo-label COMPLETION: three public datasets never labelled fielders, so those people would
    be learned as background. A COCO-pretrained YOLO (person class) adds any person box that does
    not overlap an existing label (IoU < 0.3, centre not inside an existing box, conf >= 0.5) as
    class `other`. Only applied to the files listed in needs_completion.txt.
 3. fine-tune YOLO (COCO-pretrained) with early stopping on val mAP
 4. write best.pt, metrics and the completion log to /kaggle/working/output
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
WORK = Path("/kaggle/working/det")
OUT = Path("/kaggle/working/output")
OUT.mkdir(parents=True, exist_ok=True)
if WORK.exists():
    shutil.rmtree(WORK)
shutil.copytree(IN, WORK)
for z in list(WORK.glob("*.zip")):  # folders uploaded with --dir-mode zip may arrive zipped
    shutil.unpack_archive(z, WORK / z.stem)
    z.unlink()
for sub in ("images", "labels"):  # flatten images/images/... if the zip contained the folder itself
    nested = WORK / sub / sub
    if nested.exists():
        for p in nested.iterdir():
            shutil.move(str(p), WORK / sub / p.name)
        nested.rmdir()
print("dataset at", IN, "->", WORK, "| contents:", sorted(p.name for p in WORK.iterdir()))
print("train imgs:", len(list((WORK / "images/train").glob("*.jpg"))),
      "val imgs:", len(list((WORK / "images/val").glob("*.jpg"))))

EPOCHS = int(os.environ.get("EPOCHS", 70))
IMGSZ = int(os.environ.get("IMGSZ", 960))


def pick(candidates):
    for c in candidates:
        try:
            m = YOLO(c)
            print("using", c)
            return m, c
        except Exception as e:  # weights name not available in this ultralytics version
            print("unavailable:", c, type(e).__name__)
    raise RuntimeError("no model weights available")


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def complete_fielders():
    lst = (WORK / "needs_completion.txt").read_text().split()
    teacher, tname = pick(["yolo26x.pt", "yolo11x.pt"])
    added_total, imgs_changed = 0, 0
    for rel in lst:
        img = WORK / "images" / rel
        lbl = WORK / "labels" / rel.replace(".jpg", ".txt")
        existing = []
        if lbl.exists():
            for ln in lbl.read_text().split("\n"):
                p = ln.split()
                if len(p) == 5:
                    c, x, y, w, h = int(p[0]), *map(float, p[1:])
                    existing.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        r = teacher.predict(str(img), classes=[0], conf=0.5, imgsz=1280, verbose=False)[0]
        H, W = r.orig_shape
        new = []
        for b in r.boxes.xyxyn.cpu().numpy().tolist():
            if (b[3] - b[1]) < 0.02:
                continue
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if any(iou(b, e) >= 0.3 or (e[0] <= cx <= e[2] and e[1] <= cy <= e[3]) for e in existing):
                continue
            new.append(f"3 {cx:.6f} {cy:.6f} {b[2] - b[0]:.6f} {b[3] - b[1]:.6f}")
            existing.append(tuple(b))
        if new:
            with open(lbl, "a") as f:
                txt = lbl.read_text() if lbl.exists() else ""
                if txt and not txt.endswith("\n"):
                    f.write("\n")
                f.write("\n".join(new) + "\n")
            added_total += len(new)
            imgs_changed += 1
    log = dict(teacher=tname, images_checked=len(lst), images_changed=imgs_changed, boxes_added=added_total)
    print("completion:", log)
    (OUT / "completion_log.json").write_text(json.dumps(log, indent=2))


complete_fielders()

data_yaml = WORK / "data.yaml"
cfg = (data_yaml.read_text().replace("path: .", f"path: {WORK}"))
data_yaml.write_text(cfg)

model, mname = pick(["yolo26s.pt", "yolo11s.pt"])
model.train(data=str(data_yaml), epochs=EPOCHS, imgsz=IMGSZ, batch=16, patience=15, seed=0,
            deterministic=True, close_mosaic=10, fliplr=0.5, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
            cos_lr=True, project=str(OUT), name="det", exist_ok=True, device=0, workers=4, plots=True)

best = OUT / "det" / "weights" / "best.pt"
shutil.copy(best, OUT / "detector_best.pt")
metrics = YOLO(str(best)).val(data=str(data_yaml), imgsz=IMGSZ, split="val", plots=False)
res = dict(base_model=mname, epochs=EPOCHS, imgsz=IMGSZ,
           mAP50=float(metrics.box.map50), mAP50_95=float(metrics.box.map),
           per_class_mAP50_95={n: float(v) for n, v in zip(metrics.names.values(), metrics.box.maps)})
print(json.dumps(res, indent=2))
(OUT / "detector_val_metrics.json").write_text(json.dumps(res, indent=2))
