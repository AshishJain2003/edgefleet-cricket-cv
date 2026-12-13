"""Evaluate the rule-based umpire-signal scorer on public umpire-gesture images (static frames).

Datasets (Roboflow Universe, CC BY 4.0), each image has a box around the signalling umpire:
  prabu/cricket-umpire-action-detection  -> DEV  (used while setting rule thresholds)
  umpire/umpire_gestures-zgrrr           -> TEST (never used for tuning)
Static images cannot show the waving "four" signal, so four is not evaluated here.

usage: python eval/eval_signals.py [--set dev|test|both]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import imagehash
import numpy as np
import yaml
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cricketcv.pose_signals import frame_features, static_scores  # noqa: E402

SETS = {"dev": "cricket-umpire-action-detection", "test": "umpire_gestures-zgrrr"}
GT_MAP = {"six": "six", "wide": "wide", "wideball": "wide", "legbye": "leg_bye", "no_ball": "other_signal",
          "noball": "other_signal", "out": "other_signal", "drs": "other_signal", "no_action": "none"}
LABELS = ["six", "wide", "leg_bye", "other_signal", "none"]
THR = 0.5


def predict(scores):
    cand = {k: scores[k] for k in ("six", "wide", "leg_bye", "other_signal")}
    k = max(cand, key=cand.get)
    return k if cand[k] > THR else "none"


def run(name, pose):
    root = ROOT / "data/public/umpire_signals" / name
    names = yaml.safe_load(open(root / "data.yaml"))["names"]
    seen, y, p, n_nopose = [], [], [], 0
    for img_path in sorted(root.rglob("*.jpg")):
        h = imagehash.phash(Image.open(img_path).convert("RGB"))
        if any(h - s <= 4 for s in seen):  # drop Roboflow augmentation copies
            continue
        seen.append(h)
        lbl = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
        if not lbl.exists():
            continue
        img = cv2.imread(str(img_path))
        H, W = img.shape[:2]
        for ln in lbl.read_text().splitlines():
            parts = ln.split()
            if len(parts) != 5:
                continue
            gt = GT_MAP.get(names[int(parts[0])].lower())
            if gt is None:
                continue
            cx, cy, bw, bh = (float(v) for v in parts[1:])
            x1, y1 = int(max(0, (cx - bw / 2 - 0.15 * bw) * W)), int(max(0, (cy - bh / 2 - 0.1 * bh) * H))
            x2, y2 = int(min(W, (cx + bw / 2 + 0.15 * bw) * W)), int(min(H, (cy + bh / 2 + 0.1 * bh) * H))
            crop = img[y1:y2, x1:x2]
            r = pose.predict(crop, imgsz=320, conf=0.2, verbose=False)[0]
            if r.keypoints is None or len(r.keypoints) == 0:
                n_nopose += 1
                pred = "none"
            else:
                j = int(np.argmax(r.boxes.conf.cpu().numpy()))
                pred = predict(static_scores(frame_features(r.keypoints.data[j].cpu().numpy())))
            y.append(gt)
            p.append(pred)
    acc = float(np.mean(np.array(y) == np.array(p))) if y else 0.0
    rep = classification_report(y, p, labels=LABELS, zero_division=0, output_dict=True)
    print(f"== {name}: n={len(y)} accuracy={acc:.3f} (no pose found: {n_nopose})")
    print(classification_report(y, p, labels=LABELS, zero_division=0))
    print("confusion (rows=gt, cols=pred)", LABELS)
    print(confusion_matrix(y, p, labels=LABELS))
    return dict(n=len(y), accuracy=acc, no_pose=n_nopose, per_class=rep,
                confusion=confusion_matrix(y, p, labels=LABELS).tolist(), labels=LABELS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dev", choices=["dev", "test", "both"])
    a = ap.parse_args()
    from ultralytics import YOLO
    pose = YOLO("yolo26s-pose.pt")
    out = {}
    for s in (["dev", "test"] if a.set == "both" else [a.set]):
        out[s] = run(SETS[s], pose)
    (ROOT / "reports/metrics").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / f"reports/metrics/umpire_signals_{a.set}.json", "w"), indent=2)
