"""Merge public cricket-ball datasets (data/public/ball/*) into one single-class YOLO dataset: data/ball/.

* Only the ball class is kept (class 0). Images without a ball box are kept as negatives.
* Each source keeps its own split: its train -> train, its valid+test -> val.
* Leakage control (perceptual hash): a val image within Hamming 6 of ANY train image is dropped (several
  Roboflow sets reuse the same nets footage and consecutive frames across their own splits). Inside
  train only near-identical copies (Hamming <= 2) are dropped.
* Any image that near-duplicates a frame of a held-out TEST video (sampled every second) is dropped.
* Images are resized so the long side is at most 1280 px (labels are normalised, so they still fit).
* val_broadcast.txt lists the val images from the two broadcast behind-the-bowler sources
  (CricketNLP f3j3k and cricket-oqrza): the score that matters for our footage.

  python scripts/merge_ball_sets.py
"""
import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cricketcv.splits import split_of  # noqa: E402

SRC = ROOT / "data/public/ball"
OUT = ROOT / "data/ball"
HAM = 6         # val-vs-train and anything-vs-test: strict (no leakage into evaluation)
HAM_TRAIN = 2   # within train: drop only near-identical copies; consecutive frames where the tiny ball
                # moved look alike to a whole-image hash but are still useful training samples
BALL_CLASS = {"rf_cricket-oqrza": 1}  # every other source is single-class (0)
BROADCAST = {"rf_cricket-ball-detection-f3j3k", "rf_cricket-oqrza"}
PRIORITY = ["rf_cricket-ball-detection-f3j3k", "rf_cricket-oqrza", "kg_cricket-ball-dataset-for-yolo",
            "rf_cricket-ball-detection-daqbq", "rf_cricket-ball-detection-8uv1o", "rf_cricket-ball-detection",
            "rf_cricket-ball-detection-cu0z5", "rf_cricket-ball-detection-v8zic"]


def items():
    for src in PRIORITY:
        for img in sorted((SRC / src).rglob("*")):
            if img.suffix.lower() not in (".jpg", ".jpeg", ".png") or "/images/" not in str(img):
                continue
            parts = img.parts
            split = "train" if "train" in parts else "val"
            lab = Path(str(img).replace("/images/", "/labels/")).with_suffix(".txt")
            boxes = []
            if lab.exists():
                for line in lab.read_text().split("\n"):
                    p = line.split()
                    if len(p) >= 5 and int(p[0]) == BALL_CLASS.get(src, 0):
                        boxes.append([float(v) for v in p[1:5]])
            yield src, split, img, boxes


def test_frame_hashes():
    vids = sorted({r["video_id"] for r in csv.DictReader(open(ROOT / "data/manifests/sources.csv"))
                   if split_of(r["video_id"]) == "test"})
    hs = []
    for v in vids:
        p = ROOT / f"data/raw/{v}.mp4"
        if not p.exists():
            continue
        c = cv2.VideoCapture(str(p))
        fps, n = c.get(cv2.CAP_PROP_FPS), int(c.get(cv2.CAP_PROP_FRAME_COUNT))
        for fi in range(0, n, max(1, int(fps))):
            c.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = c.read()
            if ok:
                hs.append(imagehash.phash(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))).hash.flatten())
    return vids, np.array(hs)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    for s in ("train", "val"):
        (OUT / "images" / s).mkdir(parents=True)
        (OUT / "labels" / s).mkdir(parents=True)
    test_vids, test_h = test_frame_hashes()
    print(f"test frames hashed: {len(test_h)} from {len(test_vids)} test videos", flush=True)

    rows = []
    for src, split, img, boxes in items():
        try:
            h = imagehash.phash(Image.open(img).convert("RGB")).hash.flatten()
        except Exception:
            continue
        rows.append(dict(src=src, split=split, img=img, boxes=boxes, h=h))
    print("raw images:", len(rows), flush=True)

    H = np.array([r["h"] for r in rows])
    # train first (priority order), then val: a val image is dropped if it near-duplicates a kept image
    order = [i for i, r in enumerate(rows) if r["split"] == "train"] + \
            [i for i, r in enumerate(rows) if r["split"] == "val"]
    kept, kept_h = [], []
    stats = dict(dup_train=0, dup_val=0, test_match=0)
    train_h = H[[i for i in order if rows[i]["split"] == "train"]]
    for i in order:
        r = rows[i]
        if len(test_h) and (test_h != r["h"]).sum(1).min() <= HAM:
            stats["test_match"] += 1
            continue
        if r["split"] == "val":
            if (train_h != r["h"]).sum(1).min() <= HAM or \
                    (kept_h and (np.array(kept_h) != r["h"]).sum(1).min() <= HAM):
                stats["dup_val"] += 1
                continue
        elif kept_h and (np.array(kept_h) != r["h"]).sum(1).min() <= HAM_TRAIN:
            stats["dup_train"] += 1
            continue
        kept.append(i)
        kept_h.append(r["h"])

    man, val_bc = [], []
    for k, i in enumerate(kept):
        r = rows[i]
        im = cv2.imread(str(r["img"]))
        if im is None:
            continue
        hh, ww = im.shape[:2]
        s = 1280 / max(hh, ww)
        if s < 1:
            im = cv2.resize(im, (int(ww * s), int(hh * s)), interpolation=cv2.INTER_AREA)
        name = f"{r['src']}__{k:05d}"
        cv2.imwrite(str(OUT / "images" / r["split"] / f"{name}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (OUT / "labels" / r["split"] / f"{name}.txt").write_text(
            "".join(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for x, y, w, h in r["boxes"]))
        man.append(dict(file=name, source=r["src"], split=r["split"], n_balls=len(r["boxes"]),
                        original=str(r["img"].relative_to(SRC))))
        if r["split"] == "val" and r["src"] in BROADCAST:
            val_bc.append(f"./images/val/{name}.jpg")
    with open(OUT / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(man[0].keys()))
        w.writeheader()
        w.writerows(man)
    (OUT / "val_broadcast.txt").write_text("\n".join(val_bc) + "\n")
    (OUT / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\nnames:\n  0: ball\n")
    by = {}
    for m in man:
        by.setdefault(m["source"], {"train": 0, "val": 0})[m["split"]] += 1
    summary = dict(raw=len(rows), kept=len(man), removed=stats, test_videos_checked=test_vids,
                   test_frames_checked=int(len(test_h)), per_source=by,
                   train=sum(m["split"] == "train" for m in man), val=sum(m["split"] == "val" for m in man),
                   val_broadcast=len(val_bc), negatives=sum(m["n_balls"] == 0 for m in man))
    (OUT / "merge_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
