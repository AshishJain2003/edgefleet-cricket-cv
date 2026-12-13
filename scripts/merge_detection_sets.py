"""Merge public Roboflow cricket datasets into one YOLO dataset with 4 appearance classes.

classes: 0 batter, 1 wicketkeeper, 2 umpire, 3 other   (ball / stumps labels are dropped)

* Roboflow train -> train ; Roboflow valid+test -> val  (our own held-out match frames are the real test set)
* Near-duplicate removal with perceptual hashing (pHash, Hamming <= 6):
    - a train image that duplicates any val image is dropped (prevents val leakage)
    - duplicates inside train keep only one copy
* Datasets without a fielder/"other" class are listed in needs_completion.txt: on Kaggle, unlabelled
  people in those images are filled in as `other` using a COCO person detector (see
  train/kaggle_detector/train_detector.py) so the detector does not learn "fielder = background".
"""
from __future__ import annotations

import shutil
from pathlib import Path

import imagehash
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/public/roboflow"
OUT = ROOT / "data/det"
CLASSES = ["batter", "wicketkeeper", "umpire", "other"]

MAP = {
    "batsman": "batter", "batsmen": "batter",
    "wicket keeper": "wicketkeeper", "wicketkeeper": "wicketkeeper", "wicket-keeper": "wicketkeeper",
    "keeper": "wicketkeeper",
    "umpire": "umpire",
    "bowler": "other", "fielder": "other", "players": "other",
}
# datasets whose annotators did not label fielders -> pseudo-label completion needed
NEEDS_COMPLETION = {"cricket-players-mugu4", "cricket_player_detection-uvr6z", "cricket_players_detection"}
HAMMING = 6


def convert(ds_dir: Path):
    names = yaml.safe_load(open(ds_dir / "data.yaml"))["names"]
    for split_src, split_dst in (("train", "train"), ("valid", "val"), ("test", "val")):
        img_dir = ds_dir / split_src / "images"
        if not img_dir.exists():
            continue
        for img in sorted(img_dir.glob("*.jpg")):
            lbl = ds_dir / split_src / "labels" / (img.stem + ".txt")
            lines = []
            if lbl.exists():
                for ln in lbl.read_text().splitlines():
                    parts = ln.split()
                    if len(parts) != 5:
                        continue  # skip polygons / malformed
                    cname = MAP.get(names[int(parts[0])].strip().lower())
                    if cname is None:
                        continue
                    lines.append(" ".join([str(CLASSES.index(cname))] + parts[1:]))
            yield split_dst, img, lines


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    items = []
    for ds in sorted(p for p in SRC.iterdir() if p.is_dir()):
        for split, img, lines in convert(ds):
            items.append(dict(ds=ds.name, split=split, img=img, lines=lines,
                              hash=imagehash.phash(Image.open(img).convert("RGB"))))
    val_hashes = [it["hash"] for it in items if it["split"] == "val"]
    kept, dropped_leak, dropped_dup = [], 0, 0
    seen_train = []
    for it in items:
        if it["split"] == "train":
            if any(it["hash"] - h <= HAMMING for h in val_hashes):
                dropped_leak += 1
                continue
            if any(it["hash"] - h <= HAMMING for h in seen_train):
                dropped_dup += 1
                continue
            seen_train.append(it["hash"])
        kept.append(it)
    completion = []
    stats = {}
    for it in kept:
        name = f"{it['ds']}__{it['img'].stem}"
        di = OUT / "images" / it["split"]
        dl = OUT / "labels" / it["split"]
        di.mkdir(parents=True, exist_ok=True)
        dl.mkdir(parents=True, exist_ok=True)
        shutil.copy(it["img"], di / f"{name}.jpg")
        (dl / f"{name}.txt").write_text("\n".join(it["lines"]) + ("\n" if it["lines"] else ""))
        if it["ds"] in NEEDS_COMPLETION:
            completion.append(f"{it['split']}/{name}.jpg")
        for ln in it["lines"]:
            key = (it["split"], CLASSES[int(ln.split()[0])])
            stats[key] = stats.get(key, 0) + 1
    (OUT / "needs_completion.txt").write_text("\n".join(completion) + "\n")
    yaml.safe_dump(dict(path=".", train="images/train", val="images/val",
                        names={i: c for i, c in enumerate(CLASSES)}), open(OUT / "data.yaml", "w"))
    n_tr = sum(1 for it in kept if it["split"] == "train")
    n_va = sum(1 for it in kept if it["split"] == "val")
    print(f"kept train={n_tr} val={n_va}; dropped {dropped_leak} train imgs duplicating val, "
          f"{dropped_dup} duplicate train imgs; {len(completion)} imgs need fielder completion")
    for k in sorted(stats):
        print(f"  {k[0]:5s} {k[1]:13s} {stats[k]}")


if __name__ == "__main__":
    main()
