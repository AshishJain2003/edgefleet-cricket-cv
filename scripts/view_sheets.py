"""Make contact sheets of shot keyframes (middle frame of each shot) for labelling camera views.

usage: python scripts/view_sheets.py VIDEO_ID --every 3 --out DIR
Writes DIR/<video>_sheetNN.jpg with each tile captioned "<shot index>".
Labels are then written to data/manifests/view_labels.csv (video_id, shot_idx, view).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--every", type=int, default=3)
ap.add_argument("--offset", type=int, default=0)
ap.add_argument("--min-len-s", type=float, default=0.0)
ap.add_argument("--out", required=True)
ap.add_argument("--per-sheet", type=int, default=30)
a = ap.parse_args()

d = np.load(ROOT / f"cache/shots/{a.video}.npz")
fps = float(d["fps"])
st, en = d["starts"], d["ends"]
idx = [i for i in range(a.offset, len(st), a.every) if (en[i] - st[i]) / fps >= a.min_len_s]
cap = cv2.VideoCapture(str(ROOT / f"data/raw/{a.video}.mp4"))
tiles = []
for i in idx:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int((st[i] + en[i]) // 2))
    ok, fr = cap.read()
    if not ok:
        fr = np.zeros((180, 320, 3), np.uint8)
    fr = cv2.resize(fr, (320, 180))
    t = f"{i}"
    cv2.putText(fr, t, (4, 22), 0, 0.7, (0, 0, 0), 4)
    cv2.putText(fr, t, (4, 22), 0, 0.7, (0, 255, 255), 2)
    tiles.append(fr)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
for s in range(0, len(tiles), a.per_sheet):
    chunk = tiles[s:s + a.per_sheet]
    while len(chunk) % 6:
        chunk.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(chunk[r * 6:(r + 1) * 6]) for r in range(len(chunk) // 6)]
    p = out / f"{a.video}_sheet{s // a.per_sheet:02d}.jpg"
    cv2.imwrite(str(p), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(p, "shots", idx[s:s + a.per_sheet][0], "...", idx[s:s + a.per_sheet][-1])
sys.exit(0)
