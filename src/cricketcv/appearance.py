"""Colour-independent appearance cue for person tracks: frozen CLIP zero-shot on person crops.

Why: the fine-tuned detector learned umpires mostly from white/black/red shirts. In footage where
umpires wear an unseen colour (e.g. pink), it labels them batter/other. CLIP, prompted with
*equipment* (wide-brimmed hat vs helmet + pads + bat vs big keeping gloves), is not tied to kit
colour. The two experts are combined per track as a product (no tuned weights) in roles.py.

Pass "1b": reads the clip and cached boxes, samples up to `per_track` crops per track, writes
<cache>/track_clip.json  {track_id: [p_batter, p_wicketkeeper, p_umpire, p_other]}.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .roles import APPEARANCE

PROMPTS = {
    "batter": ["a cricket batsman wearing a helmet and leg pads holding a bat",
               "a cricket batter in batting pads and helmet"],
    "wicketkeeper": ["a cricket wicketkeeper crouching wearing big gloves and pads"],
    "umpire": ["a cricket umpire wearing a wide-brimmed hat and no pads",
               "a cricket umpire standing still with a hat"],
    "other": ["a cricket fielder or bowler in team uniform without pads or helmet",
              "a cricket bowler running in to bowl"],
}


class CropAppearance:
    def __init__(self, embedder):
        self.emb = embedder
        T = np.stack([embedder.embed_texts(PROMPTS[k]).mean(0) for k in APPEARANCE])
        self.T = T / np.linalg.norm(T, axis=1, keepdims=True)

    def probs(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, len(APPEARANCE)))
        E = self.emb.embed_images(crops)
        z = 100.0 * E @ self.T.T
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(1, keepdims=True)

    def run(self, video: str | Path, cache_dir: str | Path, per_track: int = 6, min_h: int = 40) -> dict:
        cache_dir = Path(cache_dir)
        meta = json.load(open(cache_dir / "meta.json"))
        dets = pd.read_parquet(cache_dir / "dets.parquet")
        dets = dets[(dets.track_id >= 0) & ((dets.y2 - dets.y1) >= min_h)]
        want: dict[int, list] = {}
        for tid, g in dets.groupby("track_id"):
            g = g.sort_values("frame")
            idx = np.linspace(0, len(g) - 1, min(per_track, len(g))).round().astype(int)
            for r in g.iloc[np.unique(idx)].itertuples():
                want.setdefault(int(r.frame), []).append((int(tid), r.x1, r.y1, r.x2, r.y2))
        crops, owners = [], []
        cap = cv2.VideoCapture(str(video))
        start = int(meta.get("start", 0))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        f = start
        last = max(want) if want else -1
        while f <= last:
            ok, fr = cap.read()
            if not ok:
                break
            for tid, x1, y1, x2, y2 in want.get(f, []):
                w, h = x2 - x1, y2 - y1
                X1, Y1 = int(max(0, x1 - 0.2 * w)), int(max(0, y1 - 0.08 * h))
                X2, Y2 = int(min(fr.shape[1], x2 + 0.2 * w)), int(min(fr.shape[0], y2 + 0.08 * h))
                if X2 > X1 and Y2 > Y1:
                    crops.append(fr[Y1:Y2, X1:X2])
                    owners.append(tid)
            f += 1
        cap.release()
        P = self.probs(crops)
        out = {}
        for tid in set(owners):
            m = np.array(owners) == tid
            out[int(tid)] = P[m].mean(0).round(4).tolist()
        json.dump(out, open(cache_dir / "track_clip.json", "w"))
        return out
