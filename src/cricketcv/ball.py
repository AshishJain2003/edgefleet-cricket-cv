"""Cricket-ball detection, tracking and trajectory features.

Pass 1b-ball (GPU): `BallDetector.run` runs the fine-tuned single-class ball detector (weights/ball_best.pt)
on a clip and writes the top-K candidates per sampled frame to `<cache>/ball_raw.parquet`.

Pass 2 (CPU, cheap):
  * `track_ball`  links candidates into a ball path inside each camera shot: gating by distance from
    the predicted position, static false positives (logos, stumps tops) removed, short gaps interpolated.
  * `ball_features` describes the delivery's main pitch-view shot relative to the striker's box:
      ball_seen            fraction of sampled pitch-view frames with a tracked ball
      ball_track_s         longest continuous ball track (s)
      ball_lat_at_striker  |ball x - striker centre x| / striker width when the ball reaches the
                           striker (large => wide line)
      ball_pad_dist        closest distance of the ball to the striker's lower body (legs / pads),
                           in striker widths (0 => ball reached the pad region; leg-bye cue)
      ball_passed          1 if the ball travels on beyond the striker towards the keeper (not hit)
      ball_post_speed      ball speed after its closest approach to the striker (frame heights / s)
      ball_post_dy, ball_post_dx  mean direction after that point (hit back / square / beyond)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .video_io import iter_frames, probe

BALL_FEATURES = ["ball_seen", "ball_track_s", "ball_lat_at_striker", "ball_pad_dist", "ball_passed",
                 "ball_post_speed", "ball_post_dy", "ball_post_dx"]


class BallDetector:
    def __init__(self, weights: str, imgsz: int = 1280, conf: float = 0.08, max_det: int = 5,
                 device: str | None = None, classes: list | None = None):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.imgsz, self.conf, self.max_det, self.device = imgsz, conf, max_det, device
        self.classes = classes  # None for the single-class ball model

    def _predict(self, imgs):
        res = self.model.predict(imgs, imgsz=self.imgsz, conf=self.conf, max_det=self.max_det,
                                 device=self.device, classes=self.classes, verbose=False)
        return [r.boxes.data.cpu().numpy() if r.boxes is not None else np.zeros((0, 6)) for r in res]

    def run(self, video: str | Path, out_dir: str | Path, stride: int = 1, start: int = 0,
            end: int | None = None, batch: int = 16) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        rows, buf, idx = [], [], []

        def flush():
            for fi, det in zip(idx, self._predict(buf)):
                for x1, y1, x2, y2, cf, _ in det:
                    rows.append((fi, float(x1), float(y1), float(x2), float(y2), float(cf)))
            buf.clear()
            idx.clear()

        for fi, img in iter_frames(video, start, end):
            if (fi - start) % stride:
                continue
            buf.append(img)
            idx.append(fi)
            if len(buf) >= batch:
                flush()
        if buf:
            flush()
        df = pd.DataFrame(rows, columns=["frame", "x1", "y1", "x2", "y2", "conf"])
        df.to_parquet(out / "ball_raw.parquet", index=False)
        json.dump(dict(stride=stride, imgsz=self.imgsz, conf=self.conf), open(out / "ball_meta.json", "w"))
        return out


def load_ball(cache_dir: str | Path) -> tuple[pd.DataFrame | None, int]:
    p = Path(cache_dir) / "ball_raw.parquet"
    if not p.exists():
        return None, 1
    m = Path(cache_dir) / "ball_meta.json"
    stride = json.load(open(m)).get("stride", 1) if m.exists() else 1
    return pd.read_parquet(p), stride


def _remove_static(cands: pd.DataFrame, fps: float, W: float) -> pd.DataFrame:
    """Drop candidates that sit at (nearly) the same pixel for > 0.6 s: logos, stump tops, scoreboard dots."""
    if cands.empty:
        return cands
    cx = ((cands.x1 + cands.x2) / 2).values
    cy = ((cands.y1 + cands.y2) / 2).values
    tol = 0.004 * W
    keep = np.ones(len(cands), bool)
    fr = cands.frame.values
    for i in range(len(cands)):
        near = (np.abs(cx - cx[i]) < tol) & (np.abs(cy - cy[i]) < tol)
        if fr[near].max() - fr[near].min() > 0.6 * fps:
            keep[i] = False
    return cands[keep]


def track_ball(raw: pd.DataFrame | None, shots: list, fps: float, W: float, H: float,
               stride: int = 1, start_conf: float = 0.3) -> pd.DataFrame:
    """One ball position per sampled frame where a plausible ball path exists. Columns: frame, x, y, conf, interp."""
    cols = ["frame", "x", "y", "conf", "interp"]
    if raw is None or raw.empty:
        return pd.DataFrame(columns=cols)
    max_gap = max(2, int(0.4 * fps))
    out = []
    for a, b in shots:
        sc = _remove_static(raw[(raw.frame >= a) & (raw.frame < b)], fps, W)
        if sc.empty:
            continue
        tracks, cur = [], []
        last, vel = None, np.zeros(2)
        for fi, g in sc.groupby("frame"):
            pts = np.c_[(g.x1 + g.x2).values / 2, (g.y1 + g.y2).values / 2, g.conf.values]
            if last is not None and fi - last[0] <= max_gap:
                gap = fi - last[0]
                pred = np.array(last[1:3]) + vel * gap
                d = np.hypot(pts[:, 0] - pred[0], pts[:, 1] - pred[1])
                radius = max(0.06 * W, 2.5 * np.hypot(*vel) * gap)
                j = int(np.argmin(d))
                if d[j] <= radius:
                    p = pts[j]
                    vel = 0.5 * vel + 0.5 * (p[:2] - np.array(last[1:3])) / gap
                    last = (fi, p[0], p[1], p[2])
                    cur.append(last)
                    continue
            if len(cur) >= 3:
                tracks.append(cur)
            j = int(np.argmax(pts[:, 2]))
            if pts[j, 2] >= start_conf:
                last, vel, cur = (fi, pts[j, 0], pts[j, 1], pts[j, 2]), np.zeros(2), [(fi, pts[j, 0], pts[j, 1],
                                                                                         pts[j, 2])]
            else:
                last, vel, cur = None, np.zeros(2), []
        if len(cur) >= 3:
            tracks.append(cur)
        for t in tracks:
            t = np.array(t)
            for k in range(len(t)):
                out.append((int(t[k, 0]), t[k, 1], t[k, 2], t[k, 3], False))
                if k + 1 < len(t):  # interpolate short gaps for a smooth trail
                    f0, f1 = int(t[k, 0]), int(t[k + 1, 0])
                    if 1 < f1 - f0 <= 3 * stride:
                        for f in range(f0 + 1, f1):
                            w = (f - f0) / (f1 - f0)
                            out.append((f, (1 - w) * t[k, 1] + w * t[k + 1, 1],
                                        (1 - w) * t[k, 2] + w * t[k + 1, 2], 0.0, True))
    df = pd.DataFrame(out, columns=cols).sort_values("frame").drop_duplicates("frame")
    return df.reset_index(drop=True)


def ball_features(track: pd.DataFrame, fp: tuple[int, int], striker_box: np.ndarray | None,
                  fps: float, H: float, stride: int = 1) -> dict:
    f = {k: np.nan for k in BALL_FEATURES}
    a, b = fp
    n_sampled = max(1, (b - a) // max(1, stride))
    t = track[(track.frame >= a) & (track.frame < b) & (~track.interp.astype(bool))] if len(track) else track
    f["ball_seen"] = float(min(1.0, len(t) / n_sampled))
    if len(t) == 0:
        f["ball_track_s"] = 0.0
        return f
    fr = t.frame.values
    breaks = np.where(np.diff(fr) > 3 * max(1, stride))[0]
    segs = np.split(fr, breaks + 1)
    f["ball_track_s"] = float(max(s[-1] - s[0] for s in segs) / fps)
    if striker_box is None:
        return f
    x1, y1, x2, y2 = striker_box
    sw, sh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    xs, ys = t.x.values, t.y.values
    # distance to the striker's lower body (pads): box = lower 55 % of the striker box
    lx1, lx2, ly1, ly2 = x1, x2, y1 + 0.45 * sh, y2
    dx = np.maximum(0, np.maximum(lx1 - xs, xs - lx2))
    dy = np.maximum(0, np.maximum(ly1 - ys, ys - ly2))
    dist = np.hypot(dx, dy) / sw
    k = int(np.argmin(dist))
    f["ball_pad_dist"] = float(dist[k])
    # lateral line when the ball is level with the striker (vertical band of the striker box)
    band = (ys >= y1 - 0.25 * sh) & (ys <= y2 + 0.1 * sh)
    if band.any():
        f["ball_lat_at_striker"] = float(np.min(np.abs(xs[band] - cx)) / sw)
    # after the closest approach
    post = slice(k, len(t))
    if len(xs[post]) >= 2:
        dt = (fr[post][-1] - fr[post][0]) / fps + 1e-6
        f["ball_post_dx"] = float((xs[post][-1] - xs[post][0]) / H / dt)
        f["ball_post_dy"] = float((ys[post][-1] - ys[post][0]) / H / dt)
        steps = np.hypot(np.diff(xs[post]), np.diff(ys[post])) / H
        f["ball_post_speed"] = float(np.median(steps / (np.diff(fr[post]) / fps)))
    else:
        f["ball_post_dx"] = f["ball_post_dy"] = f["ball_post_speed"] = 0.0
    # behind-the-bowler view: the striker is at the far end (top); a ball that is not hit keeps
    # travelling "up" the image past the striker's feet towards the keeper
    f["ball_passed"] = float(np.any(ys[k:] < y1 + 0.2 * sh) and f["ball_post_dy"] <= 0)
    return f
