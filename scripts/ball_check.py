"""Check the ball detector + tracker on held-out TEST footage (never used to train it).

Writes:
  reports/metrics/ball_test_coverage.json   per-delivery coverage: how often a ball path is found in the
                                            delivery shot, track length, by label
  reports/figures/ball_check_points.jpg     random tracked ball points (crops), for a visual precision check
  reports/figures/ball_check_tracks.jpg     one frame per sampled delivery with its whole ball path drawn,
                                            for a visual check of the path itself
  reports/metrics/ball_check_sample.csv     what was sampled (so the visual verdicts can be recorded)

usage: python scripts/ball_check.py [--points 48] [--tracks 16] [--seed 0]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cricketcv.features import delivery_features, load_cache  # noqa: E402
from cricketcv.views import TrainedViewClassifier  # noqa: E402


def read_frame(video: Path, frame: int):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, img = cap.read()
    cap.release()
    return img if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, default=48)
    ap.add_argument("--tracks", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    view_clf = TrainedViewClassifier(ROOT / "weights/view_clf.joblib")
    clips = [r for r in csv.DictReader(open(ROOT / "data/clips/clips.csv"))
             if r["split"] == "test" and r["label"] not in ("skip", "replay", "hard_case")]
    rows, pts, trks = [], [], []
    for r in clips:
        d = ROOT / "cache/clips" / r["clip_id"]
        if not (d / "ball_raw.parquet").exists():
            continue
        c = load_cache(d)
        f, _, ex = delivery_features(c, view_clf)
        tr = ex["ball_track"]
        a0, b0 = ex["first_pitch_shot"]
        real = tr[(tr.frame >= a0) & (tr.frame < b0) & (~tr.interp.astype(bool))] if len(tr) else tr
        rows.append(dict(clip_id=r["clip_id"], label=r["label"], has_pitch_shot=b0 > a0,
                         ball_seen=f["ball_seen"], ball_track_s=f["ball_track_s"], n_points=len(real)))
        for _, p in real.iterrows():
            pts.append((r["clip_id"], int(p.frame), float(p.x), float(p.y), float(p.conf)))
        if len(real) >= 3:
            trks.append((r["clip_id"], r["label"], real, float(c["meta"].get("fps", 25))))
    R = pd.DataFrame(rows)
    if R.empty:
        sys.exit("no test clip has ball_raw.parquet yet: run the Kaggle ball pass first")
    has = R[R.has_pitch_shot]
    cov = dict(
        n_test_deliveries_with_ball_pass=int(len(R)),
        n_with_pitch_view_shot=int(len(has)),
        frac_with_ball_path=float((has.n_points >= 3).mean()),
        median_track_s=float(has.ball_track_s.median()),
        median_ball_seen=float(has.ball_seen.median()),
        by_label={lab: dict(n=int(len(g)), frac_with_ball_path=float((g.n_points >= 3).mean()),
                            median_track_s=float(g.ball_track_s.median()))
                  for lab, g in has.groupby("label")},
    )
    (ROOT / "reports/metrics").mkdir(parents=True, exist_ok=True)
    json.dump(cov, open(ROOT / "reports/metrics/ball_test_coverage.json", "w"), indent=2)
    print(json.dumps(cov, indent=2))

    fig = ROOT / "reports/figures"
    fig.mkdir(parents=True, exist_ok=True)
    sample = []
    # 1) random tracked points -> 96 px crops (upscaled), numbered, 8 per row
    idx = rng.choice(len(pts), size=min(a.points, len(pts)), replace=False) if pts else []
    tiles = []
    for n, i in enumerate(sorted(idx, key=lambda k: pts[k][:2])):
        cid, fr, x, y, conf = pts[i]
        img = read_frame(ROOT / "data/clips" / f"{cid}.mp4", fr)
        if img is None:
            continue
        h, w = img.shape[:2]
        s = 48
        x0, y0 = int(np.clip(x - s, 0, w - 2 * s)), int(np.clip(y - s, 0, h - 2 * s))
        crop = cv2.resize(img[y0:y0 + 2 * s, x0:x0 + 2 * s], (192, 192), interpolation=cv2.INTER_CUBIC)
        cx, cy = int((x - x0) * 2), int((y - y0) * 2)
        cv2.circle(crop, (cx, cy), 16, (0, 255, 255), 1)
        cv2.putText(crop, f"{n} {conf:.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(crop)
        sample.append(dict(kind="point", n=n, clip_id=cid, frame=fr, x=round(x, 1), y=round(y, 1),
                           conf=round(conf, 3)))
    if tiles:
        while len(tiles) % 8:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(fig / "ball_check_points.jpg"),
                    np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))
    # 2) sampled deliveries: frame at the middle of the path, whole path drawn
    sel = rng.choice(len(trks), size=min(a.tracks, len(trks)), replace=False) if trks else []
    tiles = []
    for n, i in enumerate(sel):
        cid, lab, t, fps = trks[i]
        mid = int(t.frame.values[len(t) // 2])
        img = read_frame(ROOT / "data/clips" / f"{cid}.mp4", mid)
        if img is None:
            continue
        # only the path within +-0.5 s of the shown frame: broadcast cameras zoom and pan during a shot,
        # so pixel positions from further away do not line up with this frame
        w = t[(t.frame - mid).abs() <= 0.5 * fps]
        xy = np.c_[w.x.values, w.y.values].astype(int)
        cv2.polylines(img, [xy.reshape(-1, 1, 2)], False, (0, 255, 255), 2)
        for (x, y) in xy:
            cv2.circle(img, (int(x), int(y)), 3, (0, 0, 255), -1)
        cv2.putText(img, f"{n} {cid} {lab} pts={len(w)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 255), 2)
        tiles.append(cv2.resize(img, (640, 360)))
        sample.append(dict(kind="track", n=n, clip_id=cid, frame=mid, x="", y="", conf=""))
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(fig / "ball_check_tracks.jpg"),
                    np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
    pd.DataFrame(sample).to_csv(ROOT / "reports/metrics/ball_check_sample.csv", index=False)
    print("points", len(pts), "sampled", len(idx), "| tracks", len(trks), "sampled", len(sel))


if __name__ == "__main__":
    main()
