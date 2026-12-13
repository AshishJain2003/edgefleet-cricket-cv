"""Role evaluation by visual verification on held-out TEST-match frames.

For each test-match delivery clip, one frame is taken 0.5 s into its main pitch-view shot (before
the ball is bowled, when all five roles are normally on screen). Predicted boxes are drawn with
index numbers and written to contact sheets plus a CSV. A reviewer then records, for each frame,
the box index of the true Striker, Non-Striker, Wicketkeeper and bowler's-end Umpire (or -1 if not
visible), in reports/metrics/role_review_gt.csv. `--score` computes per-role precision / recall.

usage: python eval/role_review.py --make      # sheets + predictions
       python eval/role_review.py --score     # after filling role_review_gt.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cricketcv.features import assign_roles, load_cache, shot_views  # noqa: E402
from cricketcv.render import ROLE_COLORS  # noqa: E402
from cricketcv.views import TrainedViewClassifier  # noqa: E402

OUT = ROOT / "reports/role_review"
ROLES = ["Striker", "Non-Striker", "Wicketkeeper", "Umpire"]


def make(max_frames=48):
    vc = TrainedViewClassifier(ROOT / "weights/view_clf.joblib")
    clips = [r for r in csv.DictReader(open(ROOT / "data/clips/clips.csv"))
             if r["split"] == "test" and r["group"].startswith("m")]
    OUT.mkdir(parents=True, exist_ok=True)
    preds, tiles = [], []
    for r in clips:
        d = ROOT / "cache/clips" / r["clip_id"]
        if not (d / "meta.json").exists():
            continue
        c = load_cache(d)
        views = shot_views(c, vc)
        sid = next((i for i, v in enumerate(views) if v[0] == "pitch_view"), None)
        if sid is None:
            continue
        a, b = c["shots"][sid]
        f = min(b - 1, a + int(0.5 * c["meta"]["fps"]))
        roles = assign_roles(c, views)
        dets = c["dets"][(c["dets"].frame == f) & (c["dets"].track_id >= 0)]
        cap = cv2.VideoCapture(str(ROOT / "data/clips" / f"{r['clip_id']}.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        for k, q in enumerate(dets.itertuples()):
            role, conf = roles.get(int(q.track_id), ("Other Person", 0.0))
            col = ROLE_COLORS.get(role, (200, 200, 200))
            cv2.rectangle(img, (int(q.x1), int(q.y1)), (int(q.x2), int(q.y2)), col, 2)
            cv2.putText(img, f"{k}:{role[:6]}", (int(q.x1), max(12, int(q.y1) - 4)), 0, 0.5, (0, 0, 0), 3)
            cv2.putText(img, f"{k}:{role[:6]}", (int(q.x1), max(12, int(q.y1) - 4)), 0, 0.5, col, 1)
            preds.append(dict(sample=len(tiles), clip_id=r["clip_id"], frame=f, box=k, track_id=int(q.track_id),
                              role=role, role_conf=round(float(conf), 3)))
        cv2.putText(img, f"#{len(tiles)}", (10, 40), 0, 1.2, (0, 0, 0), 5)
        cv2.putText(img, f"#{len(tiles)}", (10, 40), 0, 1.2, (0, 255, 255), 2)
        tiles.append(cv2.resize(img, (800, 450)))
        if len(tiles) >= max_frames:
            break
    for s in range(0, len(tiles), 4):
        ch = tiles[s:s + 4]
        while len(ch) < 4:
            ch.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(OUT / f"sheet{s // 4:02d}.jpg"), np.vstack([np.hstack(ch[:2]), np.hstack(ch[2:])]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    with open(OUT / "predictions.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(preds[0].keys()))
        w.writeheader()
        w.writerows(preds)
    print(f"{len(tiles)} frames, {len(preds)} boxes -> {OUT}")


def score():
    """Per-role precision/recall from reports/metrics/role_review_verdicts.csv (one verdict per role per frame)."""
    rows = list(csv.DictReader(open(ROOT / "reports/metrics/role_review_verdicts.csv")))
    res = {}
    for role in ROLES:
        tp = sum(r[role] == "ok" for r in rows)
        fn = sum(r[role] in ("miss", "wrong") for r in rows)
        fp = sum(r[role] in ("wrong", "fp") for r in rows) + sum(r["extra_fp"] == role for r in rows)
        res[role] = dict(tp=tp, fp=fp, fn=fn, precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
                         not_judgeable=sum(r[role] in ("unk", "na") for r in rows))
        print(f"{role:13s} P={res[role]['precision']:.3f} R={res[role]['recall']:.3f}  (tp={tp} fp={fp} fn={fn})")
    json.dump(dict(n_frames=len(rows), protocol="visual verification of held-out test-match frames",
                   per_role=res), open(ROOT / "reports/metrics/roles_test.json", "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.make:
        make()
    if a.score:
        score()
