"""How often is an umpire's two-arms-out (wide) pose actually visible in the TRAIN delivery clips?

For every TRAIN clip: umpire-role tracks only (same fused roles as the features), frames where both
arms are measurable; longest run of frames with BOTH arm angles in 60-120 deg from the torso's
down direction (a loose "arms out sideways" test, looser than the wide rule itself).
Writes reports/metrics/umpire_signal_coverage.json. Test clips are not read.

usage: python eval/umpire_signal_coverage.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cricketcv.features import assign_roles, load_cache, shot_views  # noqa: E402
from cricketcv.pose_signals import frame_features  # noqa: E402
from cricketcv.views import TrainedViewClassifier  # noqa: E402


def main():
    vc = TrainedViewClassifier(ROOT / "weights/view_clf.joblib")
    rows = []
    for f in ("clips.csv", "external.csv", "external_lcric.csv"):
        rows += [r for r in csv.DictReader(open(ROOT / "data/clips" / f))
                 if r["split"] == "train" and r["label"] in ("wide", "no_event", "boundary", "leg_bye")]
    out = []
    for r in rows:
        d = ROOT / "cache/clips" / r["clip_id"]
        if not (d / "meta.json").exists():
            continue
        c = load_cache(d)
        views = shot_views(c, vc)
        roles = assign_roles(c, views)
        ang = []
        for i, (_, t) in enumerate(c["kp_index"]):
            if roles.get(int(t), ("",))[0] != "Umpire":
                continue
            ff = frame_features(c["kps"][i])
            if ff is not None and not (np.isnan(ff["l_ang"]) or np.isnan(ff["r_ang"])):
                ang.append(min(ff["l_ang"], ff["r_ang"]))
        run = best = 0
        for a in ang:
            run = run + 1 if 60 <= a <= 120 else 0
            best = max(best, run)
        out.append(dict(label=r["label"], umpire_closeup=any(v[0] == "umpire_closeup" for v in views),
                        both_arms_measured=len(ang) > 0, arms_out_run=best))
    D = pd.DataFrame(out)
    res = {lab: dict(n=int(len(g)), with_umpire_closeup=float(g.umpire_closeup.mean()),
                     with_both_arms_measured=float(g.both_arms_measured.mean()),
                     arms_out_ge5_frames=float((g.arms_out_run >= 5).mean()),
                     arms_out_ge8_frames=float((g.arms_out_run >= 8).mean()))
           for lab, g in D.groupby("label")}
    json.dump(res, open(ROOT / "reports/metrics/umpire_signal_coverage.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
