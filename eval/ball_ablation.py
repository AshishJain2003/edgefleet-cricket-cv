"""Paired CV comparison: outcome model with vs without the ball_* features (TRAIN split only).

Uses the configuration chosen by train_event_clf.py in both variants (struct features, depth-2 boosting),
the same StratifiedGroupKFold folds (grouped by match/source) and the same seeds, then a cluster bootstrap
over groups of the macro-F1 difference. The test set is not read.

usage: python eval/ball_ablation.py   (needs reports/metrics/event_features.csv from a run with ball caches)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cricketcv.event_model import CLASSES, oof_predict  # noqa: E402

DROP_COLS = {"view_graphics", "dur_s", "first_pitch_shot_s"}  # same as train/train_event_clf.py
CFG = {"model": "hgb", "feats": "struct", "depth": 2}
META = {"clip_id", "label", "split", "group"}


def macro(y, p, labels=CLASSES):
    return f1_score(y, p, average="macro", labels=labels, zero_division=0)


NO_LB = [c for c in CLASSES if c != "leg_bye"]  # leg bye has 6 train clips: one hit moves macro-F1 by ~0.03


def main():
    F = pd.read_csv(ROOT / "reports/metrics/event_features.csv")
    F = F[(F.split == "train") & (F.label != "hard_case")].reset_index(drop=True)
    y, g = F.label.values, F.group.values
    cols = [c for c in F.columns if c not in META and c not in DROP_COLS and not c.startswith("zs_")]
    variants = {"with_ball": cols, "without_ball": [c for c in cols if not c.startswith("ball_")]}
    preds = {}
    for name, cs in variants.items():
        X = F[cs].values.astype(np.float32)
        preds[name] = [np.array(CLASSES)[oof_predict(CFG, X, y, g, len(cs), 0, seed=s)[0].argmax(1)]
                       for s in (0, 1, 2)]
    res = {name: dict(macro_f1_per_seed=[float(macro(y, p)) for p in P],
                      accuracy_per_seed=[float((p == y).mean()) for p in P],
                      per_class_f1_seed0=dict(zip(CLASSES, f1_score(y, P[0], average=None, labels=CLASSES,
                                                                    zero_division=0).round(3).tolist())))
           for name, P in preds.items()}
    # cluster bootstrap over groups (matches / series), paired: same resampled clips for both variants
    rng = np.random.default_rng(0)
    ug = np.unique(g)
    idx_of = {k: np.where(g == k)[0] for k in ug}
    diffs, diffs3 = [], []
    for _ in range(2000):
        idx = np.concatenate([idx_of[k] for k in rng.choice(ug, len(ug), replace=True)])
        pairs = list(zip(preds["with_ball"], preds["without_ball"]))
        diffs.append(np.mean([macro(y[idx], a[idx]) - macro(y[idx], b[idx]) for a, b in pairs]))
        diffs3.append(np.mean([macro(y[idx], a[idx], NO_LB) - macro(y[idx], b[idx], NO_LB) for a, b in pairs]))
    diffs, diffs3 = np.array(diffs), np.array(diffs3)
    for name, P in preds.items():
        res[name]["macro_f1_3class_per_seed"] = [float(macro(y, p, NO_LB)) for p in P]
    mean_diff = float(np.mean([r - s for r, s in zip(res["with_ball"]["macro_f1_per_seed"],
                                                       res["without_ball"]["macro_f1_per_seed"])]))
    out = dict(config=CFG, n_train=int(len(y)), n_groups=int(len(ug)), variants=res,
               macro_f1_diff_mean=mean_diff,
               bootstrap_95ci=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
               bootstrap_p_diff_le_0=float((diffs <= 0).mean()),
               macro_f1_3class_diff_mean=float(np.mean(np.array(res["with_ball"]["macro_f1_3class_per_seed"])
                                                       - np.array(res["without_ball"]["macro_f1_3class_per_seed"]))),
               bootstrap_3class_95ci=[float(np.percentile(diffs3, 2.5)), float(np.percentile(diffs3, 97.5))],
               bootstrap_3class_p_diff_le_0=float((diffs3 <= 0).mean()),
               note="paired grouped-CV comparison on TRAIN only; test untouched")
    json.dump(out, open(ROOT / "reports/metrics/ball_ablation.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
