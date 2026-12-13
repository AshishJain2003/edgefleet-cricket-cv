"""Error-fix round 2: two-stage model H vs the current model V0 (TRAIN split only, paired grouped CV).

Stage A (V0 features, 4 classes) -> P(wide), P(leg_bye), P(rest); stage B (V0 + zs_* features,
boundary vs no-event, trained on those clips only) splits P(rest). Same folds/seeds as oof_predict.
The test set is not read. Rule: reports/metrics/improve_decision_rule.txt (round 2).

usage: python eval/improve_cv2.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cricketcv.event_model import CLASSES, _fit, _proba_full, make_pipeline  # noqa: E402

DROP_COLS = {"view_graphics", "dur_s", "first_pitch_shot_s"}
META = {"clip_id", "label", "split", "group"}
SEEDS = (0, 1, 2)
CFG = {"model": "hgb", "feats": "struct", "depth": 2}
IB, IN = CLASSES.index("boundary"), CLASSES.index("no_event")


def macro(y, p):
    return f1_score(y, p, average="macro", labels=CLASSES, zero_division=0)


def two_stage_oof(XA, XB, y, g, seed):
    cv = StratifiedGroupKFold(n_splits=min(5, len(set(g))), shuffle=True, random_state=seed)
    pa, ph = np.zeros((len(y), 4)), np.zeros((len(y), 4))
    for tr, va in cv.split(XA, y, g):
        A = make_pipeline(n_struct=XA.shape[1], n_clip=0, **CFG)
        _fit(A, XA[tr], y[tr])
        p = _proba_full(A, XA[va])
        pa[va] = p
        bn = tr[np.isin(y[tr], ["boundary", "no_event"])]
        B = make_pipeline(n_struct=XB.shape[1], n_clip=0, **CFG)
        _fit(B, XB[bn], y[bn])
        pb = B.predict_proba(XB[va])[:, list(B.classes_).index("boundary")]
        rest = p[:, IB] + p[:, IN]
        q = p.copy()
        q[:, IB], q[:, IN] = rest * pb, rest * (1 - pb)
        ph[va] = q
    return pa, ph


def main():
    F = pd.read_csv(ROOT / "reports/metrics/event_features.csv")
    F = F[(F.split == "train") & (F.label != "hard_case")].reset_index(drop=True)
    y, g = F.label.values, F.group.values
    cols = [c for c in F.columns if c not in META and c not in DROP_COLS]
    v0 = [c for c in cols if not c.startswith("zs_")]
    XA, XB = F[v0].values.astype(np.float32), F[cols].values.astype(np.float32)
    preds = {"V0": [], "H": []}
    for s in SEEDS:
        pa, ph = two_stage_oof(XA, XB, y, g, s)
        preds["V0"].append(np.array(CLASSES)[pa.argmax(1)])
        preds["H"].append(np.array(CLASSES)[ph.argmax(1)])
    res = {n: dict(macro_f1_mean=float(np.mean([macro(y, p) for p in P])),
                   macro_f1_per_seed=[float(macro(y, p)) for p in P],
                   accuracy_mean=float(np.mean([(p == y).mean() for p in P])),
                   per_class_f1_seed0=dict(zip(CLASSES, f1_score(y, P[0], average=None, labels=CLASSES,
                                                                 zero_division=0).round(3).tolist())),
                   confusion_seed0=confusion_matrix(y, P[0], labels=CLASSES).tolist())
           for n, P in preds.items()}
    rng = np.random.default_rng(0)
    ug = np.unique(g)
    idx_of = {k: np.where(g == k)[0] for k in ug}
    d = []
    for _ in range(2000):
        i = np.concatenate([idx_of[k] for k in rng.choice(ug, len(ug), replace=True)])
        d.append(np.mean([macro(y[i], a[i]) - macro(y[i], b[i]) for a, b in zip(preds["H"], preds["V0"])]))
    d = np.array(d)
    res["H"]["vs_V0"] = dict(diff_mean=res["H"]["macro_f1_mean"] - res["V0"]["macro_f1_mean"],
                             ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                             p_diff_le_0=float((d <= 0).mean()))
    chosen = "H" if res["H"]["vs_V0"]["ci95"][0] > 0 else "V0"
    out = dict(n_train=int(len(y)), n_groups=int(len(ug)), results=res, chosen=chosen,
               rule="reports/metrics/improve_decision_rule.txt (round 2)", note="TRAIN only; test untouched")
    json.dump(out, open(ROOT / "reports/metrics/improve_cv2.json", "w"), indent=2)
    for n, r in res.items():
        print(f"{n:3s} macroF1={r['macro_f1_mean']:.3f} acc={r['accuracy_mean']:.3f} {r['per_class_f1_seed0']} "
              f"{r.get('vs_V0', '')}")
    print("conf H seed0", res["H"]["confusion_seed0"])
    print("chosen:", chosen)


if __name__ == "__main__":
    main()
