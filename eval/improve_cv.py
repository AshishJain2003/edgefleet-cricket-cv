"""Error-fix round: paired grouped-CV comparison of candidate changes (TRAIN split only).

Candidates (see reports/metrics/improve_decision_rule.txt, written before this was run):
  V0   current model: hgb depth 2 on structured features (incl. ball), "balanced" class weights
  V1   V0 + zs_* zero-shot CLIP concept features
  V2   V1 with square-root class weights
  +off per-class decision offsets for wide and boundary, tuned by NESTED grouped CV
       (offsets for a fold are tuned only on the other folds' out-of-fold probabilities)

Same folds and seeds for every candidate; paired cluster bootstrap over source groups vs V0.
The test set is not read.

usage: python eval/improve_cv.py   (needs reports/metrics/event_features.csv with zs_* columns)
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
from cricketcv.event_model import CLASSES, oof_predict, shift_probs, tune_offsets  # noqa: E402

DROP_COLS = {"view_graphics", "dur_s", "first_pitch_shot_s"}  # same as train/train_event_clf.py
META = {"clip_id", "label", "split", "group"}
SEEDS = (0, 1, 2)


def macro(y, p):
    return f1_score(y, p, average="macro", labels=CLASSES, zero_division=0)


def nested_offsets(P, y, g, seed):
    """Predictions after decision offsets tuned on the other outer folds only."""
    pred = np.empty(len(y), dtype=object)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=100 + seed)
    used = []
    for tr, va in cv.split(P, y, g):
        b = tune_offsets(P[tr], y[tr])
        used.append(b.tolist())
        pred[va] = np.array(CLASSES)[shift_probs(P[va], b).argmax(1)]
    return pred.astype(str), used


def main():
    F = pd.read_csv(ROOT / "reports/metrics/event_features.csv")
    F = F[(F.split == "train") & (F.label != "hard_case")].reset_index(drop=True)
    y, g = F.label.values, F.group.values
    cols = [c for c in F.columns if c not in META and c not in DROP_COLS]
    assert any(c.startswith("zs_") for c in cols), "run train_event_clf.py --cv-only first (zs features)"
    base = {"model": "hgb", "feats": "struct", "depth": 2}
    variants = {
        "V0": ([c for c in cols if not c.startswith("zs_")], base),
        "V1": (cols, base),
        "V2": (cols, dict(base, cw="sqrt")),
    }
    preds, offsets_used = {}, {}
    for name, (cs, cfg) in variants.items():
        X = F[cs].values.astype(np.float32)
        Ps = [oof_predict(cfg, X, y, g, len(cs), 0, seed=s)[0] for s in SEEDS]
        preds[name] = [np.array(CLASSES)[P.argmax(1)] for P in Ps]
        off = [nested_offsets(P, y, g, s) for P, s in zip(Ps, SEEDS)]
        preds[name + "+off"] = [o[0] for o in off]
        offsets_used[name + "+off"] = [o[1] for o in off]
        print(name, "done", flush=True)

    res = {}
    for name, P in preds.items():
        res[name] = dict(
            macro_f1_mean=float(np.mean([macro(y, p) for p in P])),
            macro_f1_per_seed=[float(macro(y, p)) for p in P],
            accuracy_mean=float(np.mean([(p == y).mean() for p in P])),
            per_class_f1_seed0=dict(zip(CLASSES, f1_score(y, P[0], average=None, labels=CLASSES,
                                                          zero_division=0).round(3).tolist())),
            confusion_seed0=confusion_matrix(y, P[0], labels=CLASSES).tolist())
    rng = np.random.default_rng(0)
    ug = np.unique(g)
    idx_of = {k: np.where(g == k)[0] for k in ug}
    boots = [np.concatenate([idx_of[k] for k in rng.choice(ug, len(ug), replace=True)]) for _ in range(2000)]
    for name in preds:
        if name == "V0":
            continue
        d = np.array([np.mean([macro(y[i], a[i]) - macro(y[i], b[i]) for a, b in zip(preds[name], preds["V0"])])
                      for i in boots])
        res[name]["vs_V0"] = dict(diff_mean=res[name]["macro_f1_mean"] - res["V0"]["macro_f1_mean"],
                                  ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                                  p_diff_le_0=float((d <= 0).mean()))
    eligible = [n for n in res if n != "V0" and res[n]["vs_V0"]["ci95"][0] > 0]
    chosen = max(eligible, key=lambda n: res[n]["macro_f1_mean"]) if eligible else "V0"
    out = dict(n_train=int(len(y)), n_groups=int(len(ug)), classes=CLASSES, results=res,
               offsets_used=offsets_used, eligible=eligible, chosen=chosen,
               rule="reports/metrics/improve_decision_rule.txt", note="TRAIN only; test untouched")
    json.dump(out, open(ROOT / "reports/metrics/improve_cv.json", "w"), indent=2)
    for n, r in res.items():
        print(f"{n:8s} macroF1={r['macro_f1_mean']:.3f} acc={r['accuracy_mean']:.3f} "
              f"{r['per_class_f1_seed0']} {r.get('vs_V0', '')}")
    print("eligible:", eligible, "chosen:", chosen)


if __name__ == "__main__":
    main()
