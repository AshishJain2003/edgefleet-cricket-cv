"""Model search for the delivery-outcome classifier (13 Dec rebuild), TRAIN split only.

Candidates combine
  feature sets : S   = current structured features (views, camera, players, ball, umpire signals)
                 SL  = S + lz_* ViT-L-14 concept features (time windows)
                 SLE = SL + ViT-L-14 context embedding (PCA inside folds)
  models       : low-capacity gradient boosting (depth 1/2/3), L2 logistic regression (C grid)
  structure    : one-stage 4-class, or two-stage (stage A 4-class on S for wide / leg bye; stage B
                 boundary-vs-normal on a richer set, trained on those clips only)
Selection: grouped 5-fold CV (StratifiedGroupKFold by match/series), seeds 0,1,2, macro-F1; the
simplest candidate within one standard error of the best is chosen (same rule as before).
The test split is never read here.

usage: python eval/model_search.py [--extract]   (--extract rebuilds cache/event_matrix.npz)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cricketcv.event_model import CLASSES, _fit, _proba_full, make_pipeline  # noqa: E402
from cricketcv.features import delivery_features, load_cache  # noqa: E402
from cricketcv.views import TrainedViewClassifier  # noqa: E402

DROP_COLS = {"view_graphics", "dur_s", "first_pitch_shot_s"}
MAT = ROOT / "cache/event_matrix.npz"
SEEDS = (0, 1, 2)
IB, IN = CLASSES.index("boundary"), CLASSES.index("no_event")


def extract():
    vc = TrainedViewClassifier(ROOT / "weights/view_clf.joblib")
    rows = list(csv.DictReader(open(ROOT / "data/clips/clips.csv")))
    for ext in sorted((ROOT / "data/clips").glob("external*.csv")):
        rows += [r for r in csv.DictReader(open(ext)) if r["split"] in ("train", "ext_test")]
    feats, eb, el, meta = [], [], [], []
    for r in rows:
        if r["label"] in ("skip", "replay"):
            continue
        d = ROOT / "cache/clips" / r["clip_id"]
        if not (d / "meta.json").exists():
            continue
        f, e, x = delivery_features(load_cache(d), vc)
        feats.append(f)
        eb.append(e)
        el.append(x["emb_l14"] if x["emb_l14"] is not None else np.full(1536, np.nan, np.float32))
        meta.append({k: r[k] for k in ("clip_id", "label", "sublabel", "split", "group")})
    F = pd.DataFrame(feats)
    M = pd.DataFrame(meta)
    F.assign(**{k: M[k] for k in M.columns}).to_csv(ROOT / "reports/metrics/event_features.csv", index=False)
    np.savez(MAT, emb_b32=np.stack(eb), emb_l14=np.stack(el))
    print("extracted", len(F), "clips;", int(np.isnan(np.stack(el)[:, 0]).sum()), "without l14")


def load():
    F = pd.read_csv(ROOT / "reports/metrics/event_features.csv")
    z = np.load(MAT)
    return F, z["emb_b32"], z["emb_l14"]


def cols_for(F, name):
    meta = {"clip_id", "label", "sublabel", "split", "group"}
    base = [c for c in F.columns if c not in meta and c not in DROP_COLS
            and not c.startswith("zs_") and not c.startswith("lz_")]
    if name == "S":
        return base
    return base + [c for c in F.columns if c.startswith("lz_")]


def matrix(F, E, name):
    cs = cols_for(F, name)
    X = F[cs].values.astype(np.float32)
    if name == "SLE":
        return np.concatenate([X, np.nan_to_num(E)], 1), len(cs), E.shape[1]
    return X, len(cs), 0


def model_cfgs():
    for d in (1, 2, 3):
        yield {"model": "hgb", "depth": d}
    for C in (0.03, 0.1, 0.3):
        yield {"model": "logreg", "C": C}


def complexity(c):
    """for the one-standard-error rule: fewer features / one stage / shallower first"""
    fs = {"S": 0, "SL": 1, "SLE": 2}
    a = c["A"]
    b = c.get("B")
    return (fs[a["fs"]] + (fs[b["fs"]] + 0.5 if b else 0), a["model"] != "logreg", a.get("depth", 0),
            -a.get("C", 0))


def candidates():
    for fs in ("S", "SL", "SLE"):
        for m in model_cfgs():
            yield {"A": dict(m, fs=fs)}
    for fsB in ("SL", "SLE"):
        for m in model_cfgs():
            yield {"A": {"model": "hgb", "depth": 2, "fs": "S"}, "B": dict(m, fs=fsB)}


def _pipe(cfg, nS, nE):
    c = {k: v for k, v in cfg.items() if k != "fs"}
    return make_pipeline(feats="all" if nE else "struct", n_struct=nS, n_clip=nE, **c)


def oof(cand, F, E, y, g, seed):
    XA, nSA, nEA = matrix(F, E, cand["A"]["fs"])
    B = cand.get("B")
    if B:
        XB, nSB, nEB = matrix(F, E, B["fs"])
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    P = np.zeros((len(y), 4))
    for tr, va in cv.split(XA, y, g):
        pa = _pipe(cand["A"], nSA, nEA)
        _fit(pa, XA[tr], y[tr])
        p = _proba_full(pa, XA[va])
        if B:
            bn = tr[np.isin(y[tr], ["boundary", "no_event"])]
            pb = _pipe(B, nSB, nEB)
            _fit(pb, XB[bn], y[bn])
            q = pb.predict_proba(XB[va])[:, list(pb.classes_).index("boundary")]
            rest = p[:, IB] + p[:, IN]
            p = p.copy()
            p[:, IB], p[:, IN] = rest * q, rest * (1 - q)
        P[va] = p
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    a = ap.parse_args()
    if a.extract or not MAT.exists():
        extract()
    F, _, EL = load()
    tr = ((F.split == "train") & (F.label != "hard_case")).values
    F, E = F[tr].reset_index(drop=True), EL[tr]
    y, g = F.label.values, F.group.values
    table = []
    for cand in candidates():
        f1s, accs = [], []
        for s in SEEDS:
            P = oof(cand, F, E, y, g, s)
            pred = np.array(CLASSES)[P.argmax(1)]
            f1s.append(f1_score(y, pred, average="macro", labels=CLASSES, zero_division=0))
            accs.append(float((pred == y).mean()))
        row = dict(cand=cand, macro_f1=float(np.mean(f1s)), macro_f1_sd=float(np.std(f1s)),
                   accuracy=float(np.mean(accs)),
                   per_class_f1_seed0=dict(zip(CLASSES, f1_score(
                       y, np.array(CLASSES)[oof(cand, F, E, y, g, 0).argmax(1)], average=None, labels=CLASSES,
                       zero_division=0).round(3).tolist())))
        table.append(row)
        print(f"{json.dumps(cand):90s} F1={row['macro_f1']:.3f}±{row['macro_f1_sd']:.3f} acc={row['accuracy']:.3f}",
              flush=True)
    table.sort(key=lambda r: -r["macro_f1"])
    best = table[0]
    # one-standard-error rule over seeds x folds is approximated with the seed sd of the best
    within = [r for r in table if r["macro_f1"] >= best["macro_f1"] - max(best["macro_f1_sd"], 0.01)]
    chosen = sorted(within, key=lambda r: complexity(r["cand"]))[0]
    out = dict(n_train=int(len(y)), n_groups=int(len(set(g))), table=table, best=best, chosen=chosen,
               note="TRAIN only, grouped CV; test untouched")
    json.dump(out, open(ROOT / "reports/metrics/model_search.json", "w"), indent=2)
    print("\nBEST  ", best["cand"], round(best["macro_f1"], 3), round(best["accuracy"], 3))
    print("CHOSEN", chosen["cand"], round(chosen["macro_f1"], 3), round(chosen["accuracy"], 3),
          chosen["per_class_f1_seed0"])


if __name__ == "__main__":
    main()
