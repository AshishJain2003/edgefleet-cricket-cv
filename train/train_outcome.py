"""Train the rebuilt outcome model (chosen by eval/model_search.py) and evaluate it ONCE on the test split.

  1. read the candidate chosen by grouped CV (reports/metrics/model_search.json)
  2. out-of-fold probabilities on TRAIN (seed 0) -> temperature calibration, CV report, CV by source
  3. overfitting checks on TRAIN: train-vs-CV gap, label-shuffle test
  4. fit on all TRAIN clips (+ four-vs-six sub-model), save weights/event_model.joblib
  5. score the held-out TEST split once: macro-F1, accuracy, per class, confusion, baselines, by part

usage: python train/train_outcome.py [--permutations 20]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
from cricketcv.event_model import (CLASSES, FOUR_SIX_COLS, OutcomeModel, apply_temperature,  # noqa: E402
                                   fit_four_six, fit_temperature, rules_baseline)
from model_search import cols_for, load, oof  # noqa: E402


def source_of(group: str) -> str:
    p = group.split("_")[0]
    if p in ("hf", "kw", "lc"):
        return p
    return "frame_evidence" if re.fullmatch(r"w\d\d", p) else "own"


def ece(probs, y, bins=10):
    conf = probs.max(1)
    pred = np.array(CLASSES)[probs.argmax(1)]
    e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def mf1(y, p):
    return float(f1_score(y, p, average="macro", labels=CLASSES, zero_division=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--permutations", type=int, default=20)
    a = ap.parse_args()
    cand = json.load(open(ROOT / "reports/metrics/model_search.json"))["chosen"]["cand"]
    print("candidate:", cand)
    Fall, _, Eall = load()
    hard = (Fall.label == "hard_case").values
    tr = (Fall.split == "train").values & ~hard
    te = (Fall.split == "test").values & ~hard
    F, E = Fall[tr].reset_index(drop=True), Eall[tr]
    y, g = F.label.values, F.group.values
    cols_a = cols_for(F, cand["A"]["fs"])
    cols_b = cols_for(F, cand["B"]["fs"]) if cand.get("B") else None

    P = oof(cand, F, E, y, g, seed=0)
    T = fit_temperature(P, y)
    Pc = apply_temperature(P, T)
    cv_pred = np.array(CLASSES)[Pc.argmax(1)]
    print(classification_report(y, cv_pred, labels=CLASSES, zero_division=0))
    src = np.array([source_of(x) for x in g])
    cv_by_source = {s: dict(n=int((src == s).sum()), accuracy=float((cv_pred[src == s] == y[src == s]).mean()),
                            macro_f1=float(f1_score(y[src == s], cv_pred[src == s], average="macro",
                                                    labels=sorted(set(y[src == s])), zero_division=0)))
                    for s in sorted(set(src))}

    model = OutcomeModel(cand, cols_a, cols_b, T).fit(F, E, y)
    train_f1 = mf1(y, np.array(CLASSES)[model.proba_raw(F, E).argmax(1)])
    rng = np.random.default_rng(0)
    null = []
    for _ in range(a.permutations):
        yp = rng.permutation(y)
        null.append(mf1(yp, np.array(CLASSES)[oof(cand, F, E, yp, g, 0).argmax(1)]))
    cv_f1 = mf1(y, cv_pred)
    overfit = dict(train_macro_f1=train_f1, cv_macro_f1=cv_f1, gap=train_f1 - cv_f1,
                   permutation_null_mean=float(np.mean(null)) if null else None,
                   permutation_null_p95=float(np.percentile(null, 95)) if null else None,
                   permutation_p_value=float((1 + sum(n >= cv_f1 for n in null)) / (1 + len(null))) if null else None,
                   n_permutations=len(null))
    print("overfitting checks:", overfit)
    btr = (y == "boundary") & F.sublabel.isin(["four", "six"]).values
    model.fourSix = fit_four_six(F[btr], F.sublabel.values[btr])
    model.save(ROOT / "weights/event_model.joblib")

    res = dict(model="OutcomeModel (13 Dec rebuild)", chosen_cfg=cand, temperature=T, classes=CLASSES,
               cols_a=cols_a, cols_b=cols_b, n_train=int(tr.sum()), n_test=int(te.sum()),
               train_counts=pd.Series(y).value_counts().to_dict(),
               cv_train=dict(macro_f1=cv_f1, accuracy=float((cv_pred == y).mean()),
                             report=classification_report(y, cv_pred, labels=CLASSES, zero_division=0,
                                                          output_dict=True),
                             confusion=confusion_matrix(y, cv_pred, labels=CLASSES).tolist(),
                             ece_before=ece(P, y), ece_after=ece(Pc, y)),
               cv_by_source=cv_by_source, overfitting_checks=overfit)

    # ---------- held-out TEST, evaluated once
    Ft, Et = Fall[te].reset_index(drop=True), Eall[te]
    yt = Ft.label.values
    Pt = model.predict_proba(Ft, Et)
    pred = np.array(CLASSES)[Pt.argmax(1)]
    maj = pd.Series(y).mode()[0]
    rules = np.array([rules_baseline(Ft.iloc[i]) for i in range(len(Ft))])
    tsrc = np.array([source_of(x) for x in Ft.group.values])
    res["test"] = dict(
        macro_f1=mf1(yt, pred), accuracy=float((pred == yt).mean()), ece=ece(Pt, yt),
        report=classification_report(yt, pred, labels=CLASSES, zero_division=0, output_dict=True),
        confusion=confusion_matrix(yt, pred, labels=CLASSES).tolist(),
        baseline_majority_macro_f1=mf1(yt, [maj] * len(yt)), baseline_rules_macro_f1=mf1(yt, rules),
        per_clip=[dict(clip_id=c, label=t, pred=p_, conf=float(q.max()))
                  for c, t, p_, q in zip(Ft.clip_id.values, yt, pred, Pt)],
        by_part={part: dict(n=int(k.sum()), accuracy=float((pred[k] == yt[k]).mean()),
                            counts=pd.Series(yt[k]).value_counts().to_dict(),
                            confusion=confusion_matrix(yt[k], pred[k], labels=CLASSES).tolist())
                 for part, k in (("original_test", tsrc == "own"), ("wide_search_test", tsrc == "frame_evidence"))
                 if k.sum()},
        wide_vs_rest=classification_report(yt == "wide", pred == "wide", labels=[True], target_names=["wide"],
                                           zero_division=0, output_dict=True)["wide"])
    bte = (yt == "boundary") & Ft.sublabel.isin(["four", "six"]).values
    if bte.sum():
        fs = model.fourSix.predict(Ft[bte][FOUR_SIX_COLS].values)
        res["test"]["four_six_accuracy"] = float((fs == Ft.sublabel.values[bte]).mean())
        res["test"]["four_six_n"] = int(bte.sum())
    print("\nTEST (held-out matches):")
    print(classification_report(yt, pred, labels=CLASSES, zero_division=0))
    print("confusion rows=gt cols=pred", CLASSES)
    print(np.array(res["test"]["confusion"]))
    print("by part:", {k: (v["n"], round(v["accuracy"], 3)) for k, v in res["test"]["by_part"].items()})
    print(f"majority {res['test']['baseline_majority_macro_f1']:.3f} rules {res['test']['baseline_rules_macro_f1']:.3f}")
    json.dump(res, open(ROOT / "reports/metrics/event_classifier.json", "w"), indent=2,
              default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("saved weights/event_model.joblib and reports/metrics/event_classifier.json")


if __name__ == "__main__":
    main()
