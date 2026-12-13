"""Train + evaluate the delivery-outcome classifier from cached perception (pass-1 output).

  1. build one feature row per labelled delivery clip (cache/clips/<clip_id>/)
  2. TRAIN split: grouped (by match) 5-fold CV over a small model grid, 3 seeds -> choose the simplest
     model within one standard error of the best macro-F1
  3. temperature-calibrate on out-of-fold probabilities
  4. refit on all TRAIN clips, evaluate ONCE on the held-out TEST split
  5. baselines (majority class, hand rules) + feature-group ablation, all reported
  6. four-vs-six sub-model on TRAIN boundary clips

usage: python train/train_event_clf.py [--cache cache/clips]
"""
import argparse
import re
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cricketcv.event_model import (CLASSES, FOUR_SIX_COLS, EventModel, apply_temperature,  # noqa: E402
                                   fit_four_six, fit_temperature, oof_predict, rules_baseline, select_model)
from cricketcv.features import delivery_features, load_cache  # noqa: E402
from cricketcv.views import TrainedViewClassifier  # noqa: E402

# view_graphics: broadcast graphics ("4"/"6" splash) are a shortcut, not cricket understanding.
# dur_s: clip length is an artefact of how a source was cut (short YouTube clips vs match highlights)
#        and is confounded with the rare classes -> removed to avoid learning the source, not the event.
DROP_COLS = {"view_graphics", "dur_s", "first_pitch_shot_s"}  # length/source shortcuts (REPORT §6)


def source_of(group: str) -> str:
    """hf / kw / lc = public clips; frame_evidence = wide-search sources labelled from still frames (w01..);
    own = labels made by watching the clips."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "cache/clips"))
    ap.add_argument("--no-external", action="store_true",
                    help="ignore data/clips/external*.csv (public clips), for the ablation")
    ap.add_argument("--permutations", type=int, default=20,
                    help="label-shuffle test: CV macro-F1 with labels permuted within the train set")
    ap.add_argument("--no-ball", action="store_true",
                    help="drop the ball_* trajectory features (ablation)")
    ap.add_argument("--zs", action="store_true",
                    help="also use the zs_* zero-shot CLIP concept features (tested on 13 Dec, not adopted: "
                         "reports/metrics/improve_cv*.json)")
    ap.add_argument("--cv-only", action="store_true",
                    help="grouped CV on TRAIN only; do not touch the held-out test sets or save weights")
    a = ap.parse_args()
    view_clf = TrainedViewClassifier(ROOT / "weights/view_clf.joblib")
    clips = list(csv.DictReader(open(ROOT / "data/clips/clips.csv")))
    if not a.no_external:  # public clips: TRAIN, or a separate EXTERNAL test ("ext_test"); never "test"
        for ext in sorted((ROOT / "data/clips").glob("external*.csv")):
            clips += [r for r in csv.DictReader(open(ext)) if r["split"] in ("train", "ext_test")]
    feats, embs, meta = [], [], []
    for r in clips:
        if r["label"] in ("skip", "replay"):
            continue
        d = Path(a.cache) / r["clip_id"]
        if not (d / "meta.json").exists():
            print("missing cache:", r["clip_id"])
            continue
        f, e, _ = delivery_features(load_cache(d), view_clf)
        feats.append(f)
        embs.append(e)
        meta.append(r)
    F = pd.DataFrame(feats)
    M = pd.DataFrame(meta)
    struct_cols = [c for c in F.columns if c not in DROP_COLS and not (a.no_ball and c.startswith("ball_"))
                   and (a.zs or not c.startswith("zs_"))]
    X = np.concatenate([F[struct_cols].values.astype(np.float32), np.stack(embs)], 1)
    n_struct, n_clip = len(struct_cols), np.stack(embs).shape[1]
    lab = M.label.values
    hard = lab == "hard_case"
    tr = (M.split.values == "train") & ~hard
    te = (M.split.values == "test") & ~hard
    print("clips per split/label:\n", M[~hard].groupby(["split", "label"]).size().unstack(fill_value=0))
    F.assign(clip_id=M.clip_id, label=lab, split=M.split, group=M.group).to_csv(
        ROOT / "reports/metrics/event_features.csv", index=False)

    Xtr, ytr, gtr = X[tr], lab[tr], M.group.values[tr]
    best_cfg, table = select_model(Xtr, ytr, gtr, n_struct, n_clip)
    print("CV table (top 6):")
    for row in table[:6]:
        print(f"  {row['cfg']}  macroF1={row['macro_f1_mean']:.3f} ± {row['macro_f1_std']:.3f}")
    print("chosen:", best_cfg)
    oof, _ = oof_predict(best_cfg, Xtr, ytr, gtr, n_struct, n_clip, seed=0)
    T = fit_temperature(oof, ytr)
    oof_cal = apply_temperature(oof, T)
    cv_pred = np.array(CLASSES)[oof_cal.argmax(1)]
    cv_report = classification_report(ytr, cv_pred, labels=CLASSES, zero_division=0, output_dict=True)
    print(f"temperature T={T:.2f}; CV ECE before={ece(oof, ytr):.3f} after={ece(oof_cal, ytr):.3f}")
    print(classification_report(ytr, cv_pred, labels=CLASSES, zero_division=0))
    src = np.array([source_of(g) for g in gtr])
    cv_by_source = {}
    for s_ in sorted(set(src)):
        k = src == s_
        cv_by_source[s_] = dict(n=int(k.sum()), accuracy=float((cv_pred[k] == ytr[k]).mean()),
                                macro_f1=float(f1_score(ytr[k], cv_pred[k], average="macro",
                                                        labels=sorted(set(ytr[k])), zero_division=0)))
    print("CV by source:", cv_by_source)

    # ---------- overfitting checks (TRAIN only)
    # (a) train-vs-CV gap: refit on all train clips and score the same clips
    fit_all = EventModel(best_cfg, struct_cols, n_clip, 1.0).fit(Xtr, ytr)
    train_f1 = float(f1_score(ytr, np.array(CLASSES)[fit_all.predict_proba(Xtr).argmax(1)], average="macro",
                              labels=CLASSES, zero_division=0))
    cv_f1 = float(f1_score(ytr, cv_pred, average="macro", labels=CLASSES, zero_division=0))
    # (b) label-shuffle test: same model and grouped CV, labels permuted -> chance-level distribution
    rng = np.random.default_rng(0)
    null = []
    for _ in range(a.permutations):
        yp = rng.permutation(ytr)
        o, _ = oof_predict(best_cfg, Xtr, yp, gtr, n_struct, n_clip, seed=0)
        null.append(float(f1_score(yp, np.array(CLASSES)[o.argmax(1)], average="macro", labels=CLASSES,
                                   zero_division=0)))
    overfit = dict(train_macro_f1=train_f1, cv_macro_f1=cv_f1, gap=train_f1 - cv_f1,
                   permutation_null_mean=float(np.mean(null)) if null else None,
                   permutation_null_p95=float(np.percentile(null, 95)) if null else None,
                   permutation_p_value=float((1 + sum(n >= cv_f1 for n in null)) / (1 + len(null))) if null else None,
                   n_permutations=len(null))
    print("overfitting checks:", overfit)
    if a.cv_only:
        return

    model = EventModel(best_cfg, struct_cols, n_clip, T).fit(Xtr, ytr)
    btr = tr & (lab == "boundary") & M.sublabel.isin(["four", "six"]).values
    if btr.sum() >= 6 and len(set(M.sublabel.values[btr])) == 2:
        model.fourSix = fit_four_six(F[btr], M.sublabel.values[btr])
    (ROOT / "weights").mkdir(exist_ok=True)
    model.save(ROOT / "weights/event_model.joblib")

    res = dict(chosen_cfg=best_cfg, temperature=T, cv_table=table, cv_train=dict(
        macro_f1=float(f1_score(ytr, cv_pred, average="macro", labels=CLASSES, zero_division=0)),
        report=cv_report, ece_before=ece(oof, ytr), ece_after=ece(oof_cal, ytr),
        confusion=confusion_matrix(ytr, cv_pred, labels=CLASSES).tolist()),
        n_train=int(tr.sum()), n_test=int(te.sum()), n_hard_excluded=int(hard.sum()), classes=CLASSES,
        struct_features=struct_cols, cv_by_source=cv_by_source, overfitting_checks=overfit,
        train_counts=pd.Series(ytr).value_counts().to_dict())

    # ---------- EXTERNAL test (LCric matches held out by match), evaluated once: wide vs rest
    xe = (M.split.values == "ext_test") & ~hard
    if xe.sum():
        ye = lab[xe]
        pe = np.array(CLASSES)[model.predict_proba(X[xe]).argmax(1)]
        res["ext_test"] = dict(
            n=int(xe.sum()), counts=pd.Series(ye).value_counts().to_dict(),
            accuracy=float((pe == ye).mean()),
            report=classification_report(ye, pe, labels=CLASSES, zero_division=0, output_dict=True),
            confusion=confusion_matrix(ye, pe, labels=CLASSES).tolist(),
            wide_vs_rest=classification_report(ye == "wide", pe == "wide", labels=[True], target_names=["wide"],
                                               zero_division=0, output_dict=True)["wide"])
        print("\nEXTERNAL TEST (LCric held-out matches):")
        print(classification_report(ye, pe, labels=CLASSES, zero_division=0))

    # ---------- held-out TEST, evaluated once
    if te.sum():
        yte = lab[te]
        P = model.predict_proba(X[te])
        pred = np.array(CLASSES)[P.argmax(1)]
        maj = pd.Series(ytr).mode()[0]
        rules = np.array([rules_baseline(F.iloc[i]) for i in np.where(te)[0]])
        res["test"] = dict(
            macro_f1=float(f1_score(yte, pred, average="macro", labels=CLASSES, zero_division=0)),
            accuracy=float((pred == yte).mean()), ece=ece(P, yte),
            report=classification_report(yte, pred, labels=CLASSES, zero_division=0, output_dict=True),
            confusion=confusion_matrix(yte, pred, labels=CLASSES).tolist(),
            baseline_majority_macro_f1=float(f1_score(yte, [maj] * len(yte), average="macro", labels=CLASSES,
                                                      zero_division=0)),
            baseline_rules_macro_f1=float(f1_score(yte, rules, average="macro", labels=CLASSES, zero_division=0)),
            per_clip=[dict(clip_id=c, label=t, pred=p_, conf=float(q.max()))
                      for c, t, p_, q in zip(M.clip_id.values[te], yte, pred, P)])
        tsrc = np.array([source_of(g) for g in M.group.values[te]])
        res["test"]["by_part"] = {}
        for part, k in (("original_test", tsrc == "own"), ("wide_search_test", tsrc == "frame_evidence")):
            if k.sum():
                res["test"]["by_part"][part] = dict(
                    n=int(k.sum()), counts=pd.Series(yte[k]).value_counts().to_dict(),
                    accuracy=float((pred[k] == yte[k]).mean()),
                    confusion=confusion_matrix(yte[k], pred[k], labels=CLASSES).tolist())
        res["test"]["wide_vs_rest"] = classification_report(
            yte == "wide", pred == "wide", labels=[True], target_names=["wide"], zero_division=0,
            output_dict=True)["wide"]
        print("test by part:", res["test"]["by_part"])
        print("test wide-vs-rest:", res["test"]["wide_vs_rest"])
        print("\nTEST (held-out matches):")
        print(classification_report(yte, pred, labels=CLASSES, zero_division=0))
        print("confusion rows=gt cols=pred", CLASSES)
        print(np.array(res["test"]["confusion"]))
        print(f"majority-class macroF1={res['test']['baseline_majority_macro_f1']:.3f}  "
              f"rules macroF1={res['test']['baseline_rules_macro_f1']:.3f}")
        # ablation: same chosen model type, different feature groups (fit on train, scored on test)
        abl = {}
        for feats_name in ("struct", "clip", "all"):
            cfg = dict(best_cfg, feats=feats_name)
            m2 = EventModel(cfg, struct_cols, n_clip, 1.0).fit(Xtr, ytr)
            p2 = np.array(CLASSES)[m2.predict_proba(X[te]).argmax(1)]
            abl[feats_name] = float(f1_score(yte, p2, average="macro", labels=CLASSES, zero_division=0))
        res["test"]["ablation_macro_f1"] = abl
        print("ablation (test macroF1):", abl)
        bte = te & (lab == "boundary") & M.sublabel.isin(["four", "six"]).values
        if model.fourSix is not None and bte.sum():
            fs = model.fourSix.predict(F[bte][FOUR_SIX_COLS].values)
            res["test"]["four_six_accuracy"] = float((fs == M.sublabel.values[bte]).mean())
            res["test"]["four_six_n"] = int(bte.sum())
    json.dump(res, open(ROOT / "reports/metrics/event_classifier.json", "w"), indent=2,
              default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("saved weights/event_model.joblib and reports/metrics/event_classifier.json")


if __name__ == "__main__":
    main()
