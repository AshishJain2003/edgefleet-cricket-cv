"""Cross-validation demos for the classes the test set barely covers (Wide, Leg Bye).

The held-out test set contains only one wide and one leg bye (both missed). To still show the pipeline on
these scenarios WITHOUT leakage, each demo here is predicted by a model refit on the training set with the
demo's whole source group removed (leave-one-group-out). Same config and temperature as the final model.

  python scripts/make_cv_demos.py --list            # out-of-group predictions for every own wide / leg bye
  python scripts/make_cv_demos.py --render ID ...   # render those clips to outputs/samples_cv/

These are NOT test results: the candidates are listed with their predictions (right or wrong) in
outputs/samples_cv/cv_candidates.csv, so any selection for display is visible.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
from cricketcv.event_model import CLASSES, EventModel, OutcomeModel, fit_four_six  # noqa: E402
from cricketcv.views import TrainedViewClassifier  # noqa: E402
from model_search import load  # noqa: E402


def load_train(view_clf):
    """TRAIN rows of the feature table built by eval/model_search.py --extract (+ ViT-L-14 embeddings)."""
    F, _, E = load()
    tr = ((F.split == "train") & (F.label != "hard_case")).values
    return F[tr].reset_index(drop=True), E[tr]


def fit_without(group, final, F, E):
    keep = F.group.values != group
    m = OutcomeModel(final.cand, final.cols_a, final.cols_b, T=final.T).fit(F[keep], E[keep],
                                                                          F.label.values[keep])
    b = keep & (F.label.values == "boundary") & F.sublabel.isin(["four", "six"]).values
    m.fourSix = fit_four_six(F[b], F.sublabel.values[b])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--render", nargs="*", default=[])
    a = ap.parse_args()
    view_clf = TrainedViewClassifier(ROOT / "weights/view_clf.joblib")
    final = EventModel.load(ROOT / "weights/event_model.joblib")
    F, E = load_train(view_clf)
    M = F
    out_root = ROOT / "outputs/samples_cv"
    out_root.mkdir(parents=True, exist_ok=True)

    if a.list:
        own = M.clip_id.str.startswith("ext_") == False  # noqa: E712
        cand = M[own & M.label.isin(["wide", "leg_bye"])]
        rows = []
        for g in sorted(cand.group.unique()):
            m = fit_without(g, final, F, E)
            idx = np.where((M.group.values == g) & own & M.label.isin(["wide", "leg_bye"]).values)[0]
            P = m.predict_proba(F.iloc[idx], E[idx])
            for i, p in zip(idx, P):
                rows.append(dict(clip_id=M.clip_id[i], group=g, label=M.label[i], pred=CLASSES[int(p.argmax())],
                                 **{f"p_{c}": round(float(v), 3) for c, v in zip(CLASSES, p)}))
        df = pd.DataFrame(rows)
        df.to_csv(out_root / "cv_candidates.csv", index=False)
        print(df.to_string(index=False))
        print("\nout-of-group recall:", df.assign(ok=df.label == df.pred).groupby("label").ok.mean().round(2).to_dict())

    from cricketcv.pipeline import run_video
    for cid in a.render:
        g = M.loc[M.clip_id == cid, "group"].iloc[0]
        m = fit_without(g, final, F, E)
        name = f"cv_{M.loc[M.clip_id == cid, 'label'].iloc[0]}_{cid}"
        res = run_video(str(ROOT / "data/clips" / f"{cid}.mp4"), str(ROOT / "cache/clips" / cid),
                        str(out_root / name), view_clf, m, m.fourSix)
        out = out_root / name
        for f in out.iterdir():
            if f.name.startswith(cid):
                f.rename(out / f.name.replace(cid, name))
        print("rendered:", name, f"(model trained without group {g})", res, flush=True)


if __name__ == "__main__":
    main()
