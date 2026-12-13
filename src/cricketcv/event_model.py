"""Delivery-outcome classifier: small, regularised models on per-delivery features.

Model selection uses StratifiedGroupKFold grouped by MATCH (no match is ever in both the fitting
and the scoring fold). Scaling, PCA of the CLIP block and calibration are fitted inside folds only.
"""
from __future__ import annotations

import itertools
import json

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = ["wide", "leg_bye", "boundary", "no_event"]


def make_pipeline(model: str, feats: str, n_struct: int, n_clip: int, C: float = 0.3, depth: int = 3,
                  n_pca: int = 16, cw: str = "balanced"):
    blocks = []
    s_idx = list(range(n_struct))
    c_idx = list(range(n_struct, n_struct + n_clip))
    if feats in ("struct", "all"):
        blocks.append(("s", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), s_idx))
    if feats in ("clip", "all"):
        blocks.append(("c", Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=n_pca, random_state=0))]),
                       c_idx))
    pre = ColumnTransformer(blocks)
    if model == "logreg":
        clf = LogisticRegression(C=C, class_weight="balanced" if cw == "balanced" else None, max_iter=5000)
    else:
        # deliberately low-capacity boosting (shallow trees, few rounds, large leaves): ~600 training clips
        clf = HistGradientBoostingClassifier(max_depth=depth, learning_rate=0.05, max_iter=100,
                                             l2_regularization=1.0, min_samples_leaf=20,
                                             class_weight="balanced" if cw == "balanced" else None,
                                             random_state=0)
    return Pipeline([("pre", pre), ("clf", clf)])


def grid():
    for feats in ("struct", "all", "clip"):
        for C in (0.03, 0.1, 0.3, 1.0):
            yield dict(model="logreg", feats=feats, C=C)
        for depth in (1, 2, 3):
            yield dict(model="hgb", feats=feats, depth=depth)


def _fit(pipe, X, y, cw="balanced"):
    """cw="sqrt": class weights 1/sqrt(count) (milder than "balanced", which is 1/count)."""
    if cw == "sqrt":
        vals, cnt = np.unique(y, return_counts=True)
        w = dict(zip(vals, 1.0 / np.sqrt(cnt)))
        sw = np.array([w[v] for v in y])
        return pipe.fit(X, y, clf__sample_weight=sw / sw.mean())
    return pipe.fit(X, y)


def shift_probs(p, offsets):
    """Per-class decision offsets in log space (a prior shift): softmax(log p + b)."""
    z = np.log(np.clip(p, 1e-6, 1)) + np.asarray(offsets)[None, :]
    z = z - z.max(1, keepdims=True)
    return np.exp(z) / np.exp(z).sum(1, keepdims=True)


def tune_offsets(p, y, tune=("wide", "boundary"), grid=np.arange(-2.0, 2.01, 0.25), rounds=3):
    """Coordinate ascent on macro-F1 over offsets for the given classes (others fixed at 0)."""
    b = np.zeros(len(CLASSES))

    def score(bb):
        return f1_score(y, np.array(CLASSES)[shift_probs(p, bb).argmax(1)], average="macro", labels=CLASSES,
                        zero_division=0)

    best = score(b)
    for _ in range(rounds):
        for c in tune:
            j = CLASSES.index(c)
            for v in grid:
                bb = b.copy()
                bb[j] = v
                sc = score(bb)
                if sc > best + 1e-9:
                    best, b = sc, bb
    return b


def _proba_full(pipe, X):
    """predict_proba with columns in CLASSES order (classes absent from a fold -> 0)."""
    p = pipe.predict_proba(X)
    out = np.zeros((len(X), len(CLASSES)))
    for j, c in enumerate(pipe.classes_):
        out[:, CLASSES.index(c)] = p[:, j]
    return out


def oof_predict(cfg, X, y, groups, n_struct, n_clip, n_splits=5, seed=0):
    n_splits = min(n_splits, len(set(groups)))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros((len(y), len(CLASSES)))
    fold_f1 = []
    for tr, va in cv.split(X, y, groups):
        pipe = make_pipeline(n_struct=n_struct, n_clip=n_clip, **cfg)
        _fit(pipe, X[tr], y[tr], cfg.get("cw", "balanced"))
        oof[va] = _proba_full(pipe, X[va])
        fold_f1.append(f1_score(y[va], np.array(CLASSES)[oof[va].argmax(1)], average="macro",
                                labels=[c for c in CLASSES if c in set(y[va])], zero_division=0))
    return oof, fold_f1


def fit_temperature(probs, y):
    yi = np.array([CLASSES.index(v) for v in y])
    logp = np.log(np.clip(probs, 1e-6, 1))

    def nll(T):
        z = logp / T
        z = z - z.max(1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        return -np.mean(np.log(np.clip(p[np.arange(len(yi)), yi], 1e-9, 1)))

    return float(minimize_scalar(nll, bounds=(0.3, 5.0), method="bounded").x)


def apply_temperature(probs, T):
    z = np.log(np.clip(probs, 1e-6, 1)) / T
    z = z - z.max(1, keepdims=True)
    return np.exp(z) / np.exp(z).sum(1, keepdims=True)


def select_model(X, y, groups, n_struct, n_clip, seeds=(0, 1, 2)):
    """Grouped CV over the grid (repeated over seeds for stability). Returns (best_cfg, table)."""
    table = []
    for cfg in grid():
        scores = []
        for s in seeds:
            _, f1s = oof_predict(cfg, X, y, groups, n_struct, n_clip, seed=s)
            scores.extend(f1s)
        table.append(dict(cfg=cfg, macro_f1_mean=float(np.mean(scores)), macro_f1_std=float(np.std(scores))))
    table.sort(key=lambda r: -r["macro_f1_mean"])
    # prefer the simplest model within one std-error of the best (reduces selection overfitting)
    best = table[0]
    se = best["macro_f1_std"] / np.sqrt(len(seeds) * 5)
    simple_order = lambda r: (r["cfg"]["feats"] != "struct", r["cfg"]["model"] != "logreg",  # noqa: E731
                              r["cfg"].get("C", 0), r["cfg"].get("depth", 0))
    within = [r for r in table if r["macro_f1_mean"] >= best["macro_f1_mean"] - se]
    chosen = sorted(within, key=simple_order)[0]
    return chosen["cfg"], table


def rules_baseline(F: dict) -> str:
    """Hand-written baseline on structured features only (for comparison in the report)."""
    if F["sig_wide_max"] > 0.5:
        return "wide"
    if F["sig_leg_bye_max"] > 0.5:
        return "leg_bye"
    if F["sig_six_max"] > 0.5 or F["sig_four_max"] > 0.5 or F["view_outfield"] > 0.3:
        return "boundary"
    return "no_event"


class EventModel:
    def __init__(self, cfg, struct_cols, n_clip, T=1.0):
        self.cfg, self.struct_cols, self.n_clip, self.T = cfg, struct_cols, n_clip, T
        self.pipe = None
        self.fourSix = None

    def fit(self, X, y):
        self.pipe = make_pipeline(n_struct=len(self.struct_cols), n_clip=self.n_clip, **self.cfg)
        _fit(self.pipe, X, y, self.cfg.get("cw", "balanced"))
        return self

    def predict_proba(self, X):
        p = _proba_full(self.pipe, X)
        if getattr(self, "offsets", None) is not None:
            p = shift_probs(p, self.offsets)
        return apply_temperature(p, self.T)

    def save(self, path):
        import joblib
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        import joblib
        return joblib.load(path)


FOUR_SIX_COLS = ["sig_six_max", "sig_six_top5", "sig_four_max", "sig_four_top5", "view_outfield", "view_crowd",
                 "cam_after_mean", "cam_after_p90", "cam_pitch_late_mean"]


def fit_four_six(Fdf, sub):
    """Tiny logistic regression for four vs six, trained on boundary clips only."""
    m = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                  ("clf", LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000))])
    m.fit(Fdf[FOUR_SIX_COLS].values, sub)
    return m


def dumps(o):
    return json.dumps(o, indent=2, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


_ = itertools, clone


IB_, IN_ = CLASSES.index("boundary"), CLASSES.index("no_event")


class OutcomeModel:
    """Outcome model chosen by eval/model_search.py (13 Dec rebuild).

    Stage A: 4-class model on feature columns cols_a (+ ViT-L-14 context embedding if fs == "SLE").
    Optional stage B: boundary-vs-normal model on cols_b (+ embedding), trained on those clips only;
    it splits stage A's P(boundary) + P(no_event). Temperature T is fitted on out-of-fold probabilities.
    """

    def __init__(self, cand: dict, cols_a: list, cols_b: list | None = None, T: float = 1.0):
        self.cand, self.cols_a, self.cols_b, self.T = cand, cols_a, cols_b, T
        self.pa = self.pb = None
        self.fourSix = None
        self.struct_cols = cols_a  # for code that lists the model's inputs

    @staticmethod
    def _mat(F, E, cols, fs):
        X = np.asarray(F[cols].values if hasattr(F, "columns") else F, dtype=np.float32)
        if fs == "SLE":
            X = np.concatenate([X, np.nan_to_num(np.asarray(E, np.float32))], 1)
        return X

    @staticmethod
    def _pipe(cfg, n_s, n_e):
        c = {k: v for k, v in cfg.items() if k != "fs"}
        return make_pipeline(feats="all" if n_e else "struct", n_struct=n_s, n_clip=n_e, **c)

    def fit(self, F, E, y):
        A, B = self.cand["A"], self.cand.get("B")
        XA = self._mat(F, E, self.cols_a, A["fs"])
        self.pa = self._pipe(A, len(self.cols_a), XA.shape[1] - len(self.cols_a))
        _fit(self.pa, XA, y)
        if B:
            m = np.isin(y, ["boundary", "no_event"])
            XB = self._mat(F, E, self.cols_b, B["fs"])
            self.pb = self._pipe(B, len(self.cols_b), XB.shape[1] - len(self.cols_b))
            _fit(self.pb, XB[m], np.asarray(y)[m])
        return self

    def proba_raw(self, F, E):
        A, B = self.cand["A"], self.cand.get("B")
        p = _proba_full(self.pa, self._mat(F, E, self.cols_a, A["fs"]))
        if B:
            q = self.pb.predict_proba(self._mat(F, E, self.cols_b, B["fs"]))[:, list(self.pb.classes_).index("boundary")]
            rest = p[:, IB_] + p[:, IN_]
            p = p.copy()
            p[:, IB_], p[:, IN_] = rest * q, rest * (1 - q)
        return p

    def predict_proba(self, F, E):
        return apply_temperature(self.proba_raw(F, E), self.T)

    def predict_from(self, f: dict, emb_b32, emb_l14):
        import pandas as pd
        cols = list(dict.fromkeys(self.cols_a + (self.cols_b or [])))
        row = pd.DataFrame([{k: f.get(k, np.nan) for k in cols}])
        E = (np.full((1, 1536), np.nan, np.float32) if emb_l14 is None else np.asarray(emb_l14)[None])
        return self.predict_proba(row, E)[0]

    def save(self, path):
        import joblib
        joblib.dump(self, path)
