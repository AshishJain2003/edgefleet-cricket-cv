"""Train the camera-view classifier: logistic regression on frozen CLIP shot embeddings.

Labels: data/manifests/view_labels.csv (shot keyframes reviewed by eye).
Evaluation: leave-one-match-out (each labelled match is held out in turn), so the reported accuracy
measures generalisation to an unseen broadcast, not memorisation of one match.
The final model is fitted on all labelled shots from TRAIN-split matches only.

usage: python train/train_view_clf.py
"""
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cricketcv.splits import split_of  # noqa: E402
from cricketcv.views import VIEW_CLASSES  # noqa: E402

rows = list(csv.DictReader(open(ROOT / "data/manifests/view_labels.csv")))
X, y, g = [], [], []
cache = {}
for r in rows:
    v = r["video_id"]
    if v not in cache:
        cache[v] = np.load(ROOT / f"cache/shots/{v}.npz")["emb"]
    X.append(cache[v][int(r["shot_idx"])])
    y.append(r["view"])
    g.append(v)
X, y, g = np.array(X), np.array(y), np.array(g)
test_videos = {v for v in set(g) if split_of(v) == "test"}
if test_videos:
    print("excluding test-split videos from view training:", test_videos)
keep = ~np.isin(g, list(test_videos))
X, y, g = X[keep], y[keep], g[keep]
print("labels per class:", {c: int((y == c).sum()) for c in VIEW_CLASSES})


def make():
    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)


report = {}
vids = sorted(set(g))
if len(vids) >= 2:
    pred = np.empty(len(y), dtype=object)
    for v in vids:
        tr, te = g != v, g == v
        m = make().fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    acc = float((pred == y).mean())
    print(f"leave-one-match-out accuracy: {acc:.3f}  (n={len(y)}, matches={len(vids)})")
    print(classification_report(y, pred, zero_division=0))
    labs = [c for c in VIEW_CLASSES if c in set(y)]
    report = dict(loo_match_accuracy=acc, n=int(len(y)), matches=vids,
                  per_class=classification_report(y, pred, zero_division=0, output_dict=True),
                  confusion_labels=labs, confusion=confusion_matrix(y, pred, labels=labs).tolist())

clf = make().fit(X, y)
(ROOT / "weights").mkdir(exist_ok=True)
joblib.dump(clf, ROOT / "weights/view_clf.joblib")
(ROOT / "reports/metrics").mkdir(parents=True, exist_ok=True)
json.dump(report, open(ROOT / "reports/metrics/view_classifier.json", "w"), indent=2)
print("saved weights/view_clf.joblib")
