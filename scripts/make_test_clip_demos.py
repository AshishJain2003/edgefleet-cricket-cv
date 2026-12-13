"""Render EVERY held-out test clip of one class with the final model (no selection, right or wrong).

  python scripts/make_test_clip_demos.py --label wide      -> outputs/samples/test_wides/

Uses the cached perception pass of each clip (cache/clips/<clip_id>) and weights/event_model.joblib.
Writes one annotated MP4 + JSON/CSV per clip and a summary CSV with truth vs prediction.
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cricketcv.event_model import EventModel  # noqa: E402
from cricketcv.pipeline import run_video  # noqa: E402
from cricketcv.views import TrainedViewClassifier  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="wide")
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(ROOT / "data/clips/clips.csv"))
            if r["split"] == "test" and r["label"] == a.label]
    model = EventModel.load(ROOT / "weights/event_model.joblib")
    view_clf = TrainedViewClassifier(ROOT / "weights/view_clf.joblib")
    out_root = ROOT / f"outputs/samples/test_{a.label}s"
    out_root.mkdir(parents=True, exist_ok=True)
    summary = []
    for r in rows:
        cid = r["clip_id"]
        out = out_root / cid
        res = run_video(str(ROOT / "data/clips" / f"{cid}.mp4"), str(ROOT / "cache/clips" / cid), str(out),
                        view_clf, model, model.fourSix)
        d = list(csv.DictReader(open(out / f"{cid}.deliveries.csv")))
        best = max(d, key=lambda x: float(x["confidence"])) if d else {}
        summary.append(dict(clip_id=cid, video_id=r["video_id"], truth=a.label,
                            pred=best.get("label", "none"), confidence=best.get("confidence", ""),
                            p_wide=best.get("p_wide", ""), n_segments=len(d)))
        print(cid, "->", summary[-1]["pred"], summary[-1]["confidence"], flush=True)
    with open(out_root / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    main()
