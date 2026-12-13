"""Run the full pipeline on a cricket video.

  python infer.py --input match.mp4 --out outputs/run1 [--start 60 --end 180] [--device mps|cuda|cpu]

Produces in --out:
  <name>_annotated.mp4       overlay video (role boxes + track IDs + confidences, outcome banner, probabilities)
  <name>.frames.json         per-frame structured annotations
  <name>.persons.csv         one row per (frame, person)
  <name>.deliveries.csv      one row per detected delivery (outcome, confidence, class probabilities)
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from cricketcv.analyze import Analyzer  # noqa: E402
from cricketcv.event_model import EventModel  # noqa: E402
from cricketcv.pipeline import run_video  # noqa: E402
from cricketcv.video_io import probe  # noqa: E402
from cricketcv.views import TrainedViewClassifier  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=float, default=0.0, help="start time (s)")
    ap.add_argument("--end", type=float, default=None, help="end time (s)")
    ap.add_argument("--device", default=None, help="cuda | mps | cpu (default: auto)")
    ap.add_argument("--detector", default=str(ROOT / "weights/detector_best.pt"))
    ap.add_argument("--ball", default=str(ROOT / "weights/ball_best.pt"),
                    help="ball detector weights (skipped if the file does not exist)")
    ap.add_argument("--cache", default=None, help="reuse/write pass-1 cache dir (default: <out>/cache)")
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args()

    info = probe(a.input)
    s0 = int(a.start * info.fps)
    s1 = int(a.end * info.fps) if a.end else None
    cache = Path(a.cache) if a.cache else Path(a.out) / "cache" / Path(a.input).stem
    t0 = time.time()
    if not (cache / "meta.json").exists():
        an = Analyzer(a.detector, pose_weights="yolo26s-pose.pt", device=a.device)
        an.run(a.input, cache, s0, s1)
        print(f"pass 1 (perception) done in {time.time() - t0:.0f}s")
    if not (cache / "track_clip.json").exists():
        from cricketcv.appearance import CropAppearance
        from cricketcv.views import ClipEmbedder
        CropAppearance(ClipEmbedder(device=a.device)).run(a.input, cache)
        print(f"pass 1b (CLIP crop appearance) done in {time.time() - t0:.0f}s")
    if Path(a.ball).exists() and not (cache / "ball_raw.parquet").exists():
        from cricketcv.ball import BallDetector
        BallDetector(a.ball, device=a.device).run(a.input, cache, stride=1, start=s0, end=s1)
        print(f"pass 1c (ball) done in {time.time() - t0:.0f}s")
    if (ROOT / "weights/l14_text.npz").exists() and not (cache / "l14.npz").exists():
        from cricketcv.l14 import L14Embedder
        L14Embedder(device=a.device).run(a.input, cache, start=s0, end=s1)
        print(f"pass 1d (ViT-L-14 context) done in {time.time() - t0:.0f}s")
    view_clf = TrainedViewClassifier(ROOT / "weights/view_clf.joblib")
    model = EventModel.load(ROOT / "weights/event_model.joblib")  # joblib: EventModel or OutcomeModel
    res = run_video(a.input, str(cache), a.out, view_clf, model, model.fourSix, render=not a.no_render)
    print(f"done in {time.time() - t0:.0f}s:", res)


if __name__ == "__main__":
    main()
