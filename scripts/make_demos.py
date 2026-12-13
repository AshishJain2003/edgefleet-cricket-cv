"""Build the demo videos (one or more per scenario) from HELD-OUT TEST material only.

usage: python scripts/make_demos.py --cache-only     # pass 1 + 1b (perception), no model needed
       python scripts/make_demos.py                  # + outcome prediction, overlay MP4, JSON/CSV
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEMOS = [  # (name, video id, start s, end s) -- all from test-split sources
    ("wide_WIvENG2019", "FrARVyykkCU", 150.0, 195.0),
    ("boundary_PAKWvTHAW2026", "yLpo5J7WyAU", 37.0, 106.0),
    ("legbye_clip_c07", "Wc3Hmiqqd6k", 0.0, 15.0),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    from cricketcv.analyze import Analyzer
    from cricketcv.appearance import CropAppearance
    from cricketcv.splits import split_of
    from cricketcv.video_io import probe
    from cricketcv.views import ClipEmbedder
    an = ca = None
    for name, vid, s0, s1 in DEMOS:
        if a.only and name not in a.only:
            continue
        assert split_of(vid) == "test", f"demo {name} must come from the test split"
        video = ROOT / f"data/raw/{vid}.mp4"
        fps = probe(video).fps
        cache = ROOT / "cache/demos" / name
        if not (cache / "meta.json").exists():
            an = an or Analyzer(str(ROOT / "weights/detector_best.pt"), device=a.device)
            an.det.predictor = None
            an.run(video, cache, int(s0 * fps), int(s1 * fps))
            print("pass 1 done:", name, flush=True)
        if not (cache / "track_clip.json").exists():
            ca = ca or CropAppearance(an.embedder if an else ClipEmbedder(device=a.device))
            ca.run(video, cache)
            print("pass 1b done:", name, flush=True)
        if a.cache_only:
            continue
        from cricketcv.event_model import EventModel
        from cricketcv.pipeline import run_video
        from cricketcv.views import TrainedViewClassifier
        model = EventModel.load(ROOT / "weights/event_model.joblib")
        res = run_video(str(video), str(cache), str(ROOT / "outputs/samples" / name),
                        TrainedViewClassifier(ROOT / "weights/view_clf.joblib"), model, model.fourSix)
        out = ROOT / "outputs/samples" / name
        for f in out.iterdir():  # name outputs after the demo, not the raw YouTube id
            if f.name.startswith(vid):
                f.rename(out / f.name.replace(vid, name))
        print("rendered:", name, res, flush=True)


if __name__ == "__main__":
    main()
