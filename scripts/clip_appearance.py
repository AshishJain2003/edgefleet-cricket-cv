"""Pass 1b for every cached delivery clip: CLIP crop appearance per track (light; runs on a laptop).

usage: python scripts/clip_appearance.py [--cache cache/clips] [--clips data/clips]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cricketcv.appearance import CropAppearance  # noqa: E402
from cricketcv.views import ClipEmbedder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default=str(ROOT / "cache/clips"))
ap.add_argument("--clips", default=str(ROOT / "data/clips"))
a = ap.parse_args()
ca = CropAppearance(ClipEmbedder())
dirs = sorted(p for p in Path(a.cache).iterdir() if (p / "meta.json").exists())
for i, d in enumerate(dirs):
    if (d / "track_clip.json").exists():
        continue
    ca.run(Path(a.clips) / f"{d.name}.mp4", d)
    if i % 20 == 0:
        print(f"{i + 1}/{len(dirs)}", flush=True)
print("done", len(dirs))
