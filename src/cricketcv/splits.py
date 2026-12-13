"""Match-level split lookup. The split is fixed in data/splits/splits.csv BEFORE outcome labelling."""
import csv
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def _tables():
    groups = {r["video_id"]: r["group"] for r in csv.DictReader(open(ROOT / "data/manifests/sources.csv"))}
    splits = {r["group"]: r["split"] for r in csv.DictReader(open(ROOT / "data/splits/splits.csv"))}
    return groups, splits


def group_of(video_id: str) -> str:
    return _tables()[0][video_id]


def split_of(video_id: str) -> str:
    g = group_of(video_id)
    return _tables()[1][g]
