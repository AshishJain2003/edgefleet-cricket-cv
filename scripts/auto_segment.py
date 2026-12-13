"""Propose one segment per delivery for every downloaded video.

pipeline: camera cuts -> CLIP view per shot -> each sufficiently long pitch_view shot starts a
delivery proposal, which runs until the next proposal (capped). Proposals are only suggestions:
the human labeller confirms each one, marks replays, and skips non-deliveries.

usage: python scripts/auto_segment.py [--videos ID ...] [--raw data/raw]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cricketcv.shots import detect_shots  # noqa: E402
from cricketcv.video_io import iter_frames, probe  # noqa: E402
from cricketcv.views import VIEW_CLASSES, ClipEmbedder, TrainedViewClassifier, ZeroShotViewClassifier  # noqa: E402

MIN_PITCH_SHOT_S = 1.2
SHORT_KINDS = {"short_clip", "explainer", "compilation"}
KINDS = {r["video_id"]: r["kind"] for r in csv.DictReader(open(ROOT / "data/manifests/sources.csv"))}
MAX_DELIVERY_S = 30.0


def sample_frames(video: str, wanted: list[int]) -> dict[int, np.ndarray]:
    wanted_set = set(wanted)
    out = {}
    last = max(wanted) if wanted else -1
    for idx, fr in iter_frames(video, 0, last + 1):
        if idx in wanted_set:
            out[idx] = fr
    return out


def process(video: Path, emb: ClipEmbedder, zs: ZeroShotViewClassifier, out_dir: Path, cache_dir: Path):
    vid = video.stem
    info = probe(video)
    fps = info.fps
    shots, _ = detect_shots(str(video))
    # three frames per shot (25/50/75 %)
    picks = []
    for s in shots:
        for q in (0.25, 0.5, 0.75):
            picks.append(min(s.end - 1, s.start + int(q * s.length)))
    frames = sample_frames(str(video), sorted(set(picks)))
    order = [p for p in picks if p in frames]
    E = emb.embed_images([frames[p] for p in order])
    e_by_idx = dict(zip(order, E))
    shot_emb, shot_prob = [], []
    for s in shots:
        es = [e_by_idx[min(s.end - 1, s.start + int(q * s.length))] for q in (0.25, 0.5, 0.75)
              if min(s.end - 1, s.start + int(q * s.length)) in e_by_idx]
        e = np.mean(es, 0) if es else np.zeros(E.shape[1], np.float32)
        e = e / (np.linalg.norm(e) + 1e-8)
        shot_emb.append(e)
        shot_prob.append(zs.predict_proba_from_emb(e[None])[0])
    shot_emb = np.stack(shot_emb)
    shot_prob = np.stack(shot_prob)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_dir / f"{vid}.npz",
                        starts=np.array([s.start for s in shots]), ends=np.array([s.end for s in shots]),
                        emb=shot_emb, zs_prob=shot_prob, fps=fps, n_frames=info.n_frames)
    print(f"{vid}: {len(shots)} shots cached ({info.n_frames / fps / 60:.1f} min)")


def proposals_from_cache(vid: str, view_clf, out_dir: Path, cache_dir: Path):
    d = np.load(cache_dir / f"{vid}.npz")
    fps, n_frames = float(d["fps"]), int(d["n_frames"]) if "n_frames" in d else int(d["ends"][-1])
    P = view_clf.predict_proba_from_emb(d["emb"]) if view_clf is not None else d["zs_prob"]
    starts = []
    kind = KINDS.get(vid, "match_highlights")
    for a, b, p in zip(d["starts"], d["ends"], P):
        if kind in SHORT_KINDS:
            # short clips / compilations: every shot >= 1 s is offered (the labeller skips non-deliveries)
            if (b - a) / fps >= 1.0:
                starts.append((int(a), int(b), float(p.max())))
        elif VIEW_CLASSES[int(p.argmax())] == "pitch_view" and (b - a) / fps >= MIN_PITCH_SHOT_S:
            starts.append((int(a), int(b), float(p.max())))
    rows = []
    for i, (a, b, conf) in enumerate(starts):
        nxt = starts[i + 1][0] if i + 1 < len(starts) else n_frames
        end = min(nxt, a + int(MAX_DELIVERY_S * fps))
        rows.append(dict(proposal_id=i, start_frame=a, end_frame=end,
                         start_s=round(a / fps, 2), end_s=round(end / fps, 2),
                         pitch_shot_s=round((b - a) / fps, 2), view_conf=round(conf, 3)))
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{vid}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["proposal_id"])
        w.writeheader()
        w.writerows(rows)
    print(f"{vid}: {len(rows)} delivery proposals ({n_frames / fps / 60:.1f} min)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data/raw"))
    ap.add_argument("--videos", nargs="*", help="video ids (default: all in --raw)")
    ap.add_argument("--force", action="store_true", help="recompute shots/embeddings even if cached")
    ap.add_argument("--cache-only", action="store_true", help="only compute the shot cache, no proposals")
    args = ap.parse_args()
    raw = Path(args.raw)
    vids = [raw / f"{v}.mp4" for v in args.videos] if args.videos else sorted(raw.glob("*.mp4"))
    out_dir = ROOT / "data/manifests/proposals"
    cache_dir = ROOT / "cache/shots"
    emb = ClipEmbedder()
    zs = ZeroShotViewClassifier(emb)
    clf_path = ROOT / "weights/view_clf.joblib"
    view_clf = TrainedViewClassifier(clf_path) if clf_path.exists() else None
    print("view classifier:", clf_path.name if view_clf else "CLIP zero-shot")
    for v in vids:
        if not v.exists():
            print(f"missing {v}")
            continue
        if args.force or not (cache_dir / f"{v.stem}.npz").exists():
            process(v, emb, zs, out_dir, cache_dir)
        labelled = set()
        lab_csv = ROOT / "data/manifests/event_labels.csv"
        if lab_csv.exists():
            labelled = {r["video_id"] for r in csv.DictReader(open(lab_csv))}
        if v.stem in labelled:
            print(f"{v.stem}: has event labels -> proposals frozen (not regenerated)")
        elif not args.cache_only:
            proposals_from_cache(v.stem, view_clf, out_dir, cache_dir)


if __name__ == "__main__":
    main()
