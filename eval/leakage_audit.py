"""Data-leakage audit. Writes reports/metrics/leakage_audit.json.

Checks
  1. split integrity: every own clip's split matches data/splits/splits.csv; no public clip is in the
     test split; no CV group (match / series) has clips in both train and test;
  2. duplicate footage: perceptual-hash frames of every TEST clip against every TRAIN clip (own and
     public). A pair counts as a duplicate when at least 2 of 3 sampled frames are within Hamming 6;
  3. detector images vs test footage: frames every 2 s of the test-split source videos against all
     detector training/validation images (Hamming <= 6);
  4. other components: no view-classifier label comes from a test source, and every demo excerpt
     DOES come from a test source (so the demos show footage no model was trained or tuned on).
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from cricketcv.splits import split_of  # noqa: E402

HAM = 6


def frame_hashes(path, fracs=(0.2, 0.5, 0.8)):
    c = cv2.VideoCapture(str(path))
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for p in fracs:
        c.set(cv2.CAP_PROP_POS_FRAMES, int(n * p))
        ok, fr = c.read()
        if ok:
            out.append(imagehash.phash(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))))
    return out


def main():
    res = {}
    own = list(csv.DictReader(open(ROOT / "data/clips/clips.csv")))
    ext = [r for p in sorted((ROOT / "data/clips").glob("external*.csv")) for r in csv.DictReader(open(p))]
    use = lambda r: r["label"] not in ("skip", "replay")  # noqa: E731
    own, ext = [r for r in own if use(r)], [r for r in ext if use(r)]

    # 1. split integrity
    bad_split = [r["clip_id"] for r in own if r["split"] != split_of(r["video_id"])]
    ext_test = [r["clip_id"] for r in ext if r["split"] != "train"]
    groups = {}
    for r in own + ext:
        groups.setdefault(r["group"], set()).add(r["split"])
    mixed = [g for g, s in groups.items() if "test" in s and len(s) > 1]
    res["split_integrity"] = dict(own_clips=len(own), public_clips=len(ext), own_split_mismatches=bad_split,
                                  public_clips_not_train=ext_test, groups_in_train_and_test=mixed,
                                  test_sources=sorted({r["video_id"] for r in own if r["split"] == "test"}))

    # 2. test clips vs train clips
    test = [r for r in own if r["split"] == "test"]
    train = [r for r in own + ext if r["split"] == "train"]
    H = {r["clip_id"]: frame_hashes(ROOT / f"data/clips/{r['clip_id']}.mp4") for r in test + train}
    dups, near, near_pairs = [], 0, []
    for t in test:
        for r in train:
            close = sum(min((a - b for b in H[r["clip_id"]]), default=99) <= HAM for a in H[t["clip_id"]])
            near += close >= 1
            if close == 1:
                near_pairs.append((t["clip_id"], r["clip_id"]))
            if close >= 2:
                dups.append((t["clip_id"], r["clip_id"]))
    res["test_vs_train_clips"] = dict(test_clips=len(test), train_clips=len(train), hamming=HAM,
                                      duplicate_pairs=dups, pairs_with_one_similar_frame=near,
                                      one_similar_frame_pairs=near_pairs)

    # 3. detector images vs test-source video frames
    det = [imagehash.phash(Image.open(p).convert("RGB"))
           for p in (ROOT / "data/det/images").rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    n_det_only = len(det)
    # ball-detector training images (data/ball, scripts/merge_ball_sets.py) are checked the same way
    det += [imagehash.phash(Image.open(p).convert("RGB"))
            for p in (ROOT / "data/ball/images").rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    det_arr = np.array([h.hash.flatten() for h in det])
    hits, n_frames = [], 0
    for vid in res["split_integrity"]["test_sources"]:
        path = ROOT / f"data/raw/{vid}.mp4"
        if not path.exists():
            continue
        c = cv2.VideoCapture(str(path))
        fps, n = c.get(cv2.CAP_PROP_FPS), int(c.get(cv2.CAP_PROP_FRAME_COUNT))
        for fi in range(0, n, max(1, int(2 * fps))):
            c.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = c.read()
            if not ok:
                continue
            h = imagehash.phash(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))).hash.flatten()
            d = (det_arr != h).sum(1)
            n_frames += 1
            if d.min() <= HAM:
                hits.append(dict(video=vid, frame=fi, hamming=int(d.min())))
    res["detector_images_vs_test_footage"] = dict(detector_images=n_det_only,
                                                  ball_detector_images=len(det) - n_det_only,
                                                  test_frames_checked=n_frames,
                                                  hamming=HAM, matches=hits)

    # 4. other components
    views = list(csv.DictReader(open(ROOT / "data/manifests/view_labels.csv")))
    vid_col = "video_id" if "video_id" in views[0] else list(views[0].keys())[0]
    from make_demos import DEMOS  # noqa: E402
    res["components"] = dict(
        view_labels_from_test=sorted({v[vid_col] for v in views if split_of(v[vid_col]) == "test"}),
        demo_sources_not_test=[d[0] for d in DEMOS if split_of(d[1]) != "test"])

    ok = not (bad_split or ext_test or mixed or dups or hits or res["components"]["view_labels_from_test"]
              or res["components"]["demo_sources_not_test"])
    res["passed"] = ok
    out = ROOT / "reports/metrics/leakage_audit.json"
    json.dump(res, open(out, "w"), indent=2, default=str)
    print(json.dumps({k: (v if k == "passed" else {kk: (vv if not isinstance(vv, list) else len(vv))
                                                    for kk, vv in v.items()}) for k, v in res.items()}, indent=1, default=str))


if __name__ == "__main__":
    main()
