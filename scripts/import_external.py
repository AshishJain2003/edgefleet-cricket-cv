"""Import the two public, permissively licensed delivery-clip datasets as TRAIN-ONLY event clips.

  hf  taha1418/Cricket_Delivery_Videos (Hugging Face, Apache-2.0): 259 single-delivery broadcast clips
      with outcome text. 4 runs -> boundary/four, 6 runs -> boundary/six, runs/dot/wicket -> no_event,
      byes -> skipped. Group = unordered team pair (one group per series, so grouped CV keeps it apart).
  kw  shujaanazhar/cricket-videos-of-legal-wide-lbw-and-no-balls (Kaggle, CC0): short delivery clips.
      Wide Balls -> wide, Legal Balls and LBW -> no_event (an LBW is a wicket), No Balls -> skipped.
      Mirrored augmentation copies are dropped; near-duplicates are removed by perceptual hash.

Every external clip is checked against frames of the held-out TEST clips; any match is dropped, so the
test split stays untouched. Output: data/clips/ext_*.mp4 and data/clips/external.csv (same columns as
clips.csv). Never assigned to the test split.
"""
import csv
import json
import shutil
from pathlib import Path

import cv2
import imagehash
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/clips"
HF = ROOT / "data/public/hf_delivery"
KW = ROOT / "data/public/kaggle_wide_lbw/Dataset"
FIELDS = ["clip_id", "video_id", "group", "split", "proposal_id", "src_start_frame", "src_end_frame",
          "src_fps", "label", "sublabel", "tag"]
TEAM = {"India": "IND", "South Africa": "SA", "Australia": "AUS", "England": "ENG", "West Indies": "WI",
        "Sri Lanka": "SL", "Zimbabwe": "ZIM", "Pakistan": "PAK", "New Zealand": "NZ"}


def hashes(path, fracs=(0.2, 0.5, 0.8)):
    c = cv2.VideoCapture(str(path))
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for p in fracs:
        c.set(cv2.CAP_PROP_POS_FRAMES, int(n * p))
        ok, fr = c.read()
        if ok:
            out.append(imagehash.phash(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))))
    return out


def probe(path):
    c = cv2.VideoCapture(str(path))
    return int(c.get(cv2.CAP_PROP_FRAME_COUNT)), c.get(cv2.CAP_PROP_FPS)


def hf_rows():
    rows = []
    for s in ("train", "val", "test"):
        for line in open(HF / f"{s}.jsonl"):
            r = json.loads(line)
            o, resp = r["response"]["outcome"].lower(), r["response"]
            if "bye" in o:
                continue
            if o == "4 runs":
                lab, sub = "boundary", "four"
            elif o == "6 runs":
                lab, sub = "boundary", "six"
            else:
                lab, sub = "no_event", ""
            pair = sorted({TEAM.get(resp["batting_team"], resp["batting_team"]),
                           TEAM.get(resp["bowling_team"], resp["bowling_team"])})
            rows.append((HF / "videos" / r["video"], "ext_hf__" + Path(r["video"]).stem,
                         "hf_" + "-".join(pair), lab, sub, "hf:" + o))
    return rows


def kw_rows():
    m = {"Wide Balls": ("wide", ""), "Legal Balls": ("no_event", ""), "LBW": ("no_event", "lbw")}
    rows = []
    for f in sorted(KW.glob("*/*/*.mp4")):
        if "mirr" in f.name.lower() or f.parent.name not in m:
            continue
        lab, tag = m[f.parent.name]
        cid = "ext_kw__" + f.parent.name.split()[0].lower() + "_" + f.parent.parent.name + "_" + \
              f.stem.replace(" ", "")
        rows.append((f, cid, "kw_kaggle_wide", lab, "", "kw:" + (tag or f.parent.name.split()[0].lower())))
    return rows


def main():
    test_hashes = []
    for r in csv.DictReader(open(OUT / "clips.csv")):
        if r["split"] == "test":
            test_hashes += hashes(OUT / f"{r['clip_id']}.mp4")
    seen, out, dropped = [], [], {"test_overlap": 0, "duplicate": 0}
    for src, cid, group, lab, sub, tag in hf_rows() + kw_rows():
        h = hashes(src)
        if any(min(a - b for b in test_hashes) <= 6 for a in h):
            dropped["test_overlap"] += 1
            continue
        if any(sum(a - b <= 6 for a, b in zip(h, s)) >= 2 for s in seen):
            dropped["duplicate"] += 1
            continue
        seen.append(h)
        n, fps = probe(src)
        shutil.copy(src, OUT / f"{cid}.mp4")
        out.append(dict(clip_id=cid, video_id=cid.split("__")[0], group=group, split="train", proposal_id="",
                        src_start_frame=0, src_end_frame=n, src_fps=round(fps, 3), label=lab, sublabel=sub,
                        tag=tag))
    with open(OUT / "external.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    import collections
    print("dropped:", dropped)
    print(collections.Counter((r["group"][:2], r["label"]) for r in out))
    print(len(out), "external clips written to data/clips/external.csv")


if __name__ == "__main__":
    main()
