"""Cut wide / normal / boundary deliveries from LCric (Agarwal et al. 2023, "Building Scalable Video
Understanding Benchmarks through Sports", https://github.com/asap-benchmark/lcric-downloader).

LCric gives, per ball of full-match YouTube streams, the frame span between two scoreboard updates plus
OCR-derived runs and WIDE / OUT flags. Labels are automatic (scoreboard OCR), so they are noisier than the
hand labels; the report treats LCric as a separate source.

Matches are grouped (multi-day games are one match, one CV group each). Per match: as many random
non-wide non-boundary balls (no_event) as the match has wides (cap), plus two boundaries. All TRAIN.
WIDE-flagged balls are not used: checked against the on-screen scoreboard, the flag did not line up.

  usage: python scripts/import_lcric.py --annots <dir with per-match folders> --links lcric_video_links.csv
Writes data/clips/ext_lc__*.mp4 and data/clips/external_lcric.csv.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/clips"
FIELDS = ["clip_id", "video_id", "group", "split", "proposal_id", "src_start_frame", "src_end_frame",
          "src_fps", "label", "sublabel", "tag"]
YTDLP = str(ROOT / ".venv/bin/yt-dlp")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def match_of(name):
    return re.sub(r"_day\d+$", "", name)


def video_fps(url):
    out = subprocess.run([YTDLP, "--skip-download", "--no-warnings", "--print", "%(fps)s", url],
                         capture_output=True, text=True, timeout=120).stdout.strip().splitlines()
    return float(out[-1]) if out and out[-1] not in ("NA", "None") else None


def cut(url, t0, t1, dst):
    if dst.exists():
        return True
    tmp = dst.with_suffix(".part.mp4")
    subprocess.run([YTDLP, "-q", "--no-warnings", "--ffmpeg-location", FFMPEG, "-f",
                    "bv*[height<=480][ext=mp4]/b[height<=480]", "--download-sections", f"*{t0:.2f}-{t1:.2f}",
                    "--force-keyframes-at-cuts", "-o", str(tmp), url], capture_output=True, timeout=600)
    if tmp.exists() and cv2.VideoCapture(str(tmp)).get(cv2.CAP_PROP_FRAME_COUNT) > 30:
        tmp.rename(dst)
        return True
    tmp.unlink(missing_ok=True)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annots", required=True)
    ap.add_argument("--links", required=True)
    ap.add_argument("--max-wides", type=int, default=12)
    ap.add_argument("--min-wides", type=int, default=3, help="skip matches with fewer wides")
    ap.add_argument("--test-frac", type=float, default=0.34)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    links = {r[0]: r[1].rstrip("&") for r in csv.reader(open(a.links)) if r and r[0].strip()}

    balls = {}
    for f in sorted(Path(a.annots).glob("*/*_dict.json")):
        name = f.parent.name
        if "youtube.com" not in links.get(name, ""):
            continue
        for b in json.load(open(f)):
            balls.setdefault(match_of(name), []).append((name, b))
    matches = sorted(m for m, bs in balls.items() if sum("WIDE" in b["stats"] for _, b in bs) >= a.min_wides)
    # deterministic split by match-name hash (stable when more matches are added), fixed before any
    # model sees LCric
    order = sorted(matches)
    split = {m: ("ext_test" if int(hashlib.md5(m.encode()).hexdigest()[:8], 16) / 16**8 < a.test_frac
                 else "train") for m in order}
    print({m: (split[m], sum("WIDE" in b["stats"] for _, b in balls[m])) for m in order})

    rng = random.Random(0)
    plan = []
    for m in order:
        bs = balls[m]
        wides = [x for x in bs if "WIDE" in x[1]["stats"]]
        rng.shuffle(wides)
        wides = wides[:a.max_wides]
        normal = [x for x in bs if "WIDE" not in x[1]["stats"] and x[1]["runs"] not in (4, 6)]
        bnd = [x for x in bs if "WIDE" not in x[1]["stats"] and x[1]["runs"] in (4, 6)]
        n_norm = max(3, len(wides))
        sel = ([(x, "wide", "") for x in wides] + [(x, "no_event", "") for x in rng.sample(normal, n_norm)] +
               [(x, "boundary", "four" if x[1]["runs"] == 4 else "six") for x in rng.sample(bnd, min(2, len(bnd)))])
        plan += [(m, name, b, lab, sub) for (name, b), lab, sub in sel]
    # LCric's WIDE flag did not line up with a wide in the video when the scoreboard was read at span
    # start/end (see data/SOURCES.md), so wides are dropped; with no wides there is no use for a separate
    # LCric test split, and every kept clip is TRAIN. Sampling above is unchanged, so the same clips result.
    plan = [x for x in plan if x[3] != "wide"]
    split = {m: "train" for m in split}
    print(len(plan), "deliveries planned")
    if a.dry_run:
        return

    fps_cache, rows = {}, []
    for m, name, b, lab, sub in plan:
        url = links[name]
        if name not in fps_cache:
            fps_cache[name] = video_fps(url)
        fps = fps_cache[name]
        if not fps:
            continue
        # the span runs from the previous scoreboard update to this one; the delivery, umpire signal
        # and score change fall in its last ~10 s (checked by hand on sampled spans)
        t_end = b["end"] / fps
        t0, t1 = max(b["start"] / fps, t_end - 12.0), t_end + 2.0
        cid = f"ext_lc__{name}__{str(b['overs']).replace('.', '_')}_{b['start']}"
        dst = OUT / f"{cid}.mp4"
        if not cut(url, t0, t1, dst):
            print("failed:", cid)
            continue
        n = int(cv2.VideoCapture(str(dst)).get(cv2.CAP_PROP_FRAME_COUNT))
        rows.append(dict(clip_id=cid, video_id=f"lcric_{name}", group="lc_" + m, split=split[m], proposal_id="",
                         src_start_frame=b["start"], src_end_frame=b["end"], src_fps=fps, label=lab, sublabel=sub,
                         tag=f"lcric:runs={b['runs']}:{'|'.join(b['stats'])}"))
        print(len(rows), cid, lab, flush=True)
    with open(OUT / "external_lcric.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    import collections
    print(collections.Counter((r["split"], r["label"]) for r in rows))


if __name__ == "__main__":
    main()
