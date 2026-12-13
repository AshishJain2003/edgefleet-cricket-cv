"""Cut every labelled delivery into its own MP4 (frame-accurate re-encode) + write clips manifest.

usage: python scripts/cut_clips.py [--out data/clips]
Writes data/clips/<video>__p<proposal>.mp4 and data/clips/clips.csv
(replays / skipped proposals are not cut).
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cricketcv.splits import split_of  # noqa: E402
from cricketcv.video_io import ffmpeg_exe, probe  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "data/clips"))
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
rows = [r for r in csv.DictReader(open(ROOT / "data/manifests/event_labels.csv"))
        if r["label"] not in ("skip", "replay")]
fps_cache = {}
man = []
for r in rows:
    vid = r["video_id"]
    src = ROOT / f"data/raw/{vid}.mp4"
    if vid not in fps_cache:
        fps_cache[vid] = probe(src).fps
    fps = fps_cache[vid]
    a0, b0 = int(r["start_frame"]), int(r["end_frame"])
    clip_id = f"{vid}__p{int(r['proposal_id']):03d}"
    dst = out / f"{clip_id}.mp4"
    if not dst.exists():
        cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{a0 / fps:.3f}", "-i", str(src),
               "-frames:v", str(b0 - a0), "-an", "-c:v", "libx264", "-crf", "22", "-preset", "veryfast",
               "-pix_fmt", "yuv420p", "-vf", "scale=-2:'min(720,ih)'", str(dst)]
        subprocess.run(cmd, check=True)
    man.append(dict(clip_id=clip_id, video_id=vid, group=r["group"], split=split_of(vid),
                    proposal_id=r["proposal_id"], src_start_frame=a0, src_end_frame=b0, src_fps=round(fps, 3),
                    label=r["label"], sublabel=r["sublabel"], tag=r["tag"]))
with open(out / "clips.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(man[0].keys()))
    w.writeheader()
    w.writerows(man)
print(f"{len(man)} clips -> {out}")
