"""Keyboard labeller for delivery outcomes.

Plays each auto-proposed delivery segment; press ONE key to label it and jump to the next.
Progress is saved after every key press (data/manifests/event_labels.csv), so you can quit any
time and resume later.

usage:  .venv/bin/python scripts/label_events.py                 # all videos with proposals
        .venv/bin/python scripts/label_events.py --video GArfA0-UVgo

LABEL KEYS
  w  Wide                  l  Leg bye
  4  Boundary - four       6  Boundary - six
  n  Normal delivery (dot ball, runs off the bat, wicket)
  b  Bye / no-ball / other extra   (stored as normal + tag)
  h  Hard / compound case  (e.g. leg-bye FOUR, wide that runs for byes) -> kept out of training
  r  Replay of the previous ball (not a new delivery)
  x  Not a delivery / junk (skip)
CONTROL KEYS
  space pause/play   z restart clip   a / d  back / forward 2 s
  + / -  faster / slower   c  extend clip by 5 s   e  end clip at current frame
  u  undo last label   q  quit (progress is saved)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
LABELS_CSV = ROOT / "data/manifests/event_labels.csv"
PROPOSALS = ROOT / "data/manifests/proposals"
RAW = ROOT / "data/raw"
FIELDS = ["video_id", "group", "proposal_id", "start_frame", "end_frame", "label", "sublabel", "tag",
          "labeled_at"]

KEYMAP = {
    ord("w"): ("wide", "", ""),
    ord("l"): ("leg_bye", "", ""),
    ord("4"): ("boundary", "four", ""),
    ord("6"): ("boundary", "six", ""),
    ord("n"): ("no_event", "", ""),
    ord("b"): ("no_event", "", "other_extra"),
    ord("h"): ("hard_case", "", ""),
    ord("r"): ("replay", "", ""),
    ord("x"): ("skip", "", ""),
}
HELP = "w wide | l legbye | 4 four | 6 six | n normal | b bye/nb | h hard | r replay | x skip   " \
       "[space pause  z restart  a/d -/+2s  +/- speed  c +5s  e end-here  u undo  q quit]"


def load_groups() -> dict[str, str]:
    with open(ROOT / "data/manifests/sources.csv") as f:
        return {r["video_id"]: r["group"] for r in csv.DictReader(f)}


def load_labels() -> list[dict]:
    if not LABELS_CSV.exists():
        return []
    with open(LABELS_CSV) as f:
        return list(csv.DictReader(f))


def save_labels(rows: list[dict]) -> None:
    LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
    tmp = LABELS_CSV.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(LABELS_CSV)


def overlay(frame, lines, color=(255, 255, 255)):
    y = 22
    for i, t in enumerate(lines):
        c = color if i else (0, 255, 255)
        cv2.putText(frame, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 1, cv2.LINE_AA)
        y += 22
    return frame


def counts(rows):
    c = {}
    for r in rows:
        k = r["label"] + (f"/{r['sublabel']}" if r["sublabel"] else "")
        c[k] = c.get(k, 0) + 1
    return "  ".join(f"{k}:{v}" for k, v in sorted(c.items()))


def play_and_label(cap, fps, seg, title_lines, speed_state, all_rows):
    """Returns (key, end_frame) where key is a label key, 'u' or 'q'."""
    start, end = seg["start_frame"], seg["end_frame"]
    pos = start
    cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
    paused = False
    frame = None
    while True:
        speed = speed_state[0]
        step = max(1, int(round(speed)))
        if not paused and pos < end:
            ok, fr = cap.read()
            for _ in range(step - 1):
                cap.grab()
            if not ok:
                pos = end
            else:
                frame = fr
                pos += step
        if frame is None:
            ok, frame = cap.read()
            if not ok:
                return ord("x"), end
        disp = cv2.resize(frame, (960, int(960 * frame.shape[0] / frame.shape[1])))
        t_rel = (min(pos, end) - start) / fps
        status = "PAUSED" if paused else ("END - press a label key" if pos >= end else "playing")
        lines = title_lines + [f"t={t_rel:5.1f}s / {(end - start) / fps:.1f}s   speed x{speed:.1f}   {status}",
                               counts(all_rows), HELP[:88], HELP[88:]]
        cv2.imshow("label_events", overlay(disp, lines))
        delay = int(1000 * step / (fps * speed)) if (not paused and pos < end) else 30
        k = cv2.waitKey(max(1, delay)) & 0xFF
        if k == 255:
            continue
        if k in KEYMAP or k in (ord("u"), ord("q")):
            return k, end
        if k == ord(" "):
            paused = not paused
        elif k == ord("z"):
            pos = start
            cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            paused = False
        elif k == ord("a"):
            pos = max(start, pos - int(2 * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        elif k == ord("d"):
            pos = min(end - 1, pos + int(2 * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        elif k in (ord("+"), ord("=")):
            speed_state[0] = min(4.0, speed + 0.5)
        elif k in (ord("-"), ord("_")):
            speed_state[0] = max(0.5, speed - 0.5)
        elif k == ord("c"):
            end = end + int(5 * fps)
            paused = False
        elif k == ord("e"):
            end = max(start + 1, pos)
        seg["end_frame"] = end


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", nargs="*", help="video ids (default: all with proposals)")
    ap.add_argument("--speed", type=float, default=2.0, help="initial playback speed")
    args = ap.parse_args()

    groups = load_groups()
    rows = load_labels()
    done = {(r["video_id"], int(r["proposal_id"])) for r in rows}
    vids = args.video or [p.stem for p in sorted(PROPOSALS.glob("*.csv"))]
    speed_state = [args.speed]
    print(__doc__)

    for vid in vids:
        prop_file = PROPOSALS / f"{vid}.csv"
        video = RAW / f"{vid}.mp4"
        if not prop_file.exists() or not video.exists():
            print(f"skip {vid}: missing proposals or video")
            continue
        with open(prop_file) as f:
            props = [dict(proposal_id=int(r["proposal_id"]), start_frame=int(r["start_frame"]),
                          end_frame=int(r["end_frame"])) for r in csv.DictReader(f)]
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        i = 0
        while i < len(props):
            seg = props[i]
            if (vid, seg["proposal_id"]) in done:
                i += 1
                continue
            title = [f"{vid}  [{groups.get(vid, '?')}]   delivery {i + 1}/{len(props)}"]
            key, end = play_and_label(cap, fps, seg, title, speed_state, rows)
            if key == ord("q"):
                save_labels(rows)
                cap.release()
                cv2.destroyAllWindows()
                print(f"saved {len(rows)} labels -> {LABELS_CSV}")
                return
            if key == ord("u"):
                if rows:
                    last = rows.pop()
                    done.discard((last["video_id"], int(last["proposal_id"])))
                    save_labels(rows)
                    if last["video_id"] == vid:
                        i = next(j for j, p in enumerate(props) if p["proposal_id"] == int(last["proposal_id"]))
                continue
            label, sub, tag = KEYMAP[key]
            rows.append(dict(video_id=vid, group=groups.get(vid, ""), proposal_id=seg["proposal_id"],
                             start_frame=seg["start_frame"], end_frame=end, label=label, sublabel=sub,
                             tag=tag, labeled_at=dt.datetime.now().isoformat(timespec="seconds")))
            done.add((vid, seg["proposal_id"]))
            save_labels(rows)
            i += 1
        cap.release()
    cv2.destroyAllWindows()
    print(f"all done. {len(rows)} labels -> {LABELS_CSV}\n{counts(rows)}")


if __name__ == "__main__":
    main()
