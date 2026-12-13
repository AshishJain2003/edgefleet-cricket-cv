"""End-to-end inference on a video: cached perception -> deliveries -> outcome + roles -> MP4 + JSON/CSV.

  segment_deliveries  : a delivery starts at each pitch-view shot >= 1.2 s and runs to the next one
  predict_delivery    : event probabilities (+ four/six), event onset frame
  export / render     : per-frame JSON, per-person CSV, per-delivery CSV, overlay MP4
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .event_model import CLASSES, FOUR_SIX_COLS
from .features import delivery_features, load_cache, shot_views
from .pose_signals import SIGNALS
from .render import draw_frame
from .video_io import H264Writer, iter_frames

MIN_PITCH_SHOT_S = 1.2
MAX_DELIVERY_S = 30.0
SIGNAL_TO_CLASS = {"wide": "wide", "leg_bye": "leg_bye", "four": "boundary", "six": "boundary"}


def slice_cache(c: dict, a: int, b: int) -> dict:
    shots = [[max(s0, a), min(s1, b)] for s0, s1 in c["shots"] if s1 > a and s0 < b]
    old_ids = [i for i, (s0, s1) in enumerate(c["shots"]) if s1 > a and s0 < b]
    remap = {o: n for n, o in enumerate(old_ids)}
    dets = c["dets"][(c["dets"].frame >= a) & (c["dets"].frame < b)].copy()
    dets["shot_id"] = dets.shot_id.map(remap)
    frames = c["frames"][(c["frames"].frame >= a) & (c["frames"].frame < b)].copy()
    frames["shot_id"] = frames.shot_id.map(remap)
    km = (c["kp_index"][:, 0] >= a) & (c["kp_index"][:, 0] < b) if len(c["kp_index"]) else np.zeros(0, bool)
    em = (c["emb_frames"] >= a) & (c["emb_frames"] < b)
    lf = c.get("l14_frames")
    lm = (lf >= a) & (lf < b) if lf is not None else None
    meta = dict(c["meta"], start=a, end=b)
    br = c.get("ball_raw")
    br = br[(br.frame >= a) & (br.frame < b)] if br is not None else None
    return dict(ball_raw=br, ball_stride=c.get("ball_stride", 1),
                l14_frames=lf[lm] if lf is not None else None,
                l14_emb=c["l14_emb"][lm] if lf is not None else None,
                track_clip=c.get("track_clip"), meta=meta, shots=shots, dets=dets, frames=frames,
                kp_index=c["kp_index"][km],
                kps=c["kps"][km], emb_frames=c["emb_frames"][em], emb=c["emb"][em])


def segment_deliveries(c: dict, view_clf) -> list[tuple[int, int]]:
    fps = c["meta"]["fps"]
    views = shot_views(c, view_clf)
    starts = [s0 for (s0, s1), v in zip(c["shots"], views)
              if v[0] == "pitch_view" and (s1 - s0) / fps >= MIN_PITCH_SHOT_S]
    end_all = c["shots"][-1][1]
    if not starts:
        return [(c["shots"][0][0], end_all)]
    segs = []
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else end_all
        segs.append((s, min(e, s + int(MAX_DELIVERY_S * fps))))
    return segs


def predict_delivery(c_seg: dict, view_clf, model, four_six=None) -> dict:
    f, emb, extras = delivery_features(c_seg, view_clf)
    if hasattr(model, "predict_from"):  # OutcomeModel (13 Dec rebuild): builds its own inputs
        probs = model.predict_from(f, emb, extras.get("emb_l14"))
    else:
        X = np.concatenate([np.array([f[k] for k in model.struct_cols], np.float32), emb])[None]
        probs = model.predict_proba(X)[0]
    label = CLASSES[int(probs.argmax())]
    sub = None
    if label == "boundary" and four_six is not None:
        p6 = four_six.predict_proba(np.array([[f[k] for k in FOUR_SIX_COLS]]))[0]
        sub = four_six.classes_[int(np.argmax(p6))]
    # onset: first strong matching umpire signal, else end of the first pitch-view shot
    onset = extras["first_pitch_shot"][1]
    for t, (frames, sc) in extras["signals"].items():
        for j, k in enumerate(SIGNALS):
            if SIGNAL_TO_CLASS.get(k) == label:
                hit = np.where(sc[:, j] > 0.5)[0]
                if len(hit):
                    onset = min(onset, int(frames[hit[0]]))
    # always leave the verdict on screen for at least 1.5 s of the segment
    fps = c_seg["meta"]["fps"]
    seg_start, seg_end = c_seg["shots"][0][0], c_seg["shots"][-1][1]
    onset = int(min(onset, max(seg_start, seg_end - int(1.5 * fps))))
    return dict(label=label, sublabel=sub, confidence=float(probs.max()),
                probs={k: float(v) for k, v in zip(CLASSES, probs)}, onset=int(onset), features=f,
                views=extras["views"], roles=extras["roles"], shots=c_seg["shots"])


def run_video(video: str, cache_dir: str, out_dir: str, view_clf, model, four_six=None, render=True) -> dict:
    c = load_cache(cache_dir)
    fps = c["meta"]["fps"]
    W = float(c["meta"]["width"])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(video).stem
    segs = segment_deliveries(c, view_clf)
    deliveries = []
    for i, (a, b) in enumerate(segs):
        p = predict_delivery(slice_cache(c, a, b), view_clf, model, four_six)
        p.update(delivery_id=i, start_frame=a, end_frame=b)
        deliveries.append(p)

    # per-frame lookup tables over the WHOLE video (frames outside any delivery still get views/roles)
    from .features import assign_roles
    views_all = shot_views(c, view_clf)
    frame_view = {}
    for (s0, s1), v in zip(c["shots"], views_all):
        for fidx in range(s0, s1):
            frame_view[fidx] = (v[0], v[1])
    role_of = assign_roles(c, views_all)
    dets_by_frame = {k: g for k, g in c["dets"][c["dets"].track_id >= 0].groupby("frame")}
    from .ball import track_ball
    # ball only in wide shots: in close-ups the detector fires on round logos (e.g. on caps)
    ball_shots = [s for s, v in zip(c["shots"], views_all) if v[0] in ("pitch_view", "outfield")]
    btrack = track_ball(c.get("ball_raw"), ball_shots, fps, c["meta"]["width"], c["meta"]["height"],
                        c.get("ball_stride", 1))
    ball_at = {int(r.frame): r for r in btrack.itertuples()}
    trail_len = max(3, int(0.5 * fps))

    def delivery_at(fidx):
        for p in deliveries:
            if p["start_frame"] <= fidx < p["end_frame"]:
                return p
        return None

    frames_json, person_rows = [], []
    a0, b0 = c["meta"]["start"], c["meta"]["end"]
    writer = None
    frame_iter = iter_frames(video, a0, b0) if render else ((f, None) for f in range(a0, b0))
    for fidx, img in frame_iter:
        p = delivery_at(fidx)
        view, vconf = frame_view.get(fidx, ("unknown", 0.0))
        persons = []
        if fidx in dets_by_frame:
            for r in dets_by_frame[fidx].itertuples():
                role, rc = role_of.get(int(r.track_id), ("Other Person", 0.3))
                persons.append(dict(track_id=int(r.track_id), role=role, role_conf=round(float(rc), 3),
                                    det_conf=round(float(r.conf), 3),
                                    bbox_xyxy=[round(float(r.x1), 1), round(float(r.y1), 1),
                                               round(float(r.x2), 1), round(float(r.y2), 1)],
                                    role_context="pitch_view" if view == "pitch_view" else "non_pitch_view"))
        event = None
        if p is not None:
            event = dict(label=p["label"], sublabel=p["sublabel"], confidence=round(p["confidence"], 3),
                         probs={k: round(v, 3) for k, v in p["probs"].items()}, active=fidx >= p["onset"])
        br = ball_at.get(fidx)
        ball = None if br is None else dict(x=round(float(br.x), 1), y=round(float(br.y), 1),
                                            conf=round(float(br.conf), 3), interpolated=bool(br.interp))
        trail = [(ball_at[f].x, ball_at[f].y) for f in range(fidx - trail_len, fidx + 1) if f in ball_at]
        for k in range(len(trail) - 1, 0, -1):  # cut at a jump (camera zoom/pan between points)
            if np.hypot(trail[k][0] - trail[k - 1][0], trail[k][1] - trail[k - 1][1]) > 0.05 * W:
                trail = trail[k:]
                break
        frames_json.append(dict(frame_idx=fidx, timestamp_s=round(fidx / fps, 3), view=view,
                                view_conf=round(vconf, 3), delivery_id=None if p is None else p["delivery_id"],
                                event=event, persons=persons, ball=ball))
        for q in persons:
            person_rows.append(dict(frame_idx=fidx, timestamp_s=round(fidx / fps, 3), track_id=q["track_id"],
                                    role=q["role"], role_conf=q["role_conf"], det_conf=q["det_conf"],
                                    x1=q["bbox_xyxy"][0], y1=q["bbox_xyxy"][1], x2=q["bbox_xyxy"][2],
                                    y2=q["bbox_xyxy"][3], role_context=q["role_context"]))
        if render:
            if writer is None:
                writer = H264Writer(out / f"{stem}_annotated.mp4", fps, (img.shape[1], img.shape[0]))
            flash = p is not None and p["onset"] <= fidx < p["onset"] + int(fps)
            writer.write(draw_frame(img, persons, event, view, None if p is None else p["delivery_id"], flash,
                                    ball=ball, ball_trail=trail))
    if writer is not None:
        writer.close()

    meta = dict(video=Path(video).name, fps=fps, width=c["meta"]["width"], height=c["meta"]["height"],
                n_frames=len(frames_json))
    json.dump(dict(meta=meta, frames=frames_json), open(out / f"{stem}.frames.json", "w"))
    pd.DataFrame(person_rows).to_csv(out / f"{stem}.persons.csv", index=False)
    with open(out / f"{stem}.deliveries.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["delivery_id", "start_frame", "end_frame", "start_s", "end_s", "label", "sublabel",
                    "confidence", "onset_frame"] + [f"p_{k}" for k in CLASSES])
        for p in deliveries:
            w.writerow([p["delivery_id"], p["start_frame"], p["end_frame"], round(p["start_frame"] / fps, 2),
                        round(p["end_frame"] / fps, 2), p["label"], p["sublabel"] or "",
                        round(p["confidence"], 3), p["onset"]] + [round(p["probs"][k], 3) for k in CLASSES])
    return dict(deliveries=len(deliveries), frames=len(frames_json), out=str(out))
