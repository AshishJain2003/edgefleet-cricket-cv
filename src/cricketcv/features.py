"""Pass 2: turn the cached perception of one delivery clip into
  * per-shot views and per-track roles (used by the renderer / exporter)
  * one feature vector for the event classifier

Feature groups (see PLAN.md §2 [H]):
  view_*      time fraction per camera view, cut rate, length of the first pitch-view shot
  cam_*       camera motion after the ball is played (boundary => long fast pans)
  bat_*       batter movement along the pitch (runs => both batters travel / swap ends)
  keep_*      wicketkeeper lateral movement (wide => keeper moves across to collect)
  strk_*      striker lateral movement
  sig_*       umpire signal scores (max and top-5 mean over the clip)
  ball_*      ball trajectory in the delivery shot relative to the striker (see ball.py); NaN when the
              ball pass has not been run or no ball is tracked
  CLIP        mean embedding of the first pitch-view shot and of the rest (kept separately;
              reduced by PCA inside the CV folds)
  zs_*        zero-shot CLIP scores for fixed cricket-action prompts after the ball is played
              (catch, celebration, chase to the rope, batters running, keeper dive, ...)
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .ball import BALL_FEATURES, ball_features, load_ball, track_ball
from .l14 import l14_features, load_l14
from .pose_signals import SIGNALS, track_signal_scores
from .roles import resolve_shot
from .views import VIEW_CLASSES


_ZS = {}


def _zs_protos():
    """(concept names, unit text embeddings) from weights/zs_text.npz, or None if not built."""
    if "v" not in _ZS:
        p = Path(__file__).resolve().parents[2] / "weights/zs_text.npz"
        if p.exists():
            z = np.load(p)
            _ZS["v"] = ([str(n) for n in z["names"]], z["protos"].astype(np.float32))
        else:
            _ZS["v"] = None
    return _ZS["v"]


def load_cache(d: Path) -> dict:
    d = Path(d)
    kp = np.load(d / "umpire_kps.npz")
    ce = np.load(d / "clip_emb.npz")
    tc = d / "track_clip.json"
    ball_raw, ball_stride = load_ball(d)
    l14_frames, l14_emb = load_l14(d)
    return dict(ball_raw=ball_raw, ball_stride=ball_stride, l14_frames=l14_frames, l14_emb=l14_emb,
                track_clip=json.load(open(tc)) if tc.exists() else None,
                meta=json.load(open(d / "meta.json")), shots=json.load(open(d / "shots.json")),
                dets=pd.read_parquet(d / "dets.parquet"), frames=pd.read_parquet(d / "frames.parquet"),
                kp_index=kp["index"], kps=kp["kps"], emb_frames=ce["frames"], emb=ce["emb"])


def shot_views(c: dict, view_clf) -> list[tuple[str, float, np.ndarray]]:
    """(view, confidence, probs) per shot from the sampled CLIP embeddings."""
    out = []
    ef, E = c["emb_frames"], c["emb"]
    P = view_clf.predict_proba_from_emb(E) if len(E) else np.zeros((0, len(VIEW_CLASSES)))
    for a, b in c["shots"]:
        m = (ef >= a) & (ef < b)
        if m.any():
            p = P[m].mean(0)
        elif len(ef):
            p = P[int(np.argmin(np.abs(ef - (a + b) / 2)))]
        else:
            p = np.ones(len(VIEW_CLASSES)) / len(VIEW_CLASSES)
        out.append((VIEW_CLASSES[int(p.argmax())], float(p.max()), p))
    return out


def assign_roles(c: dict, views) -> dict[int, tuple[str, float]]:
    meta = c["meta"]
    roles = {}
    dets = c["dets"]
    for sid, (a, b) in enumerate(c["shots"]):
        sd = dets[(dets.shot_id == sid) & (dets.track_id >= 0)].to_dict("records")
        roles.update(resolve_shot(sd, meta["fps"], meta["width"], meta["height"], views[sid][0] == "pitch_view",
                                  c.get("track_clip")))
    return roles


def umpire_signal_series(c: dict, fps: float) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """track_id -> (frames, scores (N, len(SIGNALS)))"""
    res = {}
    idx, kps = c["kp_index"], c["kps"]
    if len(idx) == 0:
        return res
    by_t = defaultdict(list)
    for i, (f, t) in enumerate(idx):
        by_t[int(t)].append((int(f), i))
    for t, lst in by_t.items():
        lst.sort()
        frames = np.array([f for f, _ in lst])
        res[t] = (frames, track_signal_scores(kps[[i for _, i in lst]], fps))
    return res


def _track_xy(dets: pd.DataFrame, tid: int):
    d = dets[dets.track_id == tid].sort_values("frame")
    return d.frame.values, 0.5 * (d.x1.values + d.x2.values), d.y2.values, (d.y2 - d.y1).values


def delivery_features(c: dict, view_clf) -> tuple[dict, np.ndarray, dict]:
    meta = c["meta"]
    fps, W, H = meta["fps"], meta["width"], meta["height"]
    shots = c["shots"]
    views = shot_views(c, view_clf)
    roles = assign_roles(c, views)
    total = max(1, shots[-1][1] - shots[0][0])
    f: dict[str, float] = {}

    # --- view structure
    for v in VIEW_CLASSES:
        f[f"view_{v}"] = sum(b - a for (a, b), vw in zip(shots, views) if vw[0] == v) / total
    f["view_cuts_per_10s"] = (len(shots) - 1) / (total / fps) * 10
    f["dur_s"] = total / fps
    first_pitch = next((i for i, vw in enumerate(views) if vw[0] == "pitch_view"), None)
    fp = shots[first_pitch] if first_pitch is not None else shots[0]
    f["first_pitch_shot_s"] = (fp[1] - fp[0]) / fps if first_pitch is not None else 0.0
    f["has_pitch_view"] = float(first_pitch is not None)

    # --- camera motion after the first pitch-view shot (and late in it: camera following the ball)
    fr = c["frames"]
    after = fr[fr.frame >= fp[1]]
    mag = np.hypot(after.cam_dx, after.cam_dy) if len(after) else np.array([0.0])
    f["cam_after_mean"], f["cam_after_p90"] = float(np.mean(mag)), float(np.percentile(mag, 90))
    late = fr[(fr.frame >= fp[0] + 0.5 * (fp[1] - fp[0])) & (fr.frame < fp[1])]
    lm = np.hypot(late.cam_dx, late.cam_dy) if len(late) else np.array([0.0])
    f["cam_pitch_late_mean"] = float(np.mean(lm))

    # --- player dynamics inside the first pitch-view shot
    dets = c["dets"]
    d0 = dets[(dets.frame >= fp[0]) & (dets.frame < fp[1]) & (dets.track_id >= 0)]
    tids = set(d0.track_id.unique())
    striker = [t for t in tids if roles.get(t, ("",))[0] == "Striker"]
    nonstr = [t for t in tids if roles.get(t, ("",))[0] == "Non-Striker"]
    keeper = [t for t in tids if roles.get(t, ("",))[0] == "Wicketkeeper"]

    def disp(t, axis):
        fr_, x, y, h = _track_xy(d0, t)
        if len(x) < 3:
            return 0.0, 0.0
        ref_h = np.median(h) + 1e-6
        v = x if axis == "x" else y
        return float(np.max(np.abs(v - v[: max(1, len(v) // 10)].mean())) / ref_h), float(len(x) / fps)

    f["strk_lat"] = max([disp(t, "x")[0] for t in striker], default=0.0)
    f["strk_long"] = max([disp(t, "y")[0] for t in striker], default=0.0)
    f["nstr_long"] = max([disp(t, "y")[0] for t in nonstr], default=0.0)
    f["keep_lat"] = max([disp(t, "x")[0] for t in keeper], default=0.0)
    f["bat_run"] = max(f["strk_long"], f["nstr_long"])
    # presence flags, not counts: track counts grow with clip length / number of cuts (a source shortcut)
    f["both_batters_seen"] = float(len(striker) > 0 and len(nonstr) > 0)
    f["keeper_seen"] = float(len(keeper) > 0)
    # mean number of tracked people in pitch view (crowded aftermath vs. static)
    f["people_pitch_mean"] = float(d0.groupby("frame").size().mean()) if len(d0) else 0.0

    # --- ball trajectory in the delivery shot (relative to the striker's median box)
    sbox = None
    if striker:
        ds = d0[d0.track_id.isin(striker)]
        sbox = np.median(ds[["x1", "y1", "x2", "y2"]].values, axis=0)
    if c.get("ball_raw") is not None:
        btrack = track_ball(c["ball_raw"], c["shots"], fps, W, H, c.get("ball_stride", 1))
        f.update(ball_features(btrack, tuple(fp), sbox, fps, H, c.get("ball_stride", 1)))
    else:
        btrack = None
        f.update({k: np.nan for k in BALL_FEATURES})

    # --- umpire signals over the whole clip
    # only score signals from tracks whose fused role is Umpire (the detector alone sometimes calls
    # celebrating fielders "umpire"; the CLIP-fused role is much more reliable, see REPORT)
    sig = {t: v for t, v in umpire_signal_series(c, fps).items() if roles.get(t, ("",))[0] == "Umpire"}
    allsc = np.concatenate([s for _, s in sig.values()]) if sig else np.zeros((0, len(SIGNALS)))
    for j, k in enumerate(SIGNALS):
        col = allsc[:, j] if len(allsc) else np.zeros(1)
        f[f"sig_{k}_max"] = float(col.max())
        f[f"sig_{k}_top5"] = float(np.sort(col)[-5:].mean())
    # fraction of clip frames with a scored umpire pose (a count would grow with clip length)
    f["umpire_kp_frac"] = float(len(allsc)) / max(1.0, total)

    # --- CLIP context
    ef, E = c["emb_frames"], c["emb"]
    dim = E.shape[1] if len(E) else 512
    # exclude frames of shots classified as broadcast graphics (e.g. a big "4"/"6" splash): that is a
    # broadcaster shortcut, not visual understanding of the delivery
    not_gfx = np.ones(len(ef), bool)
    for (a, b), vw in zip(shots, views):
        if vw[0] == "graphics":
            not_gfx &= ~((ef >= a) & (ef < b))
    m1 = (ef >= fp[0]) & (ef < fp[1]) & not_gfx
    m2 = (ef >= fp[1]) & not_gfx
    e1 = E[m1].mean(0) if m1.any() else np.zeros(dim)
    e2 = E[m2].mean(0) if m2.any() else np.zeros(dim)
    emb = np.concatenate([e1, e2]).astype(np.float32)

    # --- zero-shot "aftermath" concepts: CLIP similarity to a FIXED list of cricket-action prompts
    # (scripts/make_zs_prompts.py), from the second half of the delivery shot onwards. Mean and p90 over
    # frames (not max/count, which grow with clip length). Graphics shots stay excluded.
    zs = _zs_protos()
    if zs is not None:
        names, protos = zs
        mz = (ef >= fp[0] + 0.5 * (fp[1] - fp[0])) & not_gfx
        if mz.any():
            lg = 100.0 * E[mz] @ protos.T
            lg -= lg.max(1, keepdims=True)
            pz = np.exp(lg)
            pz /= pz.sum(1, keepdims=True)
            for j, nm in enumerate(names):
                f[f"zs_{nm}_mean"] = float(pz[:, j].mean())
                f[f"zs_{nm}_p90"] = float(np.percentile(pz[:, j], 90))
        else:
            for nm in names:
                f[f"zs_{nm}_mean"] = f[f"zs_{nm}_p90"] = np.nan

    # --- ViT-L-14 context (if the l14 pass has been run): lz_* concept features + context embedding
    emb_l14 = None
    lf = c.get("l14_frames")
    if lf is not None and len(lf):
        keep = np.ones(len(lf), bool)
        for (a, b), vw in zip(shots, views):
            if vw[0] == "graphics":
                keep &= ~((lf >= a) & (lf < b))
        fl, emb_l14 = l14_features(lf, c["l14_emb"], fp, keep)
        f.update(fl)

    extras = dict(views=views, roles=roles, signals=sig, first_pitch_shot=fp, ball_track=btrack,
                  emb_l14=emb_l14)
    return f, emb, extras
