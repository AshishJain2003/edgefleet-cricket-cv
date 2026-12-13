"""Role resolution: appearance class (from the detector) + pitch geometry + per-track smoothing.

Output roles: Striker, Non-Striker, Wicketkeeper, Umpire, Other Person
(and "Batter" when a batter is seen outside the main pitch view, where ends cannot be determined).

Assumption (documented in the report): in the main broadcast view the camera looks down the
pitch from behind the bowler, so the striker's end is the FAR end (higher up in the image, i.e.
smaller y) and the non-striker's end is the NEAR end.

Everything here runs offline per shot on cached tracks, so a track's whole history is used:
  * appearance probability of a track = confidence-weighted vote over all its detections
  * batter roles are LOCKED from the first ~0.6 s in which batters are visible (before the batters
    start running), so Striker/Non-Striker never swap when the batters cross mid-pitch
  * wicketkeeper detections are checked against the "keeper zone" behind the striker
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

APPEARANCE = ["batter", "wicketkeeper", "umpire", "other"]
ROLES = ["Striker", "Non-Striker", "Wicketkeeper", "Umpire", "Other Person"]
LOCK_WINDOW_S = 0.6
SINGLE_BATTER_FAR_Y = 0.55   # foot-y (fraction of height) above which a lone batter is at the far end


def track_appearance(dets: list[dict], clip_probs: dict | None = None) -> dict[int, np.ndarray]:
    """dets: rows with track_id, cls (int), conf. Returns track_id -> prob over APPEARANCE.

    Detector vote = confidence-weighted class histogram over the track, smoothed so no class is
    exactly 0. If CLIP crop probabilities are available for the track, the two independent experts
    are combined as a normalised product (product of experts, no tuned weights)."""
    acc: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(len(APPEARANCE)))
    for d in dets:
        if 0 <= d["cls"] < len(APPEARANCE):  # ignore classes outside the 4 appearance classes
            acc[d["track_id"]][d["cls"]] += d["conf"]
    out = {}
    for t, v in acc.items():
        if v.sum() <= 0:
            continue
        p = 0.85 * v / v.sum() + 0.15 / len(APPEARANCE)
        if clip_probs is not None and str(t) in clip_probs:
            p = p * np.asarray(clip_probs[str(t)], float)
        out[t] = p / p.sum()
    return out


def _foot(d):
    return (0.5 * (d["x1"] + d["x2"]), d["y2"])


def resolve_shot(dets: list[dict], fps: float, width: int, height: int, is_pitch_view: bool,
                 clip_probs: dict | None = None) -> dict[int, tuple[str, float]]:
    """Assign one role (+confidence) per track id appearing in this shot."""
    if not dets:
        return {}
    app = track_appearance(dets, clip_probs)
    roles: dict[int, tuple[str, float]] = {}
    frames = sorted({d["frame"] for d in dets})
    by_track = defaultdict(list)
    for d in dets:
        by_track[d["track_id"]].append(d)

    def main_class(t):
        return APPEARANCE[int(np.argmax(app[t]))]

    if not is_pitch_view:
        for t in app:
            c = main_class(t)
            name = {"batter": "Batter", "wicketkeeper": "Wicketkeeper", "umpire": "Umpire"}.get(c, "Other Person")
            roles[t] = (name, float(app[t].max()))
        return roles

    batters = [t for t in app if main_class(t) == "batter"]
    # --- lock batter ends from the first frames in which batters are visible
    first_batter_frame = min((d["frame"] for t in batters for d in by_track[t]), default=None)
    striker_foot = None
    if first_batter_frame is not None:
        lock_end = first_batter_frame + int(LOCK_WINDOW_S * fps)
        mean_foot = {}
        for t in batters:
            pts = [_foot(d) for d in by_track[t] if d["frame"] <= lock_end]
            if pts:
                mean_foot[t] = np.mean(pts, 0)
        locked = sorted(mean_foot, key=lambda t: mean_foot[t][1])  # far end (small y) first
        if len(locked) >= 2:
            s, ns = locked[0], locked[-1]
            sep = (mean_foot[ns][1] - mean_foot[s][1]) / height
            geo = 1.0 if sep > 0.15 else 0.7
            roles[s] = ("Striker", float(app[s][0]) * geo)
            roles[ns] = ("Non-Striker", float(app[ns][0]) * geo)
            striker_foot = mean_foot[s]
            for t in locked[1:-1]:          # a third "batter" (e.g. runner / misdetection)
                roles[t] = ("Other Person", 0.5)
        elif len(locked) == 1:
            t = locked[0]
            far = mean_foot[t][1] / height < SINGLE_BATTER_FAR_Y
            roles[t] = ("Striker" if far else "Non-Striker", float(app[t][0]) * 0.75)
            if far:
                striker_foot = mean_foot[t]
        # batter tracks that first appear after the lock window: take the end not yet occupied
        taken = {r for r, _ in roles.values()}
        for t in batters:
            if t in roles:
                continue
            fy = np.mean([_foot(d)[1] for d in by_track[t]]) / height
            if "Striker" not in taken and (fy < SINGLE_BATTER_FAR_Y or "Non-Striker" in taken):
                roles[t] = ("Striker", float(app[t][0]) * 0.6)
            elif "Non-Striker" not in taken:
                roles[t] = ("Non-Striker", float(app[t][0]) * 0.6)
            else:
                roles[t] = ("Other Person", 0.4)
            taken.add(roles[t][0])

    # --- keeper zone check / promotion
    def in_keeper_zone(t):
        if striker_foot is None:
            return None
        fx, fy = np.mean([_foot(d) for d in by_track[t]], 0)
        return (fy <= striker_foot[1] + 0.03 * height) and abs(fx - striker_foot[0]) < 0.2 * width

    keepers = [t for t in app if main_class(t) == "wicketkeeper"]
    for t in keepers:
        z = in_keeper_zone(t)
        geo = 1.0 if z in (True, None) else 0.6
        roles[t] = ("Wicketkeeper", float(app[t][1]) * geo)
    if not keepers and striker_foot is not None:
        cands = [t for t in app if main_class(t) == "other" and in_keeper_zone(t)]
        if cands:
            best = min(cands, key=lambda t: abs(np.mean([_foot(d)[0] for d in by_track[t]]) - striker_foot[0]))
            roles[best] = ("Wicketkeeper", 0.5)

    for t in app:
        if t in roles:
            continue
        c = main_class(t)
        if c == "umpire":
            roles[t] = ("Umpire", float(app[t][2]))
        else:
            roles[t] = ("Other Person", float(app[t][3]) if c == "other" else 0.5)
    return roles
