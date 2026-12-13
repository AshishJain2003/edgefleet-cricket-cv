"""Umpire signal scoring from body keypoints (COCO-17 from YOLO-pose).

Rule-based by design: no trainable parameters, so it cannot overfit our small dataset. The
thresholds encode the official MCC signal shapes and are checked on held-out signal footage
(SNOW dataset + an umpire-signal demonstration video).

  six      both arms raised straight above the head
  wide     both arms extended horizontally to the sides
  four     one arm waved side-to-side across the body (temporal: wrist oscillation)
  leg_bye  one knee raised and touched with a hand
  other    one arm straight up (out / bye) or one arm held horizontal and still (no-ball)
"""
from __future__ import annotations

import numpy as np

SIGNALS = ["six", "wide", "four", "leg_bye", "other_signal"]
NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKN, RKN = 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14
MIN_KP_CONF = 0.35      # shoulders / hips
MIN_LIMB_CONF = 0.15    # elbows / wrists / knees (small, often motion-blurred)


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def _angle_from_down(sh, wr, down):
    """Angle (deg) between arm vector (shoulder->wrist) and the torso's downward direction."""
    v = wr - sh
    n = np.linalg.norm(v) * np.linalg.norm(down)
    if n < 1e-6:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(v, down) / n, -1, 1))))


def frame_features(kp: np.ndarray) -> dict | None:
    """kp: (17, 3) array of x, y, conf in pixels. Returns geometric features or None if unreliable."""
    xy, c = kp[:, :2], kp[:, 2]
    if max(c[LSH], c[RSH]) < MIN_KP_CONF or min(c[LSH], c[RSH]) < MIN_LIMB_CONF:
        return None
    msh = (xy[LSH] + xy[RSH]) / 2
    shoulder_w = np.linalg.norm(xy[LSH] - xy[RSH])
    if min(c[LHIP], c[RHIP]) >= MIN_KP_CONF:
        mhip = (xy[LHIP] + xy[RHIP]) / 2
        down = mhip - msh
        T = np.linalg.norm(down)
    else:
        # upper-body framing (common in umpire close-ups): hips not visible -> use image vertical and
        # torso length ~= 1.3 x shoulder width (average adult proportion)
        down = np.array([0.0, 1.0])
        T = 1.3 * shoulder_w
    if T < 5:
        return None
    f = {"T": T}
    for side, sh, el, wr in (("l", LSH, LEL, LWR), ("r", RSH, REL, RWR)):
        # arm end point: wrist if visible, else elbow (upper-arm direction carries the same signal shape)
        if c[wr] >= MIN_LIMB_CONF:
            end, has_wrist = xy[wr], True
        elif c[el] >= MIN_LIMB_CONF:
            end, has_wrist = xy[el], False
        else:
            end, has_wrist = None, False
        ok = end is not None
        f[f"{side}_ok"] = ok
        f[f"{side}_ang"] = _angle_from_down(xy[sh], end, down) if ok else np.nan
        seg = np.linalg.norm(xy[el] - xy[sh]) + np.linalg.norm(xy[wr] - xy[el])
        f[f"{side}_ext"] = (np.linalg.norm(xy[wr] - xy[sh]) / seg) if (has_wrist and seg > 1e-6 and c[el] >= MIN_LIMB_CONF) else 1.0
        f[f"{side}_wx"] = (end[0] - msh[0]) / T if ok else np.nan
        reach = 1.0 if has_wrist else 0.55   # elbow is ~half way up the arm
        f[f"{side}_above_head"] = (((xy[NOSE][1] - end[1]) / T) / reach if c[NOSE] >= MIN_LIMB_CONF
                                   else ((msh[1] - end[1]) / T / reach - 0.5)) if ok else np.nan
    # knee lift and hand-to-knee distance
    if min(c[LKN], c[RKN]) >= MIN_LIMB_CONF:
        lift_l = (xy[RKN][1] - xy[LKN][1]) / T   # >0: left knee higher than right
        f["knee_lift"] = abs(lift_l)
        raised = LKN if lift_l > 0 else RKN
        dists = [np.linalg.norm(xy[w] - xy[raised]) / T for w in (LWR, RWR) if c[w] >= MIN_LIMB_CONF]
        f["hand_knee"] = min(dists) if dists else np.nan
    else:
        f["knee_lift"], f["hand_knee"] = 0.0, np.nan
    return f


def static_scores(f: dict) -> dict:
    s = dict.fromkeys(SIGNALS, 0.0)
    s["one_arm_horizontal"] = 0.0
    if f is None:
        return s
    al, ar = f["l_ang"], f["r_ang"]

    def horiz(a):
        return 0.0 if np.isnan(a) else float(np.exp(-((a - 95.0) / 30.0) ** 2))

    def up(a):
        return 0.0 if np.isnan(a) else float(_sig((a - 132.0) / 9.0))

    def down(a):
        return 0.0 if np.isnan(a) else float(_sig((45.0 - a) / 8.0))

    ext = min(f["l_ext"], f["r_ext"])
    ah = [v for v in (f["l_above_head"], f["r_above_head"]) if not np.isnan(v)]
    s["six"] = up(al) * up(ar) * (float(_sig((min(ah) + 0.1) / 0.1)) if ah else 0.0)
    s["wide"] = horiz(al) * horiz(ar) * float(_sig((ext - 0.72) / 0.06))
    one_h = max(horiz(al) * down(ar), horiz(ar) * down(al))
    s["one_arm_horizontal"] = one_h
    s["other_signal"] = max(up(al) * down(ar), up(ar) * down(al))
    hk = f.get("hand_knee", np.nan)
    s["leg_bye"] = float(_sig((f["knee_lift"] - 0.30) / 0.07)) * (0.0 if np.isnan(hk) else float(_sig((0.45 - hk) / 0.1)))
    return s


def track_signal_scores(kps: np.ndarray, fps: float) -> np.ndarray:
    """kps: (N, 17, 3) keypoints of ONE umpire track over consecutive frames.
    Returns (N, len(SIGNALS)) smoothed per-frame scores."""
    feats = [frame_features(k) for k in kps]
    stat = [static_scores(f) for f in feats]
    n = len(kps)
    out = np.zeros((n, len(SIGNALS)), np.float32)
    win = max(3, int(round(1.0 * fps)))
    wx = np.array([np.nan if f is None else (f["l_wx"] if f["l_ang"] > f["r_ang"] else f["r_wx"])
                   if not (np.isnan(f["l_ang"]) or np.isnan(f["r_ang"])) else np.nan for f in feats])
    for i in range(n):
        for j, k in enumerate(SIGNALS):
            if k != "four":
                out[i, j] = stat[i][k]
        lo, hi = max(0, i - win // 2), min(n, i + win // 2 + 1)
        seg = wx[lo:hi]
        seg = seg[~np.isnan(seg)]
        osc = float(np.std(seg)) if len(seg) >= 3 else 0.0
        arm_h = np.mean([stat[t]["one_arm_horizontal"] + stat[t]["wide"] * 0.5 for t in range(lo, hi)])
        four = float(_sig((osc - 0.25) / 0.06)) * float(min(1.0, arm_h * 1.5))
        out[i, SIGNALS.index("four")] = four
        # a waving arm is not a no-ball/other signal
        out[i, SIGNALS.index("other_signal")] = max(out[i, SIGNALS.index("other_signal")],
                                                    stat[i]["one_arm_horizontal"] * (1 - four))
    # temporal smoothing (0.4 s moving average) -> robust to single-frame keypoint glitches
    k = max(1, int(round(0.4 * fps)))
    if n >= k and k > 1:
        ker = np.ones(k) / k
        out = np.stack([np.convolve(out[:, j], ker, mode="same") for j in range(out.shape[1])], 1)
    return out
