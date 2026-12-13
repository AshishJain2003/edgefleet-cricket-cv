"""Fast unit tests (no model weights, no video): role geometry, pose-signal rules, event model plumbing.

run: .venv/bin/python -m pytest -q tests
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cricketcv.event_model import CLASSES, EventModel, apply_temperature, fit_temperature  # noqa: E402
from cricketcv.pose_signals import frame_features, static_scores  # noqa: E402
from cricketcv.roles import resolve_shot  # noqa: E402


def _det(frame, tid, cls, x1, y1, x2, y2, conf=0.9):
    return dict(frame=frame, track_id=tid, cls=cls, conf=conf, x1=x1, y1=y1, x2=x2, y2=y2)


def test_striker_is_far_end_and_roles_locked_when_batters_cross():
    W, H, fps = 1280, 720, 25
    dets = []
    for f in range(60):
        # batters swap ends after frame 30 (running) -- roles must not flip
        t = min(1.0, max(0.0, (f - 30) / 20))
        y_far, y_near = 300 + t * 300, 600 - t * 300
        dets += [_det(f, 1, 0, 600, y_far - 80, 640, y_far),        # striker (far end at start)
                 _det(f, 2, 0, 700, y_near - 150, 760, y_near),     # non-striker (near end at start)
                 _det(f, 3, 1, 590, 200, 640, 260),                 # keeper behind striker
                 _det(f, 4, 2, 740, 400, 800, 560),                 # umpire
                 _det(f, 5, 3, 100, 300, 140, 380)]                 # fielder
    roles = resolve_shot(dets, fps, W, H, is_pitch_view=True)
    assert roles[1][0] == "Striker"
    assert roles[2][0] == "Non-Striker"
    assert roles[3][0] == "Wicketkeeper"
    assert roles[4][0] == "Umpire"
    assert roles[5][0] == "Other Person"


def _pose(l_wrist, r_wrist, hips=True):
    kp = np.zeros((17, 3), np.float32)
    kp[:, 2] = 0.9
    kp[0, :2] = (100, 40)        # nose
    kp[5, :2] = (80, 80)         # l shoulder
    kp[6, :2] = (120, 80)        # r shoulder
    kp[11, :2] = (85, 160)
    kp[12, :2] = (115, 160)
    kp[13, :2] = (85, 220)
    kp[14, :2] = (115, 220)
    kp[9, :2] = l_wrist
    kp[10, :2] = r_wrist
    kp[7, :2] = ((80 + l_wrist[0]) / 2, (80 + l_wrist[1]) / 2)
    kp[8, :2] = ((120 + r_wrist[0]) / 2, (80 + r_wrist[1]) / 2)
    if not hips:
        kp[11:13, 2] = 0.0
    return kp


def test_signal_rules():
    six = static_scores(frame_features(_pose((75, -40), (125, -40))))
    wide = static_scores(frame_features(_pose((0, 82), (200, 82))))
    none = static_scores(frame_features(_pose((80, 190), (120, 190))))
    assert six["six"] > 0.5 and six["wide"] < 0.2
    assert wide["wide"] > 0.5 and wide["six"] < 0.2
    assert max(none["six"], none["wide"], none["other_signal"]) < 0.3
    # upper-body framing (no hips visible) still works
    assert static_scores(frame_features(_pose((0, 82), (200, 82), hips=False)))["wide"] > 0.5


def test_event_model_and_temperature():
    rng = np.random.default_rng(0)
    n_struct, n_clip = 6, 32
    y = np.array(CLASSES * 15)
    X = rng.normal(size=(len(y), n_struct + n_clip))
    X[:, 0] += np.array([CLASSES.index(v) for v in y]) * 2.0     # informative feature
    m = EventModel(dict(model="logreg", feats="all", C=0.3), [f"f{i}" for i in range(n_struct)], n_clip).fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (len(y), 4) and np.allclose(p.sum(1), 1)
    assert (np.array(CLASSES)[p.argmax(1)] == y).mean() > 0.8
    T = fit_temperature(p, y)
    assert 0.3 <= T <= 5.0
    assert np.allclose(apply_temperature(p, T).sum(1), 1)


def test_ball_tracking_and_features():
    import pandas as pd
    from cricketcv.ball import ball_features, track_ball
    fps, W, H = 25.0, 1280, 720
    rows = []
    # a ball travelling up the image (bowler -> striker) passing well outside the striker (a "wide" line)
    for f in range(0, 20):
        x, y = 900 + 2 * f, 650 - 18 * f
        rows.append((f, x - 5, y - 5, x + 5, y + 5, 0.6))
    # a static false positive (logo) that must be ignored, and random clutter
    for f in range(0, 40):
        rows.append((f, 100, 100, 110, 110, 0.9))
    rows.append((7, 400, 300, 410, 310, 0.2))
    raw = pd.DataFrame(rows, columns=["frame", "x1", "y1", "x2", "y2", "conf"])
    tr = track_ball(raw, [[0, 40]], fps, W, H)
    assert len(tr) >= 15 and (tr.x > 800).all()            # logo and clutter rejected
    striker = np.array([560, 260, 640, 460])                # striker box near the image centre
    f = ball_features(tr, (0, 40), striker, fps, H)
    assert f["ball_seen"] > 0.3 and f["ball_track_s"] > 0.5
    assert f["ball_lat_at_striker"] > 3.0                   # far outside the striker: wide line
    assert f["ball_pad_dist"] > 2.0
    # no ball at all -> features stay NaN except coverage
    g = ball_features(track_ball(None, [[0, 40]], fps, W, H), (0, 40), striker, fps, H)
    assert g["ball_seen"] == 0.0 and np.isnan(g["ball_lat_at_striker"])
