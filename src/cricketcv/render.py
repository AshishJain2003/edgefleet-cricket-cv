"""Overlay renderer: role-coloured boxes with track IDs + confidences, event banner, probability panel,
event-onset flash, view indicator."""
from __future__ import annotations

import cv2
import numpy as np

ROLE_COLORS = {  # BGR
    "Striker": (40, 40, 230),
    "Non-Striker": (0, 140, 255),
    "Wicketkeeper": (200, 60, 160),
    "Umpire": (245, 245, 245),
    "Other Person": (180, 130, 70),
    "Batter": (60, 90, 230),
}
EVENT_COLORS = {
    "Wide": (0, 220, 255),
    "Leg Bye": (230, 220, 0),
    "Boundary - Four": (60, 200, 60),
    "Boundary - Six": (220, 60, 220),
    "Boundary": (60, 200, 60),
    "No Event": (150, 150, 150),
}
EVENT_NAMES = {"wide": "Wide", "leg_bye": "Leg Bye", "boundary": "Boundary", "no_event": "No Event"}


def _text(img, txt, org, scale=0.5, color=(255, 255, 255), thick=1, bg=None):
    (w, h), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    if bg is not None:
        cv2.rectangle(img, (x - 2, y - h - 4), (x + w + 2, y + base), bg, -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
    return w, h


def event_display_name(label: str, sublabel: str | None) -> str:
    if label == "boundary" and sublabel in ("four", "six"):
        return f"Boundary - {sublabel.capitalize()}"
    return EVENT_NAMES.get(label, label)


BALL_COLOR = (0, 255, 255)  # yellow (BGR)


def draw_ball(img: np.ndarray, ball: dict | None, trail: list, s: float) -> None:
    """Ball: fading trail of recent positions + ring and confidence at the current position."""
    for i in range(1, len(trail)):
        a = (i + 1) / len(trail)
        col = tuple(int(c * a) for c in BALL_COLOR)
        cv2.line(img, tuple(map(int, trail[i - 1])), tuple(map(int, trail[i])), col, max(1, int(2 * s)),
                 cv2.LINE_AA)
    if ball is not None:
        x, y = int(ball["x"]), int(ball["y"])
        cv2.circle(img, (x, y), max(6, int(9 * s)), BALL_COLOR, max(1, int(2 * s)), cv2.LINE_AA)
        if ball.get("conf"):
            _text(img, f"ball {ball['conf']:.2f}", (x + int(10 * s), y - int(8 * s)), 0.4 * s, (0, 0, 0), 1,
                  bg=BALL_COLOR)


def draw_frame(img: np.ndarray, persons: list[dict], event: dict | None, view: str, delivery_id: int | None,
               flash: bool, ball: dict | None = None, ball_trail: list | None = None) -> np.ndarray:
    H, W = img.shape[:2]
    s = W / 1280.0
    draw_ball(img, ball, ball_trail or [], s)
    # --- persons
    for p in persons:
        x1, y1, x2, y2 = map(int, p["bbox_xyxy"])
        col = ROLE_COLORS.get(p["role"], (200, 200, 200))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, max(1, int(2 * s)))
        lab = f"#{p['track_id']} {p['role']} {p['role_conf']:.2f}"
        tc = (0, 0, 0) if p["role"] == "Umpire" else (255, 255, 255)
        _text(img, lab, (x1, max(12, y1 - 4)), 0.42 * s, tc, 1, bg=col)
    # --- top banner
    bar_h = int(46 * s)
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (W, bar_h), (20, 20, 20), -1)
    img[:] = cv2.addWeighted(overlay, 0.6, img, 0.4, 0)
    if event is not None and event.get("active"):
        name = event_display_name(event["label"], event.get("sublabel"))
        col = EVENT_COLORS.get(name, (255, 255, 255))
        _text(img, f"{name.upper()}  {event['confidence'] * 100:.0f}%", (int(12 * s), int(33 * s)), 0.95 * s, col,
              2)
    else:
        _text(img, "Delivery in progress..." if delivery_id is not None else "Analysing...",
              (int(12 * s), int(33 * s)), 0.8 * s, (220, 220, 220), 2)
    info = f"delivery {delivery_id}" if delivery_id is not None else ""
    _text(img, f"view: {view}   {info}", (int(W - 330 * s), int(30 * s)), 0.5 * s, (220, 220, 220), 1)
    # --- probability panel
    if event is not None and event.get("probs"):
        x0, y0 = int(12 * s), int(bar_h + 18 * s)
        for i, (k, v) in enumerate(event["probs"].items()):
            name = EVENT_NAMES.get(k, k)
            col = EVENT_COLORS.get(name, (200, 200, 200))
            y = y0 + int(i * 20 * s)
            cv2.rectangle(img, (x0 + int(80 * s), y - int(11 * s)), (x0 + int(80 * s + 120 * s), y + int(3 * s)),
                          (50, 50, 50), -1)
            cv2.rectangle(img, (x0 + int(80 * s), y - int(11 * s)), (x0 + int(80 * s + 120 * s * v), y + int(3 * s)),
                          col, -1)
            _text(img, f"{name}", (x0, y), 0.42 * s, (255, 255, 255), 1, bg=(30, 30, 30))
            _text(img, f"{v:.2f}", (x0 + int(206 * s), y), 0.42 * s, (255, 255, 255), 1, bg=(30, 30, 30))
    # --- event onset flash
    if flash and event is not None:
        col = EVENT_COLORS.get(event_display_name(event["label"], event.get("sublabel")), (255, 255, 255))
        cv2.rectangle(img, (0, 0), (W - 1, H - 1), col, max(4, int(10 * s)))
    # --- legend
    y = H - int(10 * s)
    x = int(10 * s)
    for r in ("Striker", "Non-Striker", "Wicketkeeper", "Umpire", "Other Person"):
        w, _ = _text(img, r, (x, y), 0.42 * s, (0, 0, 0) if r == "Umpire" else (255, 255, 255), 1,
                     bg=ROLE_COLORS[r])
        x += w + int(12 * s)
    return img
