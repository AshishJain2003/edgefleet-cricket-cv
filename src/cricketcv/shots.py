"""Shot-boundary (camera cut) detection with HSV-histogram distance and an adaptive threshold.

No learning: a cut is a frame whose colour histogram differs sharply from the previous sampled
frame, both in absolute terms and relative to the recent "normal" frame-to-frame change
(which handles fast camera pans that change the histogram steadily but not abruptly).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .video_io import iter_frames, probe


@dataclass
class Shot:
    start: int  # first frame (inclusive)
    end: int    # last frame (exclusive)

    @property
    def length(self) -> int:
        return self.end - self.start


def _hist(frame: np.ndarray) -> np.ndarray:
    small = cv2.resize(frame, (128, 72), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [18, 8, 8], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(h, h).flatten()


class OnlineCutDetector:
    """Feed frames in order; `update` returns True when the frame starts a new shot."""

    def __init__(self, abs_thr: float = 0.35, rel_k: float = 4.0, min_len_frames: int = 10):
        self.abs_thr, self.rel_k, self.min_len = abs_thr, rel_k, min_len_frames
        self.prev = None
        self.window: deque[float] = deque(maxlen=30)
        self.last_cut = 0
        self.last_score = 0.0

    def update(self, idx: int, frame: np.ndarray) -> bool:
        h = _hist(frame)
        cut = False
        if self.prev is not None:
            d = float(cv2.compareHist(self.prev, h, cv2.HISTCMP_BHATTACHARYYA))
            self.last_score = d
            base = float(np.median(self.window)) if len(self.window) >= 5 else 0.05
            if d > self.abs_thr and d > self.rel_k * max(base, 0.03) and idx - self.last_cut >= self.min_len:
                cut = True
                self.last_cut = idx
                self.window.clear()
            else:
                self.window.append(d)
        self.prev = h
        return cut


def detect_shots(video_path: str, stride: int = 2, abs_thr: float = 0.35,
                 rel_k: float = 4.0, min_len_frames: int = 10) -> tuple[list[Shot], np.ndarray]:
    """Return (shots, per-sample cut scores). Frame indices are in the original video's frames."""
    info = probe(video_path)
    det = OnlineCutDetector(abs_thr, rel_k, min_len_frames)
    cuts = [0]
    scores = []
    last_idx = 0
    for idx, frame in iter_frames(video_path, stride=stride):
        if det.update(idx, frame):
            cuts.append(idx)
        scores.append((idx, det.last_score))
        last_idx = idx
    end = max(info.n_frames, last_idx + 1)
    bounds = cuts + [end]
    shots = [Shot(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    return shots, np.array(scores, dtype=np.float32)
