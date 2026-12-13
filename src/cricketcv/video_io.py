"""Video reading/writing helpers (OpenCV in, H.264 out via the bundled imageio-ffmpeg binary)."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class VideoInfo:
    path: str
    fps: float
    n_frames: int
    width: int
    height: int


def probe(path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    info = VideoInfo(
        path=str(path),
        fps=cap.get(cv2.CAP_PROP_FPS) or 25.0,
        n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    cap.release()
    return info


def iter_frames(path: str | Path, start: int = 0, end: int | None = None,
                stride: int = 1) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_idx, BGR frame) for frames in [start, end) every `stride` frames.

    Decodes sequentially (grab() for skipped frames), which is far more reliable than seeking
    on YouTube-style long-GOP MP4s.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    idx = start
    try:
        while end is None or idx < end:
            if (idx - start) % stride == 0:
                ok, frame = cap.read()
                if not ok:
                    break
                yield idx, frame
            else:
                if not cap.grab():
                    break
            idx += 1
    finally:
        cap.release()


def ffmpeg_exe() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


class H264Writer:
    """Writes frames losslessly-ish to a temp file with OpenCV, then re-encodes to browser-safe H.264."""

    def __init__(self, out_path: str | Path, fps: float, size: tuple[int, int]):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp_path = self.out_path.with_suffix(".tmp.avi")
        self.size = size
        self.fps = fps
        self._w = cv2.VideoWriter(str(self.tmp_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
        if not self._w.isOpened():
            raise RuntimeError("OpenCV VideoWriter failed to open")

    def write(self, frame: np.ndarray) -> None:
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        self._w.write(frame)

    def close(self) -> Path:
        self._w.release()
        cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(self.tmp_path),
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "veryfast",
               "-movflags", "+faststart", str(self.out_path)]
        subprocess.run(cmd, check=True)
        self.tmp_path.unlink(missing_ok=True)
        return self.out_path

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
