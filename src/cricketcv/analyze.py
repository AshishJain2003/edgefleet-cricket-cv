"""Pass 1 (expensive perception), cached to disk per clip.

For every frame of a clip:
  * camera-cut detection (tracker is reset at each cut; track IDs stay globally unique)
  * person detection + tracking (fine-tuned YOLO, BoT-SORT with camera-motion compensation)
  * camera motion between consecutive frames (phase correlation on a small grey image)
  * YOLO-pose keypoints for every detection classified as umpire
  * frozen CLIP embedding every `clip_every` frames (view classification + event context features)

Outputs in <cache_dir>/<clip_id>/ : meta.json, shots.json, dets.parquet, frames.parquet,
umpire_kps.npz, clip_emb.npz
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .shots import OnlineCutDetector
from .video_io import iter_frames, probe


class Analyzer:
    def __init__(self, det_weights: str, pose_weights: str = "yolo26s-pose.pt",
                 tracker_cfg: str = "botsort.yaml", imgsz: int = 960, det_conf: float = 0.2,
                 clip_every_s: float = 0.2, device: str | None = None, use_clip: bool = True):
        from ultralytics import YOLO
        self.det = YOLO(det_weights)
        try:
            self.pose = YOLO(pose_weights)
        except Exception:
            self.pose = YOLO("yolo11s-pose.pt")
        self.tracker_cfg = tracker_cfg
        self.imgsz, self.det_conf = imgsz, det_conf
        self.clip_every_s = clip_every_s
        self.device = device
        self.embedder = None
        self._emb_buf: list = []
        if use_clip:
            from .views import ClipEmbedder
            self.embedder = ClipEmbedder(device=device)

    def _reset_tracker(self):
        p = getattr(self.det, "predictor", None)
        if p is not None and getattr(p, "trackers", None):
            for t in p.trackers:
                t.reset()

    def run(self, video: str | Path, out_dir: str | Path, start: int = 0, end: int | None = None) -> Path:
        info = probe(video)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        cut_det = OnlineCutDetector()
        clip_every = max(1, int(round(self.clip_every_s * info.fps)))
        shots, det_rows, frame_rows, kp_rows, kp_arr = [], [], [], [], []
        emb_frames, emb_imgs = [], []
        id_offset, max_gid = 0, 0
        prev_small = None
        shot_id, shot_start = 0, start
        for idx, frame in iter_frames(video, start, end):
            if idx > start and cut_det.update(idx, frame):
                shots.append([shot_start, idx])
                shot_start, shot_id = idx, shot_id + 1
                self._reset_tracker()
                id_offset = max_gid
            elif idx == start:
                cut_det.update(idx, frame)
            # camera motion
            small = cv2.cvtColor(cv2.resize(frame, (192, 108)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev_small is not None and shot_start != idx:
                (dx, dy), resp = cv2.phaseCorrelate(prev_small, small)
            else:
                dx, dy, resp = 0.0, 0.0, 0.0
            prev_small = small
            frame_rows.append(dict(frame=idx, shot_id=shot_id, cam_dx=dx / 192, cam_dy=dy / 108, cam_resp=resp))
            # detection + tracking
            r = self.det.track(frame, persist=True, tracker=self.tracker_cfg, imgsz=self.imgsz,
                               conf=self.det_conf, verbose=False, device=self.device)[0]
            b = r.boxes
            umpire_boxes = []
            if b is not None and len(b):
                ids = b.id.int().cpu().tolist() if b.id is not None else [-1] * len(b)
                for (x1, y1, x2, y2), c, cf, tid in zip(b.xyxy.cpu().numpy(), b.cls.int().cpu().tolist(),
                                                         b.conf.cpu().tolist(), ids):
                    gid = tid + id_offset if tid >= 0 else -1
                    max_gid = max(max_gid, gid)
                    det_rows.append(dict(frame=idx, shot_id=shot_id, track_id=gid, cls=c, conf=cf,
                                         x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2)))
                    if c == 2 and cf >= 0.3 and gid >= 0:
                        umpire_boxes.append((gid, x1, y1, x2, y2))
            # umpire pose on padded crops
            for gid, x1, y1, x2, y2 in umpire_boxes:
                w, h = x2 - x1, y2 - y1
                X1, Y1 = int(max(0, x1 - 0.25 * w)), int(max(0, y1 - 0.15 * h))
                X2, Y2 = int(min(info.width, x2 + 0.25 * w)), int(min(info.height, y2 + 0.15 * h))
                crop = frame[Y1:Y2, X1:X2]
                if crop.size == 0:
                    continue
                pr = self.pose.predict(crop, imgsz=320, conf=0.25, verbose=False, device=self.device)[0]
                if pr.keypoints is None or len(pr.keypoints) == 0:
                    continue
                j = int(np.argmax(pr.boxes.conf.cpu().numpy()))
                kp = pr.keypoints.data[j].cpu().numpy().copy()  # (17, 3)
                kp[:, 0] += X1
                kp[:, 1] += Y1
                kp_rows.append((idx, gid))
                kp_arr.append(kp)
            # CLIP embedding (sampled)
            if self.embedder is not None and (idx - start) % clip_every == 0:
                emb_frames.append(idx)
                emb_imgs.append(cv2.resize(frame, (448, 252)))
                if len(emb_imgs) >= 64:
                    self._flush_emb(emb_imgs, out)
        last = frame_rows[-1]["frame"] + 1 if frame_rows else start
        shots.append([shot_start, last])
        embs = self._flush_emb(emb_imgs, out, final=True)
        pd.DataFrame(det_rows, columns=["frame", "shot_id", "track_id", "cls", "conf", "x1", "y1", "x2", "y2"]
                     ).to_parquet(out / "dets.parquet")
        pd.DataFrame(frame_rows).to_parquet(out / "frames.parquet")
        np.savez_compressed(out / "umpire_kps.npz",
                            index=np.array(kp_rows, dtype=np.int64).reshape(-1, 2),
                            kps=np.array(kp_arr, dtype=np.float32).reshape(-1, 17, 3))
        np.savez_compressed(out / "clip_emb.npz", frames=np.array(emb_frames), emb=embs)
        json.dump(dict(video=str(video), fps=info.fps, width=info.width, height=info.height,
                       start=start, end=last), open(out / "meta.json", "w"))
        json.dump(shots, open(out / "shots.json", "w"))
        return out

    # embeddings are computed in batches to keep memory flat
    def _flush_emb(self, imgs: list, out: Path, final: bool = False):
        if self.embedder is None:
            return np.zeros((0, 512), np.float32)
        if imgs:
            self._emb_buf.append(self.embedder.embed_images(imgs))
            imgs.clear()
        if final:
            res = np.concatenate(self._emb_buf) if self._emb_buf else np.zeros((0, 512), np.float32)
            self._emb_buf = []
            return res
        return None
