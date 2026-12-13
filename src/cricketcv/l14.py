"""Stronger frozen image-text model for outcome context: OpenCLIP ViT-L-14 (DataComp-XL).

Frames are sampled at ~5 Hz and LETTERBOXED to a square (no centre crop: fielders at the rope on the
frame edges are kept). Embeddings go to <cache>/l14.npz (frames, emb). Concept prompts are fixed in
train/kaggle_l14/concepts.json; their text embeddings are in weights/l14_text.npz.

Features (see l14_features):
  lz_<concept>_late    mean concept probability in the 2nd half of the delivery (first pitch-view) shot
  lz_<concept>_a1      ... in the first 40% of the frames after that shot
  lz_<concept>_a2      ... in the remaining 60%
  lz_<concept>_p90     90th percentile over all frames after the shot
Windows are fractions of the aftermath, not seconds, and missing windows are filled from the nearest
earlier window, so clip length / missingness is not itself a feature (the "short clip => wide"
shortcut, REPORT §6).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MODEL, PRETRAINED, HZ = "ViT-L-14", "datacomp_xl_s13b_b90k", 5.0
ROOT = Path(__file__).resolve().parents[2]
_TEXT = {}


def text_protos():
    if "v" not in _TEXT:
        p = ROOT / "weights/l14_text.npz"
        if p.exists():
            z = np.load(p)
            _TEXT["v"] = ([str(n) for n in z["names"]], z["protos"].astype(np.float32))
        else:
            _TEXT["v"] = None
    return _TEXT["v"]


def letterbox(img_bgr):
    from PIL import Image
    h, w = img_bgr.shape[:2]
    s = max(h, w)
    out = np.zeros((s, s, 3), np.uint8)
    out[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img_bgr
    return Image.fromarray(out[:, :, ::-1])


class L14Embedder:
    def __init__(self, device: str | None = None):
        import open_clip
        import torch
        from .views import _device
        self.torch = torch
        self.device = device or _device()
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
        self.model = self.model.to(self.device).eval()

    def embed(self, imgs):
        x = self.torch.stack([self.preprocess(letterbox(i)) for i in imgs]).to(self.device)
        with self.torch.no_grad():
            e = self.model.encode_image(x).float()
        return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float16)

    def run(self, video: str, cache_dir: str, start: int = 0, end: int | None = None, batch: int = 16):
        """Embed frames [start, end) of `video` at ~HZ; frame numbers are absolute video frames."""
        import cv2
        out = Path(cache_dir) / "l14.npz"
        if out.exists():
            return out
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        stride = max(1, int(round(fps / HZ)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        fi, frames, buf, embs = start, [], [], []
        while end is None or fi < end:
            if not cap.grab():
                break
            if (fi - start) % stride == 0:
                ok, img = cap.retrieve()
                if ok:
                    frames.append(fi)
                    buf.append(img)
                    if len(buf) >= batch:
                        embs.append(self.embed(buf))
                        buf = []
            fi += 1
        if buf:
            embs.append(self.embed(buf))
        np.savez(out, frames=np.array(frames, np.int32),
                 emb=np.concatenate(embs) if embs else np.zeros((0, 768), np.float16), fps=fps)
        return out


def load_l14(d: Path):
    p = Path(d) / "l14.npz"
    if not p.exists():
        return None, None
    z = np.load(p)
    return z["frames"].astype(np.int64), z["emb"].astype(np.float32)


def l14_features(frames, E, fp, keep_mask=None) -> tuple[dict, np.ndarray | None]:
    """Concept features + context embedding [late-delivery mean, aftermath mean] (2 x 768)."""
    tp = text_protos()
    f: dict[str, float] = {}
    if frames is None or tp is None or len(frames) == 0:
        return f, None
    names, protos = tp
    keep = np.ones(len(frames), bool) if keep_mask is None else keep_mask
    late = keep & (frames >= fp[0] + 0.5 * (fp[1] - fp[0])) & (frames < fp[1])
    if not late.any():
        late = keep & (frames >= fp[0]) & (frames < fp[1])
    after_idx = np.where(keep & (frames >= fp[1]))[0]
    k1 = int(np.ceil(0.4 * len(after_idx)))
    a1 = np.zeros(len(frames), bool)
    a2 = np.zeros(len(frames), bool)
    a1[after_idx[:k1]] = True
    a2[after_idx[k1:]] = True
    lg = 100.0 * E @ protos.T
    lg -= lg.max(1, keepdims=True)
    P = np.exp(lg)
    P /= P.sum(1, keepdims=True)
    dim = E.shape[1]

    def mean_or(m, fallback):
        return P[m].mean(0) if m.any() else fallback

    p_late = mean_or(late, np.full(len(names), np.nan))
    p_a1 = mean_or(a1, p_late)
    p_a2 = mean_or(a2, p_a1)
    p90 = np.percentile(P[a1 | a2], 90, axis=0) if (a1 | a2).any() else p_a2
    for j, nm in enumerate(names):
        f[f"lz_{nm}_late"], f[f"lz_{nm}_a1"] = float(p_late[j]), float(p_a1[j])
        f[f"lz_{nm}_a2"], f[f"lz_{nm}_p90"] = float(p_a2[j]), float(p90[j])
    e_late = E[late].mean(0) if late.any() else np.zeros(dim)
    e_aft = E[a1 | a2].mean(0) if (a1 | a2).any() else e_late
    return f, np.concatenate([e_late, e_aft]).astype(np.float32)
