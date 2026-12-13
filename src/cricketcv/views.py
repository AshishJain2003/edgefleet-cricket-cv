"""Camera-view classification of broadcast frames.

Stage 1 (bootstrap): CLIP zero-shot with prompt ensembles -> used to propose delivery segments.
Stage 2 (trained):   logistic regression on frozen CLIP embeddings, fitted on corrected shot labels
                     from TRAIN matches only (see train/train_view_clf.py).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

VIEW_CLASSES = ["pitch_view", "outfield", "player_closeup", "umpire_closeup", "crowd", "graphics"]

PROMPTS = {
    "pitch_view": [
        "a television broadcast of a cricket match filmed from behind the bowler, showing the whole pitch, the batsman and the wicketkeeper",
        "a high camera view down the length of a cricket pitch with the stumps at both ends",
        "a bowler running in to bowl on a cricket pitch seen from behind",
    ],
    "outfield": [
        "a wide shot of a cricket field outfield with a fielder chasing the ball towards the boundary rope",
        "an aerial view of a cricket stadium and green outfield",
        "the boundary rope and advertising boards at the edge of a cricket ground",
    ],
    "player_closeup": [
        "a close-up of a cricket player's face wearing a helmet",
        "a close-up of a cricket batsman or bowler celebrating",
        "a medium shot of cricket players standing on the field",
    ],
    "umpire_closeup": [
        "a cricket umpire making a signal with his arms",
        "a close-up of a cricket umpire in a hat",
    ],
    "crowd": [
        "spectators cheering in the stands of a cricket stadium",
        "a crowd of fans holding flags and signs",
    ],
    "graphics": [
        "a television scoreboard graphic with text and numbers",
        "a full screen broadcast graphic or advertisement",
    ],
}


def _device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ClipEmbedder:
    """Frozen OpenCLIP image/text encoder (ViT-B-32, LAION-2B weights)."""

    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k",
                 device: str | None = None):
        import open_clip
        import torch
        self.torch = torch
        self.device = device or _device()
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

    def embed_images(self, frames_bgr: list[np.ndarray], batch: int = 32) -> np.ndarray:
        from PIL import Image
        out = []
        for i in range(0, len(frames_bgr), batch):
            ims = [self.preprocess(Image.fromarray(f[:, :, ::-1])) for f in frames_bgr[i:i + batch]]
            x = self.torch.stack(ims).to(self.device)
            with self.torch.no_grad():
                e = self.model.encode_image(x).float()
            e = e / e.norm(dim=-1, keepdim=True)
            out.append(e.cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 512), np.float32)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        tok = self.tokenizer(texts).to(self.device)
        with self.torch.no_grad():
            e = self.model.encode_text(tok).float()
        e = e / e.norm(dim=-1, keepdim=True)
        return e.cpu().numpy()


class ZeroShotViewClassifier:
    def __init__(self, embedder: ClipEmbedder):
        self.emb = embedder
        protos = []
        for c in VIEW_CLASSES:
            t = embedder.embed_texts(PROMPTS[c]).mean(0)
            protos.append(t / np.linalg.norm(t))
        self.protos = np.stack(protos)  # (C, D)

    def predict_proba_from_emb(self, emb: np.ndarray) -> np.ndarray:
        logits = 100.0 * emb @ self.protos.T
        logits -= logits.max(1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(1, keepdims=True)


class TrainedViewClassifier:
    """Logistic regression on CLIP embeddings (loaded from a joblib file)."""

    def __init__(self, path: str | Path):
        import joblib
        self.clf = joblib.load(path)
        self.classes = list(self.clf.classes_)

    def predict_proba_from_emb(self, emb: np.ndarray) -> np.ndarray:
        p = self.clf.predict_proba(emb)
        # re-order columns to VIEW_CLASSES (missing classes -> 0)
        out = np.zeros((len(emb), len(VIEW_CLASSES)), np.float32)
        for j, c in enumerate(self.classes):
            out[:, VIEW_CLASSES.index(c)] = p[:, j]
        return out
