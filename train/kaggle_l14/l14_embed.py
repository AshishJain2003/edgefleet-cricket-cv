"""Kaggle GPU job: OpenCLIP ViT-L-14 (DataComp-XL) embeddings of every delivery clip and demo excerpt.

Frames are sampled at ~5 per second, letterboxed to a square (no centre crop, so fielders at the rope
on the frame edges are kept), and embedded with the frozen image tower. The text tower embeds the
fixed prompt list below. No training happens here.

Output: /kaggle/working/l14_cache.zip with <video_id>/l14.npz (frames int32, emb float16 [N, 768]) and
text.npz (concept names, prompt embeddings).
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch"], check=True)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import open_clip  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

MODEL, PRETRAINED, HZ, BATCH = "ViT-L-14", "datacomp_xl_s13b_b90k", 5.0, 64
CONCEPTS = json.loads(r'''{"catch": ["a cricket fielder catching the ball", "a fielder holding up the ball after taking a catch", "a fielder diving forward to take a catch"], "catch_at_rope": ["a fielder taking a catch right next to the boundary rope", "a fielder juggling the ball at the boundary rope"], "fielders_celebrate": ["cricket fielders running together to celebrate a wicket", "a group of cricket players hugging in a huddle"], "batter_walks_off": ["a cricket batsman walking off the field after getting out", "a batsman with his head down walking back to the pavilion"], "umpire_out": ["a cricket umpire raising his index finger to give a batsman out"], "appeal": ["cricket players appealing loudly to the umpire with arms raised"], "stumps_broken": ["cricket stumps broken with the bails flying off"], "ball_over_rope": ["a cricket ball rolling over the boundary rope", "a cricket ball crossing the boundary rope"], "rope_chase": ["a fielder chasing the cricket ball towards the boundary rope", "a fielder sliding to stop the ball at the boundary rope"], "ball_in_crowd": ["spectators in the stands catching a cricket ball", "a cricket ball landing among spectators"], "fielder_returns_ball": ["a fielder throwing the ball back in from the outfield", "a fielder picking up the cricket ball in the outfield"], "crowd_cheer": ["a cheering cricket crowd waving flags and banners"], "batter_celebrates": ["a batsman raising his bat to celebrate", "two batsmen bumping gloves in the middle of the pitch"], "batters_running": ["two cricket batsmen running between the wickets", "a batsman sprinting to reach the crease"], "keeper_dive": ["a wicketkeeper diving sideways to stop the ball"], "keeper_collects_wide": ["a wicketkeeper collecting the ball far wide of the stumps"], "ball_wide_of_batter": ["the cricket ball passing far outside the batsman's reach"], "ball_hits_pad": ["a cricket ball hitting the batsman's leg pad"], "umpire_arms_out": ["a cricket umpire with both arms stretched out horizontally"], "umpire_waves_arm": ["a cricket umpire waving one arm across his body"], "umpire_arms_up": ["a cricket umpire raising both arms straight above his head"], "umpire_touches_knee": ["a cricket umpire touching his raised knee"], "bowler_frustrated": ["a frustrated cricket bowler with hands on his head"], "neutral_field": ["a wide view of a cricket field from behind the bowler", "a cricket bowler running in to bowl"], "neutral_face": ["a close-up of a cricket player's face"], "neutral_stadium": ["a wide view of a cricket stadium"]}''')

model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
model = model.cuda().half().eval()
tok = open_clip.get_tokenizer(MODEL)


def letterbox(img):
    h, w = img.shape[:2]
    s = max(h, w)
    out = np.zeros((s, s, 3), np.uint8)
    out[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return Image.fromarray(out[:, :, ::-1])


@torch.no_grad()
def embed(imgs):
    x = torch.stack([preprocess(letterbox(i)) for i in imgs]).cuda().half()
    e = model.encode_image(x).float()
    return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float16)


OUT = Path("/kaggle/working/l14_cache")
OUT.mkdir(parents=True, exist_ok=True)
with torch.no_grad():
    names, protos = [], []
    for k, prompts in CONCEPTS.items():
        t = model.encode_text(tok(prompts).cuda()).float()
        t = (t / t.norm(dim=-1, keepdim=True)).mean(0)
        names.append(k)
        protos.append((t / t.norm()).cpu().numpy())
np.savez(OUT / "text.npz", names=np.array(names), protos=np.stack(protos).astype(np.float32))

videos = {}
for p in Path("/kaggle/input").rglob("*.mp4"):
    videos.setdefault(p.stem, p)
print("videos:", len(videos), flush=True)
t0, nf = time.time(), 0
for i, (k, p) in enumerate(sorted(videos.items())):
    cap = cv2.VideoCapture(str(p))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    stride = max(1, int(round(fps / HZ)))
    frames, imgs, embs, fi = [], [], [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if fi % stride == 0:
            ok, img = cap.retrieve()
            if ok:
                frames.append(fi)
                imgs.append(img)
                if len(imgs) >= BATCH:
                    embs.append(embed(imgs))
                    imgs = []
        fi += 1
    if imgs:
        embs.append(embed(imgs))
    (OUT / k).mkdir(exist_ok=True)
    np.savez(OUT / k / "l14.npz", frames=np.array(frames, np.int32),
             emb=np.concatenate(embs) if embs else np.zeros((0, 768), np.float16), fps=fps)
    nf += len(frames)
    if i % 50 == 0:
        print(f"{i}/{len(videos)} {k} sampled={nf} {time.time() - t0:.0f}s", flush=True)
shutil.make_archive("/kaggle/working/l14_cache", "zip", OUT)
shutil.rmtree(OUT)
print("done", len(videos), "videos", nf, "frames", f"{time.time() - t0:.0f}s")
