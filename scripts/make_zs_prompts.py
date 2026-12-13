"""Encode the fixed zero-shot CLIP "aftermath" prompts once (text encoder only) -> weights/zs_text.npz.

The concepts target the two main confusions found in grouped CV on TRAIN (normal ball vs boundary,
normal ball vs wide). They describe cricket ACTIONS only; broadcast graphics ("FOUR"/"SIX" splashes,
scoreboards) are deliberately not used (REPORT §4/§6). The list was fixed before any evaluation.

usage: python scripts/make_zs_prompts.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cricketcv.views import ClipEmbedder  # noqa: E402

CONCEPTS = {
    "rope_chase": ["a cricket fielder chasing the ball towards the boundary rope",
                   "a cricket ball rolling over the boundary rope",
                   "a fielder sliding to stop the ball at the boundary rope"],
    "ball_in_crowd": ["spectators in the stands catching a cricket ball",
                      "a cricket ball landing in the crowd"],
    "catch": ["a cricket fielder taking a catch",
              "a fielder holding the ball up after taking a catch"],
    "wicket_celebration": ["cricket players hugging and celebrating a wicket",
                           "a bowler celebrating with his teammates"],
    "batter_out": ["a cricket batsman walking off the field after getting out",
                   "a disappointed batsman leaving the pitch"],
    "running": ["two cricket batsmen running between the wickets",
                "a batsman sprinting to reach the crease"],
    "throw_in": ["a fielder throwing the ball back to the wicketkeeper",
                 "a fielder picking up the ball in the outfield"],
    "keeper_dive": ["a wicketkeeper diving sideways to stop the ball",
                    "a wicketkeeper collecting the ball wide of the stumps"],
    "umpire_arms_out": ["a cricket umpire stretching both arms out sideways",
                        "an umpire signalling a wide ball"],
    "umpire_finger": ["a cricket umpire raising his finger to give the batsman out"],
    "batter_celebrates": ["a batsman raising his bat to celebrate",
                          "two batsmen bumping gloves in the middle of the pitch"],
    "crowd_cheer": ["a cheering cricket crowd waving flags"],
    "neutral": ["a wide view of a cricket field",
                "a cricket bowler running in to bowl",
                "a close-up of a cricket player's face"],
}


def main():
    emb = ClipEmbedder(device="cpu")
    names, protos = [], []
    for k, prompts in CONCEPTS.items():
        t = emb.embed_texts(prompts).mean(0)
        names.append(k)
        protos.append(t / np.linalg.norm(t))
    out = ROOT / "weights/zs_text.npz"
    np.savez(out, names=np.array(names), protos=np.stack(protos).astype(np.float32))
    print("saved", out, len(names), "concepts")


if __name__ == "__main__":
    main()
