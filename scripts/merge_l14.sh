#!/bin/bash
# Fetch the Kaggle ViT-L-14 embedding output and merge it into cache/clips/<clip_id>/l14.npz and
# cache/demos/<demo>/l14.npz (demo frames shifted by data/ball_demos_offsets.json); text embeddings ->
# weights/l14_text.npz.
set -e
cd "$(dirname "$0")/.."
rm -rf runs/kaggle_l14 && mkdir -p runs/kaggle_l14
.venv/bin/kaggle kernels output ashishjain941/edgefleet-cricket-l14 -p runs/kaggle_l14 --file-pattern "l14_cache.zip"
unzip -q -o runs/kaggle_l14/l14_cache.zip -d runs/kaggle_l14/unz
.venv/bin/python - <<'PY'
import json, shutil
from pathlib import Path
import numpy as np
U = Path("runs/kaggle_l14/unz"); off = json.load(open("data/ball_demos_offsets.json")); n = 0
shutil.copy(U / "text.npz", "weights/l14_text.npz")
for d in U.iterdir():
    if not d.is_dir():
        continue
    z = dict(np.load(d / "l14.npz"))
    if d.name.startswith("demo__"):
        name = d.name[len("demo__"):]
        z["frames"] = z["frames"] + off[name]["start"]
        dst = Path("cache/demos") / name
    else:
        dst = Path("cache/clips") / d.name
    if not dst.exists():
        continue
    np.savez(dst / "l14.npz", **z)
    n += 1
print("merged", n)
PY
