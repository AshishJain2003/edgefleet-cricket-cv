"""Download public cricket-ball detection datasets (YOLO format) into data/public/ball/.

Roboflow sets need ROBOFLOW_API_KEY (read from .env, never printed). The Kaggle set uses the Kaggle CLI.
Every source, its licence and how it is used is documented in data/SOURCES.md (section 1b).

  python scripts/download_ball_sets.py
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/public/ball"

ROBOFLOW = [  # (workspace, project)
    ("cricket-nlp", "cricket-ball-detection-f3j3k"),
    ("pirai-sw6uj", "cricket-ball-detection-daqbq"),
    ("cricket-rodct", "cricket-oqrza"),
    ("cricket-2rxrt", "cricket-ball-detection"),
    ("daniyalworkpace", "cricket-ball-detection-8uv1o"),
    ("aakash-zd8eu", "cricket-ball-detection-v8zic"),
    ("yashodha", "cricket-ball-detection-cu0z5"),
]
KAGGLE = ["kushagra3204/cricket-ball-dataset-for-yolo"]


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    from roboflow import Roboflow
    rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
    OUT.mkdir(parents=True, exist_ok=True)
    for ws, proj in ROBOFLOW:
        dst = OUT / f"rf_{proj}"
        if dst.exists():
            print("have", dst.name)
            continue
        try:
            p = rf.workspace(ws).project(proj)
            versions = sorted(p.versions(), key=lambda v: int(str(v.version).split("/")[-1]))
            v = versions[-1]
            print(f"{ws}/{proj}: version {v.version}", flush=True)
            v.download("yolov8", location=str(dst), overwrite=True)
            (dst / "SOURCE.txt").write_text(f"roboflow {ws}/{proj} version {v.version}\n")
        except Exception as e:  # keep going: some projects have no public version
            print(f"FAILED {ws}/{proj}: {type(e).__name__}: {str(e)[:200]}", flush=True)
    for ds in KAGGLE:
        dst = OUT / f"kg_{ds.split('/')[1]}"
        if dst.exists():
            print("have", dst.name)
            continue
        dst.mkdir(parents=True)
        r = subprocess.run([str(ROOT / ".venv/bin/kaggle"), "datasets", "download", ds, "-p", str(dst), "--unzip",
                            "-q"], capture_output=True, text=True)
        print(ds, "ok" if r.returncode == 0 else r.stderr[-300:], flush=True)
        (dst / "SOURCE.txt").write_text(f"kaggle {ds}\n")


if __name__ == "__main__":
    sys.exit(main())
