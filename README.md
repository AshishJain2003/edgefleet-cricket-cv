# Cricket activity tagging: delivery outcomes and player roles

A computer-vision pipeline for broadcast cricket video. It

- **detects and tracks every person**, keeping track IDs consistent within each camera shot;
- **classifies roles**: Striker, Non-Striker, Wicketkeeper, Umpire, Other Person;
- **classifies the outcome of each delivery**: Wide, Leg Bye, Boundary (Four / Six), or No Event,
  with calibrated confidence;
- writes an **annotated MP4** and **per-frame JSON / CSV** files.

The full design, data, results and limitations are in [REPORT.md](REPORT.md).

## Results at a glance

All numbers are produced by scripts and saved in `reports/metrics/`. Test sets are held-out matches
and sources, split before labelling.

| Component | Evaluated on | Result |
|---|---|---|
| Person detector (YOLO26s, fine-tuned) | 925 validation images | mAP50 **0.871**, mAP50-95 0.571 |
| Roles | 48 frames from the 2 held-out test matches | precision 0.95–1.00, recall 0.84–1.00 per role |
| Camera-view classifier | leave-one-match-out, 262 shots | accuracy 0.72, pitch-view recall 0.91 |
| Umpire signal rules | 145 held-out gesture images | wide P 0.97 / R 0.60, leg bye P 1.00 / R 0.54 |
| Ball detector (YOLO26s, 1280 px, fine-tuned) | 172 validation images (93 broadcast) | mAP50 **0.85** (broadcast **0.90**), broadcast P 0.88 / R 0.81 |
| Ball on held-out test footage (visual check) | 48 random ball points, 16 paths from test deliveries | 35/48 clearly the ball, 6 unclear, 7 wrong; a ball path in 98% of deliveries |
| Outcome: grouped CV | 667 training clips, 34 source groups | accuracy **0.73**, macro-F1 0.54 (boundary F1 0.77, no event 0.76, **wide 0.49**, leg bye 0.12) |
| Ball features: paired CV ablation | same folds and seeds, with vs without | macro-F1 **+0.036** (95% CI +0.004 to +0.097); without leg bye +0.021 |
| Outcome: held-out test | 127 deliveries from 8 held-out sources (16 wides) | accuracy **0.65**, macro-F1 **0.45** (majority 0.15, rules 0.29, previous model 0.57 / 0.39); boundary F1 **0.76**, no event 0.61, **wide recall 0.50, F1 0.41** |
| Leakage audit | test vs train clips; person- and ball-detector images vs test footage | **passed** (0 overlaps) |
| Error-fix round (13 Dec, training CV only) | 5 changes, decision rule written before running | none beat the previous model beyond noise (REPORT §6 item 9) |
| Rebuild (13 Dec): 30 candidates in grouped CV | ViT-L-14 scene concepts, two-stage model | chosen: two-stage; CV 0.69 → 0.73 accuracy; **test 0.57 → 0.65 accuracy, normal balls called boundary 22 → 13** (test scored once) |

**Boundary is the strongest class. Wide is moderate:** it finds 8 of 16 held-out wides, after a
targeted search added 30 broadcast wides. **Leg Bye is not recognised on test:** only 6 training
examples exist and no public data has any.

**Ball tracking was added last.** A fine-tuned ball detector draws the ball and its trail on the
videos and feeds 8 ball-path features to the outcome model. They improve grouped cross-validation
(the gain's 95% interval is above zero), and were kept by a rule written down before the test was
scored. **On the held-out test they make no measurable difference** (13 of 127 predictions change:
4 fixed, 5 broken; macro-F1 0.39 vs 0.41 without them, measured on the one-stage model before the
rebuild). The detector is weakest on the oldest,
low-resolution test footage. REPORT.md §5–§6 explains all of this and lists every shortcut found and
removed.

**The outcome model was rebuilt on 13 Dec.** With the previous model, 32 of the 55 test errors were
normal balls called boundary or wide. In the training clips most of these are catches and drives
near the rope, which look like a six until the moment of the catch. A stronger frozen image-text
model (OpenCLIP ViT-L-14) now scores 26 fixed cricket-action prompts (catch, celebration, chase to
the rope, batters running, ...) over time, and a second-stage model uses them only to decide
boundary vs normal ball. It was chosen by grouped CV from 30 candidates and the test set was scored
once: accuracy 0.57 → 0.65, normal balls called boundary 22 → 13. **Wide did not improve** (8 of 16):
the umpire's wide signal is visible in only 2 of 67 training wide clips, because most clips cut away
before it (REPORT.md §6 items 4 and 9).

**Note on labels:** 69 of the outcome labels (30 of them wides) were made from still frames with
written scoreboard and umpire-signal evidence rather than by watching the clips (REPORT.md §3.3b).
They are tagged `frame_evidence` and reported separately. The 262 camera-view labels and the
48-frame role check are single-reviewer visual checks (REPORT.md §5.4, §8).

## How it works (short version)

```
video ─► camera-cut detection ─► camera-view classifier (frozen CLIP + logistic regression)
      ─► fine-tuned YOLO26s person detector (batter / wicketkeeper / umpire / other) + BoT-SORT tracking
      ─► role resolver: appearance (detector × CLIP crop cue) + pitch geometry + per-track role locking
      ─► umpire signal scorer: YOLO26s-pose keypoints → rule-based wide / leg-bye / four / six scores
      ─► fine-tuned YOLO26s ball detector (1280 px) + per-shot ball tracker
      ─► frozen OpenCLIP ViT-L-14 at 5 Hz → 26 fixed cricket-action concepts over time
      ─► per-delivery features (view mix, camera motion, batter running, keeper movement, signals,
         ball path relative to the striker, scene concepts)
      ─► two-stage small boosted-tree classifier: A = wide / leg bye / rest, B = boundary vs normal
         (grouped-CV selected from 30 candidates, temperature-calibrated)
      ─► overlay renderer + JSON / CSV export
```

There is no public dataset of deliveries labelled Wide / Leg Bye / Boundary, so the outcome data
is small: a few hundred hand-labelled deliveries. The design therefore keeps the trainable part
small:
- large pretrained models are used **frozen**, or **fine-tuned only where public labels exist**
  (the person and ball detectors);
- the outcome classifier is a two-stage, low-capacity model on 37 structured features plus 104
  scene-concept scores (stage B only);
- it is selected with **match-grouped cross-validation** and tested **once** on held-out matches.

## Setup

Requires Python 3.10+ (tested with 3.12 on macOS / Apple M4; CUDA and CPU also work).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Weights:
- `weights/detector_best.pt`, the fine-tuned detector (20 MB). It is in the repo; if missing,
  download it from the GitHub Release.
- `weights/view_clf.joblib` and `weights/event_model.joblib`, both small and in the repo.
- YOLO26s-pose and OpenCLIP ViT-B/32 download automatically on first run.

## Run on a video

```bash
python infer.py --input path/to/match.mp4 --out outputs/run1               # whole video
python infer.py --input path/to/match.mp4 --out outputs/run1 --start 120 --end 300 --device mps
# the ball detector (weights/ball_best.pt) is used when present; --ball PATH to choose other weights
```

The first run downloads the frozen OpenCLIP ViT-L-14 weights (about 1.7 GB) for the scene-concept
pass. A 10-second excerpt took about 6 minutes end to end on an Apple M4 the first time, mostly the
download.

Outputs in `--out`:

| File | Content |
|---|---|
| `<name>_annotated.mp4` | role-coloured boxes with `#track_id Role confidence`, outcome banner with confidence, class-probability panel, coloured flash at event onset, camera view, yellow ball marker with a short trail (pitch-view and outfield shots) |
| `<name>.frames.json` | per frame: `view`, `delivery_id`, `event{label, sublabel, confidence, probs, active}`, `persons[{track_id, role, role_conf, det_conf, bbox_xyxy, role_context}]`, `ball{x, y, conf, interpolated}` (or null) |
| `<name>.persons.csv` | one row per (frame, person) |
| `<name>.deliveries.csv` | one row per delivery: frames, label, sublabel, confidence, class probabilities, onset frame |

Sample outputs for each scenario are in [`outputs/samples/`](outputs/samples/). These come from
held-out test sources. `outputs/samples/test_wides/` holds **all 16 held-out wides**, unselected. [`outputs/samples_cv/`](outputs/samples_cv/) adds Wide and Leg Bye examples,
each predicted by a model trained without that video's source (REPORT.md §5.7).

## Reproduce training

| Step | Command | Where |
|---|---|---|
| 1. download source videos | `bash scripts/fetch_videos.sh` | local |
| 2. merge public detector datasets (needs `ROBOFLOW_API_KEY` for the download) | `python scripts/merge_detection_sets.py` | local |
| 3. fine-tune detector | `train/kaggle_detector/train_detector.py` (`kaggle kernels push -p train/kaggle_detector`) | Kaggle GPU |
| 3b. ball datasets: download + merge (needs `ROBOFLOW_API_KEY`) | `python scripts/download_ball_sets.py`; `python scripts/merge_ball_sets.py` | local |
| 3c. fine-tune ball detector | `train/kaggle_ball/train_ball.py` (`kaggle kernels push -p train/kaggle_ball`) | Kaggle GPU |
| 4. shot cache + delivery proposals | `python scripts/auto_segment.py` | local |
| 5. view classifier | `python train/train_view_clf.py` | local |
| 6. label deliveries | `python scripts/label_events.py` → `data/manifests/event_labels.csv` | local (human) |
| 7. cut clips | `python scripts/cut_clips.py` | local |
| 7b. public delivery clips (training only) | `python scripts/import_external.py`; `python scripts/import_lcric.py --annots ... --links ...` | local |
| 8. perception pass on clips | `train/kaggle_analyze/analyze_clips.py` | Kaggle GPU |
| 8b. ball pass on clips and demo excerpts | `train/kaggle_ball_infer/ball_infer.py`; merged by `scripts/ball_overnight.sh` | Kaggle GPU |
| 8c. ball check on test footage | `python scripts/ball_check.py` | local |
| 9. CLIP crop appearance | `python scripts/clip_appearance.py` | local |
| 8d. ViT-L-14 embeddings of all clips and demos | `train/kaggle_l14/l14_embed.py` (`kaggle kernels push -p train/kaggle_l14`); merged by `bash scripts/merge_l14.sh` | Kaggle GPU |
| 10. outcome model search + final model + single test evaluation | `python eval/model_search.py --extract`; `python train/train_outcome.py` | local (minutes) |
| 10a. previous one-stage model and ball ablation | `python train/train_event_clf.py` (`--no-ball` for the ablation) | local (seconds) |
| 10b. error-fix comparison (training CV only) | `python scripts/make_zs_prompts.py`; `python train/train_event_clf.py --cv-only --permutations 0`; `python eval/improve_cv.py`; `python eval/improve_cv2.py`; `python eval/umpire_signal_coverage.py` | local |
| 11. umpire-signal evaluation | `python eval/eval_signals.py --set both` | local |
| 12. leakage audit | `python eval/leakage_audit.py` | local |
| 13. demos (test), all test wides, cross-validation demos | `python scripts/make_demos.py`; `python scripts/make_test_clip_demos.py --label wide`; `python scripts/make_cv_demos.py --list` | local (needs step 8 caches) |

Unit tests: `python -m pytest -q tests`.

## Repository layout

```
src/cricketcv/     pipeline package (shots, views, analyze, roles, appearance, pose_signals, ball,
                   features, event_model, pipeline, render, video_io, splits)
scripts/           data tooling (download, segmentation, labelling, clip cutting, merging)
train/             person + ball detectors and passes (Kaggle), view classifier, outcome classifier
eval/              umpire-signal evaluation, leakage audit, ball ablation, error-fix comparison
data/              manifests, splits, SOURCES.md, ANNOTATION.md (raw footage is not committed)
weights/           trained weights
reports/metrics/   all metrics as JSON;  reports/figures/ plots
outputs/samples/   processed demo videos + JSON/CSV annotations (test sources)
outputs/samples_cv/ cross-validation demos for Wide / Leg Bye
```

## Data and licences

See [data/SOURCES.md](data/SOURCES.md) (every dataset, model and video, with licences) and
[data/ANNOTATION.md](data/ANNOTATION.md) (labelling protocol, split policy). Code is released
under AGPL-3.0, as required by Ultralytics YOLO.
