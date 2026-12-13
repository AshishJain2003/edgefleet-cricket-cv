# Technical report: cricket activity tagging

## 1. Problem and constraints

**Goal.** From broadcast cricket video:
1. classify the **outcome of each delivery**: Wide, Leg Bye or Boundary;
2. **detect, track and assign roles** to every person: Striker, Non-Striker, Wicketkeeper, Umpire,
   Other Person;
3. render annotated video and per-frame structured annotations.

**The constraint that shaped the design.** No public dataset labels broadcast deliveries as
Wide / Leg Bye / Boundary. The closest public sets have shot types (CricShot10),
Four/Six/Catch/Bowled (CEA, CVPRW 2024) or Run/Dot/Boundary/Wicket (not released). The outcome
data therefore had to be built for this project: a few hundred deliveries, hand-labelled, with
Leg Bye and Wide rare.

Fine-tuning an end-to-end video network (VideoMAE, X3D, SlowFast) on a few hundred clips would
learn the matches, kits and broadcast graphics rather than cricket. **The design rule was: use big
models only where big data exists, and keep everything trained on our small data low-capacity and
interpretable.**

## 2. Architecture

```
 video
   │
   ├─[A] camera-cut detector ............ HSV-histogram distance, adaptive threshold (no learning)
   ├─[B] camera-view classifier ......... frozen OpenCLIP ViT-B/32 + logistic regression
   │                                        (pitch_view / outfield / player_closeup / umpire_closeup / crowd / graphics)
   ├─[C] person detector + tracker ...... YOLO26s fine-tuned on 4 appearance classes
   │                                        (batter / wicketkeeper / umpire / other) + BoT-SORT;
   │                                        tracker reset at every cut, IDs kept globally unique
   ├─[D] crop appearance cue ............ frozen CLIP zero-shot on person crops (hat vs helmet+pads vs gloves),
   │                                        combined with the detector vote as a product of experts
   ├─[E] role resolver .................. pitch geometry: the far-end batter is the Striker, the near-end batter
   │                                        is the Non-Striker, locked before the batters run; keeper-zone check
   ├─[F] umpire signal scorer ........... YOLO26s-pose keypoints on umpire tracks → rule-based scores
   │                                        (six / wide / four (temporal waving) / leg-bye / other)
   ├─[G] delivery segmentation .......... every main pitch-view shot ≥ 1.2 s starts a delivery
   ├─[H] per-delivery features .......... view mix, cut rate, camera motion, batter running, keeper and
   │                                        striker lateral movement, signal maxima, ball path ([K]),
   │                                        CLIP context (PCA in-fold)
   ├─[L] scene context .................. frozen OpenCLIP ViT-L-14 (DataComp-XL) on letterboxed frames at
   │                                        5 Hz → 26 fixed cricket-action prompts (catch, celebration, chase
   │                                        to the rope, batters running, ...) in 3 time windows → [H]
   ├─[I] outcome classifier ............. two-stage shallow gradient boosting, chosen by match-grouped CV
   │                                        from 30 candidates: stage A (structured features) gives wide /
   │                                        leg bye / rest; stage B (+ [L] concepts) splits rest into
   │                                        boundary vs normal; temperature-calibrated
   ├─[K] ball detector + tracker ........ YOLO26s fine-tuned on one class (ball) at 1280 px; per-shot path
   │                                        linking with motion gating, static-blob removal, short-gap
   │                                        interpolation; 8 path features relative to the striker feed [H]
   └─[J] renderer + exporter ............ H.264 MP4 overlays; per-frame JSON, per-person CSV, per-delivery CSV
```

Execution is two-pass. Pass 1 ([A], [C], [F], [K] detection, CLIP and ViT-L-14 embeddings, camera motion) is
expensive and runs on a GPU (Kaggle); its outputs are cached per clip. Pass 1b ([D]) and pass 2 ([B], [E],
[G]–[J]) run on a laptop in seconds. This let the outcome model be re-trained and re-evaluated
many times without spending GPU time.

## 3. Data

Every source, licence and use is listed in [data/SOURCES.md](data/SOURCES.md); the labelling protocol
is in [data/ANNOTATION.md](data/ANNOTATION.md). Raw video is not committed: the repository holds
YouTube ids, timestamps and download scripts.

### 3.1 Person detector
Four public Roboflow cricket datasets (CC BY 4.0) were merged into four **appearance** classes:
`batter`, `wicketkeeper`, `umpire`, `other` (bowler and fielders). Roles such as Striker are *not*
detector classes: they depend on where a batter stands, which a single-frame detector cannot know.
- Near-duplicate images were removed with a perceptual hash (Hamming ≤ 6). 355 training images that
  duplicated validation images were dropped, then 296 duplicates within training.
- Result: **2,469 train / 925 validation images**.
- Many source images label only batters, keeper and umpire and leave fielders unboxed, which would
  teach the detector that fielders are background. Missing fielders were added with a larger COCO
  model (YOLO26x, person confidence ≥ 0.5, no overlap with existing boxes): **3,593 boxes in 1,422
  images**, all labelled `other`. This was applied to validation images too, so the validation
  score partly measures agreement with those added boxes (§5.1).

### 3.1b Ball detector (added last; see [data/SOURCES.md](data/SOURCES.md) §1b)
Eight public cricket-ball datasets (seven Roboflow Universe projects and one Kaggle set; CC BY 4.0,
public domain or CC0) were merged into one class, `ball`.
- 8,208 raw images. Each source's own train/validation split was kept.
- Near-duplicates removed with a perceptual hash: 813 validation images that matched a training
  image (Hamming ≤ 6) and 2,271 near-identical training frames (Hamming ≤ 2; these sets are mostly
  consecutive video frames).
- Every image was also compared with 6,095 frames sampled every second from all test-split videos:
  **0 matches**, so the ball detector has not seen test footage.
- Result: **4,952 train / 172 validation images** (353 of them without a ball, kept as negatives).
  93 validation images come from the two broadcast-style sources and are scored separately as
  `val_broadcast`.
- Images resized to ≤ 1280 px on the long side. The ball is often 8–20 px wide in a 1280×720
  broadcast frame, so training and inference run at 1280 px rather than the usual 640.

### 3.2 Broadcast footage and the train/test split
23 YouTube videos: 8 match highlights (m01–m08), 12 short clips that each show a leg bye or wide
(c01–c12) and 3 umpire-signal videos (s01–s03). **The split is by match and was fixed in
`data/splits/splits.csv` before any delivery was labelled:**

| Split | Sources |
|---|---|
| test | m04 (PAK W v THA W U19 2026), m07 (WI v ENG 2019), short clips c07, c11, signal videos s02, s03 (c05 excluded: video-game footage); wide-search sources w04, w06, w09, w10, w15, w16 (§3.3b) |
| dev | s01 (used only to set signal-rule thresholds) |
| train | everything else |

Test material is never used to choose features, models or thresholds. Demo videos come only from
test-split sources.

### 3.3 Delivery-outcome labels (built for this project)
1. **Proposals.** `scripts/auto_segment.py` finds camera cuts, classifies each shot's view and
   proposes one clip per main pitch-view shot (≈ one delivery). 715 proposals over 23 videos.
2. **Labelling.** A keyboard tool (`scripts/label_events.py`) plays each proposal at 2× with
   replay, slow motion and "extend clip". Keys: `w` wide, `l` leg bye, `4`/`6` boundary,
   `n` no event (dot, runs off the bat or a wicket), `b` bye or no-ball, `r` replay, `x` not a
   delivery, `h` hard or ambiguous. One person labelled all clips. Replays and non-deliveries are
   excluded; byes and no-balls count as no event (so extras are not all called wides); `h` clips
   are excluded from training and testing.
3. **Result: 433 labelled proposals**, of which 234 are usable deliveries (table below). The rest
   are replays, non-deliveries, hard cases, and the excluded clip c05.

| Split | Boundary | Wide | Leg bye | No event |
|---|---|---|---|---|
| train (own labels) | 43 | 16 | 6 | 79 |
| test | 49 | 1 | 1 | 39 |

Leg byes are rare in highlights: about **1 in 130** labelled clips of the training matches. Every
labelled leg bye that is not in a test source came from a short clip found by searching for one.

### 3.3b Targeted wide-ball search, labelled from still frames (added late)
After the first evaluation the test set held **one** wide, so Wide could not be measured. YouTube
was searched in two rounds for broadcast overs with several wides ("longest over", "11-ball over",
famous wides); full list in [data/SOURCES.md](data/SOURCES.md) §3c.
- **Screening.** About 50 candidates were checked from frames. Rejected: two more video-game clips,
  amateur and phone footage, news re-edits and fan montages. 19 sources were kept and each became
  its own group.
- **Split, fixed before labelling.** The rule `md5(video_id) % 3 == 0 → test` was applied before any
  label existed. Four sources were then excluded on format alone (news split-screens, a slideshow,
  two montages).
- **Labelled from still frames, not by watching the clips.** Each proposal was labelled from five
  frames plus enlarged scoreboard crops at the start and end. Every label is tagged
  `frame_evidence` in `event_labels.csv`, with a written reason in
  `data/manifests/frame_label_evidence.csv`.
- **Rule for a wide.** The score rises while the ball count stays the same, and either the umpire's
  two-arm signal or a "WD" ticker entry confirms it. A no-ball must be ruled out: a free-hit banner,
  a one-arm signal, or an "NB" ticker entry means no-ball.
- **Unconfirmed balls are excluded.** Anything that looked like a wide but could not be confirmed
  became `hard_case`; 12 such balls are excluded, for example a source whose scoreboard never
  updates.
- **Legal balls labelled too.** The legal balls and boundaries in the same overs were labelled as
  well, so that "comes from a wide-search video" does not by itself mean "wide".

Result: **227 proposals reviewed, 69 usable deliveries.**

| Split | Wide | No event | Boundary |
|---|---|---|---|
| train | 15 | 16 | 1 |
| test | 15 | 13 | 9 |

Wides in the whole dataset went from 52 to 67 in train and from 1 to 16 in test.

### 3.4 Public delivery clips (training only)
Kaggle, Hugging Face, GitHub, Roboflow and papers were searched for labelled delivery video.
**No public source labels leg byes.** Three sources were usable for the other classes and are used
**for training only**; every clip was compared with frames of the test clips by perceptual hash
(0 overlaps), and mirrored augmentation copies and near-duplicates were removed.

| Source | Licence | Clips | Classes |
|---|---|---|---|
| Hugging Face `taha1418/Cricket_Delivery_Videos` (5 international series) | Apache-2.0 | 258 | 188 boundary, 70 no event |
| Kaggle `shujaanazhar/...legal-wide-lbw-and-no-balls` | CC0 | 113 | 36 wide, 77 no event (incl. LBW) |
| LCric (Agarwal et al. 2023), 11 NZ domestic full-match streams | research release | 120 | 22 boundary, 98 no event |

**LCric's labels were checked before use, and its wides rejected.** LCric gives, per ball, the frame
span between scoreboard updates and OCR-derived runs/WIDE flags. Reading the on-screen scoreboard at
the start and end of sampled spans showed that the WIDE flag does not line up with a wide in the
video (e.g. a "wide" span reading 4/0 (2.0 ov) → 5/0 (2.1) → 5/0 (2.2): two legal balls, no extra).
The boundary and no-event labels did line up (18/18 sampled clips showed +4/+6, or a legal ball with
0–1 run). Only those are used. Without this check about 100 mislabelled wides would have entered
training.

Each public source is its own cross-validation group (per series or per match), so grouped CV
never trains and scores on the same match.

## 4. Models and training

| Component | Trained on | Capacity | Selection |
|---|---|---|---|
| Person detector | §3.1 (2,469 images) | YOLO26s from COCO weights, 70 epochs, 960 px, patience 15 | validation mAP |
| Ball detector | §3.1b (4,952 images) | YOLO26s from COCO weights, 1280 px, 2.4 h time budget (27 epochs; Ultralytics fits the LR schedule to the budget), patience 12 | validation mAP |
| Camera-view classifier | 262 shots from 3 training matches, labelled from keyframe sheets | logistic regression on frozen CLIP embeddings | leave-one-match-out |
| Crop appearance cue | none (zero-shot) | frozen CLIP, 4 text prompts | — |
| Umpire signal rules | none; thresholds set on the dev gesture set | ~10 hand-set thresholds | dev set only |
| Role resolver | none | geometric rules | visual checks on training matches |
| Scene-context concepts | none (zero-shot) | frozen ViT-L-14, 26 fixed prompts × 4 time windows = 104 features | prompts fixed before evaluation |
| Outcome classifier | §3.3 + §3.4 train clips | **two-stage** HistGradientBoosting (depth 2, 100 rounds, ≥ 20 per leaf). Stage A: 37 structured features (8 from the ball path). Stage B (boundary vs normal, trained on those clips only): the same 37 + 104 ViT-L-14 concept features | match-grouped 5-fold CV × 3 seeds over 30 candidates (feature sets × models × one/two-stage), simplest within one seed-SD of the best |

**Overfitting controls in the outcome classifier.**
- Grouped CV: folds never share a match or public series.
- Model grid: 21 configurations for the first model; 30 candidates for the 13 Dec rebuild (§6 item 9).
  The simplest within one standard deviation of the best is chosen. Picking the best of 30 makes the
  winner's CV score slightly optimistic; the test score is the number to trust.
- Gradient boosting is deliberately low-capacity: depth ≤ 3, 100 rounds, at least 20 clips per leaf.
- PCA on CLIP features is fit inside each fold. The ViT-L-14 model is frozen and its prompts were
  fixed before any result was seen; concept time windows are fractions of the aftermath with missing
  windows filled from the previous one, so clip length is not itself a feature.
- Temperature scaling is fit on out-of-fold predictions, never on test.
- Shortcut features removed after inspection (§6): clip duration, time to first pitch-view cut, the
  "graphics" view share. Length-dependent counts were made into fractions.
- Checks: train-vs-CV gap and a label-shuffle test (§5.6); leakage audit script (§5.6).
- The held-out test set is evaluated **once**, after everything is fixed.

## 5. Results

All numbers are produced by scripts and stored in `reports/metrics/`.

### 5.1 Person detector (`detector_val.json`)
Validation (925 images, public sources): **mAP50 0.871, mAP50-95 0.571** after 67 epochs.

| Class | mAP50-95 |
|---|---|
| batter | 0.592 |
| wicketkeeper | 0.486 |
| umpire | 0.607 |
| other | 0.601 |

Two caveats. The validation images come from the same public collections as training, so this
overstates performance on new broadcasts. And part of the validation `other` boxes were added by the
YOLO26x teacher (§3.1). The role evaluation (§5.4) is the measure on held-out broadcast footage.

### 5.2 Camera-view classifier (`view_classifier.json`)
Leave-one-match-out over 262 shots from 3 training matches: **accuracy 0.72**. Its main job is to
find `pitch_view` shots, where roles and delivery segmentation apply: **pitch_view recall 0.91,
precision 0.69**. Most errors are outfield shots called pitch view; the role resolver tolerates
these because its geometric rules need two batters and a keeper in the expected places.

### 5.3 Umpire signal rules (`umpire_signals_test.json`)
Thresholds were set on the dev gesture set; the test gesture set (145 images, different source) was
scored once.

| Signal | Precision | Recall |
|---|---|---|
| Wide | 0.97 | 0.60 |
| Leg bye | 1.00 | 0.54 |
| Other signals (out, no-ball, …) | 1.00 | 0.03 |

The rules are **high-precision, low-recall**: they rarely confuse one signal with another, but often
miss a signal (overall accuracy 0.28, dominated by the 80 "other signal" images). In the pipeline
they are one feature among many, restricted to tracks resolved as Umpire.

### 5.4 Roles on held-out broadcast frames (`roles_test.json`)
48 frames sampled from the two test matches, each checked visually against the rendered roles.
It is a single-reviewer visual check, not independent ground truth, so treat it as an estimate.
Frames where a role could not be judged (person hidden or off-screen) are excluded per role.

| Role | Precision | Recall | Frames judged |
|---|---|---|---|
| Striker | 1.00 | 0.95 | 43 |
| Non-Striker | 0.97 | 0.84 | 43 |
| Wicketkeeper | 0.96 | 1.00 | 45 |
| Umpire | 0.95 | 0.87 | 47 |

Main failure: a non-striker in a cap rather than a helmet is sometimes called Other Person. It was
found on test frames and therefore deliberately **not** tuned away.

### 5.5 Delivery outcome (`event_classifier.json`, `final_train_log.txt`, `model_search.json`)

**Training data:** 667 clips: 340 no event, 254 boundary, 67 wide, 6 leg bye. They come from 34
cross-validation groups (matches or public series):
- 144 labels made by watching the clips;
- 32 frame-evidence labels from the wide search (§3.3b);
- 491 public clips (§3.4).

**Chosen model (13 Dec rebuild, §6 item 9):** a two-stage model chosen by grouped CV from 30
candidates (`eval/model_search.py`):
- **Stage A:** gradient boosting (depth 2, 100 rounds, at least 20 clips per leaf) on the 37
  structured features (8 from the ball path, §5.8). It gives P(wide), P(leg bye) and P(rest).
- **Stage B:** the same small booster, trained only on boundary and normal-ball clips, on those 37
  features plus 104 ViT-L-14 scene-concept features (§2 [L]). It splits P(rest) into boundary and
  normal ball.
- Temperature T = 0.90, fitted on out-of-fold probabilities.

**Grouped cross-validation on the training sources:**

| Class | Precision | Recall | F1 | Clips | F1, previous model |
|---|---|---|---|---|---|
| Wide | 0.46 | 0.52 | **0.49** | 67 | 0.50 |
| Leg bye | 0.10 | 0.17 | 0.12 | 6 | 0.12 |
| Boundary | 0.79 | 0.76 | **0.77** | 254 | 0.75 |
| No event | 0.76 | 0.76 | **0.76** | 340 | 0.71 |
| **Overall** | accuracy **0.73** | | macro-F1 **0.54** | 667 | 0.69 / 0.52 |

Leg bye's 0.12 is one correct clip out of 6, so it is not a real ability. CV calibration: ECE 0.06
before temperature scaling, 0.05 after.

CV by source:

| Source | Clips | Accuracy | Macro-F1 |
|---|---|---|---|
| Hugging Face | 258 | 0.78 | 0.77 |
| LCric | 120 | 0.75 | 0.59 |
| YouTube, labelled by watching | 144 | 0.72 | 0.62 |
| Kaggle wide/legal | 113 | 0.65 | 0.60 |
| Wide search, frame-evidence labels | 32 | 0.50 | 0.34 |

**Held-out test (127 deliveries from 8 held-out sources), evaluated once after all choices were fixed:**

| Class | Precision | Recall | F1 | Clips | F1, previous model |
|---|---|---|---|---|---|
| **Wide** | 0.35 | **0.50** | **0.41** | 16 | 0.41 |
| Leg bye | 0.00 | 0.00 | 0.00 | 1 | 0.00 |
| Boundary | 0.75 | 0.78 | **0.76** | 58 | 0.67 |
| No event | 0.67 | 0.56 | **0.61** | 52 | 0.49 |
| **Overall** | accuracy **0.65** | | macro-F1 **0.45** | 127 | 0.57 / 0.39 |

Confusion matrix (rows = truth, columns = prediction):

| | wide | leg bye | boundary | no event |
|---|---|---|---|---|
| wide | 8 | 1 | 2 | 5 |
| leg bye | 0 | 0 | 0 | 1 |
| boundary | 5 | 0 | 45 | 8 |
| no event | 10 | 0 | 13 | 29 |

The largest error of the previous model, normal balls called boundary, fell from 22 to 13. Wide is
unchanged (stage A is the previous model's feature set): 8 of 16 found, and 10 normal balls are
still called wide.

Baselines on the same 127 clips:

| Baseline | Macro-F1 |
|---|---|
| Always the majority class | 0.15 |
| Hand-written rules | 0.29 |
| Previous model (one stage, structured features + ball) | 0.39 |
| **Model** | **0.45** |

Test ECE is 0.064 (0.105 for the previous model).

**Test results by part:**

| Part | Clips | Accuracy | Previous model |
|---|---|---|---|
| Original test (2 matches + 2 short clips) | 90 | **0.76** | 0.67 |
| Wide-search test (4 broadcast overs) | 37 | 0.38 | 0.32 |

The wide-search part is hard: the overs are chaotic, and two of its four sources are 1999 and 2001
standard-definition footage where the ball detector is weakest (§5.8). 8 of 15 of its wides are
found, but 8 of its 13 legal balls and 5 of its 9 boundaries are called wide (§6).

**Wide:** it is found **8 of 16 times (recall 0.50)**, and 35% of "wide" predictions are correct.
All 16 test wides are rendered in `outputs/samples/test_wides/` with the model's verdict, correct or
not; see `summary.csv` there.

**Four vs six** (test boundaries only): 0.59 accuracy on 58 boundaries, below always saying "six".
The four/six sub-label should not be relied on.

**Earlier versions** (kept for transparency, all on the same split):
- `event_classifier_v1_before_wide_search.json`: test macro-F1 0.31 on 90 clips with 1 wide.
- `event_classifier_v2_before_ball.json`: 0.41 on the 127 clips, without ball features.
- `event_classifier_v3_before_rebuild.json`: 0.39 on the 127 clips, one stage with ball features.
  Its test feature-set comparison (structured 0.39, CLIP-B/32 0.42, both 0.55) was reported only
  and was not used to choose among the rebuild's candidates, which was done by CV alone. In fairness,
  that earlier number was known when the rebuild was planned, so the idea of adding stronger CLIP
  context was not formed blind to the test set.

### 5.6 Leakage audit and overfitting checks (`leakage_audit.json`, `overfitting_checks`)

`eval/leakage_audit.py` **passed** with all 9 test sources (139 test clips, 676 train clips):
- Every clip's split matches `splits.csv`. Public clips are all train-only. No group is in both
  train and test.
- Test vs train clips by perceptual hash, 3 frames each, Hamming ≤ 6: **0 duplicate pairs.** 3
  pairs share one similar frame. All three pair a BBL test over at the Gabba (Heat batting) with a
  BBL train over at the MCG (Stars batting). They are different matches that look alike because
  they use the same Channel Ten camera position and graphics. This was checked by eye.
- 2,892 frames from the test videos against all 3,394 person-detector images and all 5,124
  ball-detector images: **0 matches.**
- The view-classifier labels contain no test sources. All demos in `outputs/samples/` come from
  test sources.

Overfitting checks on the outcome model:

| Check | Result |
|---|---|
| Train macro-F1 | 0.85 (previous model 0.82) |
| Grouped-CV macro-F1 | 0.54 (0.52) |
| Gap | 0.31 (0.30) |
| Label-shuffle null (20 shuffles) | mean 0.25, 95th percentile 0.28, real model 0.54, **p = 0.048** (the smallest possible with 20 shuffles) |

The gap is mostly the 6 leg-bye clips, which any model fits on the training set. A first,
higher-capacity version had a gap of 0.51 (train 0.99), and that is why boosting was made more
conservative. The rebuild added 104 features to stage B without widening the gap. The leakage audit
was re-run after the rebuild and passed again.

### 5.7 Demo videos

`outputs/samples/` holds demos from test sources only. Each has an annotated MP4, a per-frame JSON,
a per-person CSV and a per-delivery CSV.

| Demo | What it shows |
|---|---|
| `test_wides/` | **All 16 held-out wides**, unselected; 8 called wide (see `summary.csv`) |
| `boundary_PAKWvTHAW2026` | Test match m04: 5 automatically segmented deliveries. The second four is found ("four", 0.74). The first four is **missed** (called leg bye, 0.38), and the opening normal ball is **wrongly** called a four (0.64). The previous model got all five right; this excerpt is one of the cases the rebuild made worse |
| `wide_WIvENG2019` | Test match m07: its one wide is **missed** (called boundary) |
| `legbye_clip_c07` | Test clip c07: the leg bye is **missed** (now called normal ball, previously boundary) |

The `legbye_clip_c07` overlay also shows fielders in navy kit labelled Umpire, a known role error.
All overlays draw the ball as a yellow marker with a 0.5 s trail in pitch-view and outfield shots,
and every frame in the JSON has a `ball` entry (position, confidence, interpolated or not) or null.

`outputs/samples_cv/` holds **cross-validation demos**: each is predicted by a model refit without
the demo's whole source group. These are not test results.
- `cv_candidates.csv` lists every own-labelled training wide and leg bye with its
  out-of-group prediction: wide 24 of 31 (0.77), leg bye 1 of 6.
- `cv_wide_…p011` shows a wide called correctly (0.96).
- `cv_leg_bye_…p004` shows the one leg bye called correctly, **narrowly** (leg bye 0.38 against
  wide 0.34). Without ball features this clip was missed. These two were chosen because they are
  correct, so they illustrate the output and are not evidence of accuracy.

### 5.8 Ball detector and ball features (`ball_val.json`, `ball_check.json`, `ball_ablation.json`)

**Validation** (public images, §3.1b; `ball_val.json`):

| Set | Images | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| All validation | 172 | **0.85** | 0.43 | 0.88 | 0.77 |
| Broadcast validation | 93 | **0.90** | 0.47 | 0.88 | 0.81 |

Training stopped at the 2.4 h budget after 27 epochs. Validation box loss was flat over the last 10
epochs while mAP still rose slowly, so there is no sign of overfitting; a longer run would likely add
a little. As with the person detector, validation shares sources with training.
Curves: `reports/figures/ball_train_results.png`, `ball_pr_curve.png`; per-epoch values in
`reports/metrics/ball_train_results.csv`.

**On held-out test footage** (`ball_check.json`; `reports/figures/ball_check_*.jpg`). There is no
ball ground truth for our broadcast clips, so random samples were checked by eye. This is a
single-reviewer visual check, not an annotation.
- 48 random tracked ball points (crops): **35 clearly the ball, 6 unclear, 7 wrong** (empty sky,
  logos on a hat and shirts, a blurred close-up, a face). Precision is therefore 0.73–0.85.
- 16 random delivery paths: **8 follow the ball, 5 partly** (the path zig-zags where the camera zooms
  or the detector jumps to a nearby blob), **3 wrong** (two in 2001 standard-definition footage, one
  on a white shirt).
- A ball path (≥ 3 linked detections) is found in the delivery shot of 124 of 127 test deliveries;
  median path length 0.84 s, and the ball is found in a median 47% of the delivery shot's frames.
  Paths are shortest for wides (median 0.55 s).

**Tracking.** Detections are linked per camera shot: a constant-velocity prediction, a gate that
grows with speed, a new path only from a confident detection (≥ 0.3), at least 3 points per path,
blobs that stay on the same pixel for more than 0.6 s removed (logos, stump tops), and gaps up to 3
frames interpolated. In close-ups the detector fires on round logos, so the overlay only draws the
ball in pitch-view and outfield shots.

**Ball features** (from the delivery's first pitch-view shot, relative to the striker's box):
fraction of frames with the ball, longest path duration, the ball's lateral distance from the
striker when level with them (wide line), closest approach to the striker's pads (leg bye), whether
the ball carried on past the striker, and its speed and direction after the closest approach.

**Do they help the outcome model?** The rule was written down before any run with ball features
(`ball_decision_rule.txt`): keep them only if grouped CV on the training split improves.
`eval/ball_ablation.py` compares both variants on the same folds and seeds, then bootstraps over
the 34 source groups:

| | Without ball | With ball | Difference (95% CI) |
|---|---|---|---|
| CV macro-F1, 4 classes (mean of 3 seeds) | 0.48 | 0.52 | **+0.036** (+0.004 to +0.097), p = 0.008 |
| CV macro-F1 without leg bye | 0.63 | 0.65 | +0.021 (+0.000 to +0.060), p = 0.02 |
| CV accuracy (mean of 3 seeds) | 0.67 | 0.69 | +0.02 |

So the features were kept. Part of the 4-class gain is one more leg bye found (1 of 6), which is
why the 3-class figure is also shown.

**On the held-out test they make no measurable difference** (`ball_ablation_test.json`, reported
after the choice was fixed): 13 of 127 predictions change, 4 for the better and 5 for the worse;
macro-F1 0.39 against 0.41 (difference −0.016, 95% CI −0.057 to +0.005 over test sources). The
original test matches went up slightly (0.66 → 0.67 accuracy) and the wide-search overs went down
(0.38 → 0.32), which fits the visual check: the tracker is weakest on the 1999 and 2001
standard-definition footage that makes up half of the wide-search test.

**Why the ball features are not stronger yet.**
- Broadcast cameras zoom and pan during the delivery, so pixel positions are not in a fixed frame.
  A pitch homography (from the crease and stump lines) would put the ball in pitch coordinates,
  which is what the wide line and pad contact really need.
- The ball is 8–20 px wide and motion-blurred, and is often lost right at the moment that matters
  (passing the batter).
- Only 67 training wides and 6 leg byes exist to learn how the features relate to the outcome.

## 6. Shortcuts found, errors and honest notes

1. **"Short clip ⇒ wide" shortcut.** A trial model trained on the first 38 human-labelled clips
   called 17 of 39 test no-event balls "wide", because nearly every training wide came from short
   clips. Features that scale with clip length were then removed or normalised:
   - clip duration, and time to the first pitch-view cut;
   - the "graphics" view share;
   - umpire-keypoint frame count, now a fraction;
   - number of batters seen, now a yes/no.

   Grouped CV on the human clips **rose** from 0.40 to 0.43 afterwards, which confirms they were a
   shortcut.
2. **A similar risk in the wide-search data.** In the wide-search test overs, 5 of 9 boundaries are
   called wide. Those overs share the look of a chaotic, extras-heavy over: bowler close-ups,
   umpire shots and keeper dives. Labelling their legal balls and boundaries as well (§3.3b)
   limits this, but does not remove it.
3. **No event called boundary** (22 of 52 test no-event balls with the previous model, 13 after the
   13 Dec rebuild). These balls spend as much of the
   clip in outfield views as real boundaries do: outfield share 0.34 against 0.37 for boundaries
   (first test set). Drives into the deep and catches look like boundaries without knowing whether
   the ball crossed the rope.
4. **The umpire-signal rules rarely fire in video, mostly because the signal is not in the clip.**
   The wide rule is precise on photos (§5.3). Measured on the training clips
   (`eval/umpire_signal_coverage.py` → `umpire_signal_coverage.json`): the umpire's arms are held out
   sideways for 5 or more frames in only **2 of 67 wide clips (3%)**, and only 7% of wide clips contain
   an umpire close-up at all. Most clips cut away before the umpire signals, or never show the
   umpire. In one of those two clips the rule also scored just under its threshold (0.498), because
   the umpire's arms droop about 15° below horizontal. Recalibrating would change only a handful of
   clips, so the rule was left as it is. Most of the Wide gain came from more and better training
   wides, not from the signal rules.
5. **Data errors found and fixed:**
   - LCric wide labels failed a scoreboard check and were dropped (§3.4).
   - Three video-game clips were found: c05 (a test source, excluded from all sets) and two in the
     wide search (rejected at screening).
   - Four news or montage sources were excluded on format.
6. **Frame-evidence labels** (§3.3b). 69 deliveries, 30 of them wides, were labelled from still
   frames with written evidence, not by watching the clips. CV accuracy on them is the
   lowest of any source (0.56), which reflects how hard these overs are. They are kept separate in
   every table, so results can be read with or without them.
7. **Ball detector false positives.** The first ball overlays drew trails on an ICC logo on a cap in a
   close-up, and drew lines across the screen when the camera zoomed. The ball is now drawn only in
   pitch-view and outfield shots, and the trail is cut at jumps larger than 5% of the frame width.
   The outcome features were not affected: they only use the delivery's pitch-view shot.
8. **Test-set touches, disclosed.** The test set was scored seven times:
   - a trial model on 38 training clips;
   - the first final model, before and after the c05 exclusion (identical predictions on the
     remaining clips);
   - after a model-capacity change chosen by CV;
   - the model before ball features, after new test sources were added by the wide search;
   - the model with ball features, which were chosen by grouped CV under a rule written down
     beforehand (§5.8);
   - the final two-stage model of the 13 Dec rebuild (item 9), chosen by grouped CV from 30
     candidates.

   No feature, model or threshold was chosen from a test score. All choices came from CV or from
   inspecting training data.
9. **Error-fix attempts after the final test (13 Dec), on training data only.** Training CV shows the
   same two confusions as the test: normal balls called boundary (75×) and called wide (34×).
   Looking at the normal→boundary training errors showed mostly **catches near the boundary rope**,
   which look like a six until the catch. Under a decision rule written before running
   (`reports/metrics/improve_decision_rule.txt`), five changes were compared with the current model
   in paired grouped CV: same folds, 3 seeds, cluster bootstrap over the 34 source groups
   (`eval/improve_cv.py`, `eval/improve_cv2.py` → `improve_cv.json`, `improve_cv2.json`).

   | Change (training CV only) | Macro-F1 | Accuracy | Difference vs current (95% CI) |
   |---|---|---|---|
   | Current model | 0.515 | 0.691 | – |
   | + 13 zero-shot CLIP "aftermath" concepts (catch, celebration, chase to the rope, batters running, keeper dive, …) | 0.491 | 0.710 | −0.024 (−0.107 to +0.027) |
   | same + milder (square-root) class weights | 0.485 | 0.729 | −0.030 (−0.117 to +0.024) |
   | decision offsets for wide and boundary, tuned by nested CV | 0.508 | 0.688 | −0.008 (−0.022 to +0.002) |
   | concepts + decision offsets | 0.498 | 0.722 | −0.017 (−0.095 to +0.035) |
   | two-stage: concepts used only for the boundary-vs-normal decision | **0.525** | **0.711** | +0.010 (−0.011 to +0.030) |

   **None cleared the rule** (95% CI lower bound above 0), so the model was not changed and the test
   set was **not** scored again. The concepts do help the boundary-vs-normal decision (two-stage
   model, seed 0: normal→boundary errors 75 → 53) but cost some wide and leg-bye recall, and the net
   gain is within noise at this data size. The concept features stay in the code behind `--zs`. The
   same round measured the umpire-signal coverage in item 4.

   **Rebuild (same day, on the user's request to change the model).** The two-stage idea looked
   promising but was held back by the weak ViT-B/32 concepts. So the outcome model was rebuilt:
   - A stronger frozen image-text model, **OpenCLIP ViT-L-14 (DataComp-XL)**, was run on Kaggle over
     every clip (36,761 frames at 5 Hz, letterboxed so the rope at the frame edges is kept; ~40 min
     of GPU). No training happens in this step.
   - 26 cricket-action prompts, fixed before any result (`train/kaggle_l14/concepts.json`), are
     scored in three time windows: the end of the delivery shot, the early aftermath and the late
     aftermath. The windows are fractions, so clip length is not a feature.
   - `eval/model_search.py` compared 30 candidates in grouped CV: 3 feature sets (structured; +
     concepts; + concepts + embedding) × 6 models (boosting depth 1–3, logistic regression) × one or
     two stages. The two-stage model with concepts in stage B won (CV macro-F1 0.540, accuracy 0.734,
     against 0.515 / 0.691), and it was also the simplest candidate within one seed-SD of the best.
   - Trained once on all training clips and scored once on test: **accuracy 0.57 → 0.65, macro-F1
     0.39 → 0.45**; boundary F1 0.67 → 0.76, no-event F1 0.49 → 0.61, wide unchanged (§5.5).

   This stage did **not** use the round-1 eligibility rule (CI above zero): the user asked for the
   best model, and the standard choice is the best CV score with a simplicity tie-break. The CV gain
   of the winner is therefore slightly optimistic; the test gain (+0.08 accuracy on 127 held-out
   deliveries, 22 → 13 normal-balls-called-boundary) is the evidence that it is real.

## 7. Assumptions

- **Broadcast input.** The main camera is behind the bowler (either end). Roles are assigned with
  geometry only in that view; elsewhere a person keeps the role their track already has, or gets an
  appearance-only role ("Batter", "Umpire", …).
- **Striker = the batter at the far (batting) end** in the behind-the-bowler view, decided before
  the batters start running and then locked for the shot. After a run the batters cross, so roles
  are re-decided at the next delivery, not mid-run.
- **Track IDs are consistent within a camera shot.** The tracker resets at every cut, and new IDs are
  issued, because broadcast cuts change the viewpoint completely; re-identifying people across cuts
  was out of scope.
- **One delivery per main pitch-view shot.** Replays shown from the same angle can create extra
  deliveries; the view classifier and the outcome model's `no_event` class absorb most of them.
- **Outcome labels follow the umpire and the scoreboard.** A leg bye that runs to the boundary, or a
  wide that runs away for byes, is a compound event; these were labelled `hard_case` and excluded.

## 8. Limitations

- **Leg Bye is data-starved.** 6 training and 1 test example; it is not recognised (CV F1 0.12 is one
  clip; test F1 0). No public dataset labels leg-bye
  video, and leg byes appear in about 1 of 130 highlight deliveries. Results for this class are
  indicative only.
- **Wide has 16 test examples** (after the wide search), so its test score is real but still uncertain
  (±0.2); grouped CV over 34 source groups is the larger body of evidence.
- **30 wide labels were made from still frames** (§3.3b), with a stricter evidence rule than the
  labels made by watching, but not checked by a second person.
- **Single annotator**; inter-annotator agreement could not be measured.
- **Camera-view labels (262 shots) and the 48-frame role check** were made from contact sheets by a
  single reviewer, not checked by a second person.
- **Tracking accuracy (e.g. IDF1) was not measured**: it needs per-frame identity ground truth that
  was not available. Track consistency was checked visually on the demo videos.
- **Detector validation** shares its source collections with training and includes teacher-added
  boxes (§3.1).
- **Four vs six is unreliable** (below the majority baseline on test).
- **Ball tracking is image-space only.** Paths are in pixels of a moving, zooming broadcast camera,
  with no pitch homography; precision on test footage is 0.73–0.85 by a visual check (§5.8), and the
  ball features did not measurably change the test result. The ball detector trained for a fixed
  2.4 h budget (27 epochs) and has no ball ground truth on our own broadcast footage.
- **Role errors on unusual kit**: fielders wearing dark navy are sometimes labelled Umpire (demo c07).
- **Highlights bias.** Most footage is highlights, which over-represent boundaries and wickets
  compared with a full match.

## 9. What I would do with more time

1. **Collect full-match footage and label every ball.** This fixes the class balance, especially for
   leg byes, and gives a proper test set for wides.
2. **Ball tracking in pitch coordinates.** A ball detector and image-space tracker are now built
   (§5.8). The next step is a pitch homography from the crease and stump lines, so the ball's line at
   the striker and its contact with the pad are measured in metres rather than in pixels of a zooming
   camera, plus a few hundred labelled ball positions from our own broadcast footage to fine-tune and
   evaluate the detector on it. That is the strongest missing signal for both Wide and Leg Bye.
3. **Read the scoreboard, from clips long enough to show it update.** A score jump of 4 or 6, or an
   extra run with no new ball, answers boundary-vs-normal and wide-vs-legal directly. It was not
   built here: in 25 random training clips checked by eye, the score visibly updated inside the clip
   in only 2. Clips would need to run until the next ball starts, plus OCR for each broadcaster's
   scoreboard layout.
4. **Learned umpire-signal classifier** on pose sequences, trained on umpire gesture video, replacing
   the hand-set rules (which have low recall), again with clips that run long enough to contain the
   signal (§6 item 4).
5. **Re-identification across cuts** (appearance embeddings) so a person keeps one ID for the whole
   delivery, and a tracking benchmark with identity labels.
6. **Edge deployment.** Export the detector and pose model to ONNX/TensorRT with FP16 or INT8, and
   measure per-frame latency on the target device.

## Appendix: reproducibility

All metrics in this report are produced by scripts and stored as JSON in `reports/metrics/`. The
commands are listed in the README. Random seeds are fixed (detector `seed=0, deterministic=True`;
CV splits use seeds 0, 1 and 2).
