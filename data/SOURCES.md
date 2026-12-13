# Data sources and licences

Every external dataset, pretrained model and piece of footage used in this project is listed here.
**Raw broadcast footage is not stored in this repository.** It is listed in a manifest of
links and timestamps, and `scripts/fetch_videos.sh` re-downloads it.

## 1. Player detection (detector fine-tuning)

These are Roboflow Universe datasets, all **CC BY 4.0**, exported in YOLO format through the Roboflow API.

| Dataset (workspace/project, version) | Images | Original classes | Used as |
|---|---|---|---|
| [neel-ckwq4/cricket-players-mugu4](https://universe.roboflow.com/neel-ckwq4/cricket-players-mugu4) v1 | 2,604 | Batsman, Bowler, Umpire, Wicket Keeper, players | train / val |
| [mai-ldivt/cricket-r97s2](https://universe.roboflow.com/mai-ldivt/cricket-r97s2) v2 | 297 | Batsmen, Bowler, Fielder, Umpire, Wicket-Keeper, Ball, Wicket | train / val |
| [richa/cricket_player_detection-uvr6z](https://universe.roboflow.com/richa/cricket_player_detection-uvr6z) v1 | 667 (279 unique) | Batsman, Bowler, Umpire, Wicketkeeper | train / val |
| [admin-xy1st/cricket_players_detection](https://universe.roboflow.com/admin-xy1st/cricket_players_detection) v1 | 477 (199 unique) | Batsman, Bowler, Umpire, players, wicketkeeper | train / val |

The original classes are mapped to 4 appearance classes: `batter`, `wicketkeeper`, `umpire`, and
`other` (bowler / fielder / players). Ball and stump labels are dropped. Duplicate images are
removed with pHash; see `scripts/merge_detection_sets.py`.

Excluded: `cricketdataset/cricket-dataset-p4fjj`. It has striker and non-striker labels, but its
licence is "Private".

## 1b. Cricket-ball detection (ball detector fine-tuning)

All sets were downloaded with `scripts/download_ball_sets.py` and merged by `scripts/merge_ball_sets.py`
into one class, `ball`, in `data/ball/` (images are not committed).

| Source | Licence | Footage | Kept train / val |
|---|---|---|---|
| Roboflow cricket-nlp/cricket-ball-detection-f3j3k v3 | CC BY 4.0 | broadcast, behind the bowler (tiny balls) | 2119 / 59 |
| Roboflow cricket-rodct/cricket-oqrza v1 (ball class only) | CC BY 4.0 | broadcast IPL, behind the bowler | 730 / 34 |
| Kaggle kushagra3204/cricket-ball-dataset-for-yolo | CC0 | broadcast and nets | 1276 / 2 |
| Roboflow pirai-sw6uj/cricket-ball-detection-daqbq v9 | CC BY 4.0 | amateur and phone | 515 / 24 |
| Roboflow daniyalworkpace/cricket-ball-detection-8uv1o v4 | Public Domain | mixed (incl. product photos) | 208 / 53 |
| Roboflow yashodha/cricket-ball-detection-cu0z5 v2 | CC BY 4.0 | nets practice | 85 / 0 |
| Roboflow aakash-zd8eu/cricket-ball-detection-v8zic v6 | CC BY 4.0 | nets practice (same footage as cu0z5) | 19 / 0 |
| Roboflow cricket-2rxrt/cricket-ball-detection v1 | CC BY 4.0 | nets practice (same footage as cu0z5) | 0 / 0, all duplicates |

The merge kept 5124 of 8208 raw images: 4952 train and 172 val, of which
93 are broadcast val images (the score that matters for our footage). It also:
- kept each source's own train or val split;
- dropped 813 val images that near-duplicated a train image (perceptual hash,
  Hamming ≤ 6), because several Roboflow sets put consecutive frames of one video in both their
  train and test splits;
- dropped 2271 near-identical train copies (Hamming ≤ 2);
- dropped 0 images matching any of 6095 frames
  sampled every second from our held-out test videos.

## 2. Umpire-signal evaluation (pose rules)

These are Roboflow Universe datasets, **CC BY 4.0**. They are used **only for evaluation**; the
signal scorer has no trained parameters.

| Dataset | Classes | Role |
|---|---|---|
| [prabu/cricket-umpire-action-detection](https://universe.roboflow.com/prabu/cricket-umpire-action-detection) v1 | Wide, Six, No_Ball, Out, No_Action | **dev** (thresholds set here) |
| [umpire/umpire_gestures-zgrrr](https://universe.roboflow.com/umpire/umpire_gestures-zgrrr) v1 | WideBall, LegBye, NoBall, DRS | **test** (evaluated once) |

## 3. Broadcast footage (delivery-outcome dataset, view labels, demo videos)

These are publicly available YouTube uploads (highlights and short clips), listed in
`data/manifests/sources.csv` (video id, match group, kind, use). They are used for non-commercial
research and evaluation under the assessment's terms. Only short processed demo excerpts are
redistributed, as overlays in `outputs/samples/`.

| Group | Video id | Content |
|---|---|---|
| m01 | GArfA0-UVgo | AUS v IND, CWC 2015 semi-final, full highlights |
| m02 | URl9QdCwmmc | IND v AUS, International Masters League 2025 |
| m03 | uMMoV-ncHD8 | Somerset, Vitality Blast 2025 final, extended highlights |
| m04 | yLpo5J7WyAU | PAK W U19 v THA W U19, Asia Cup 2026 (**test**) |
| m05 | lPdhXdSiBzY | BAN v IND, 2nd ODI 2022 |
| m06 | 5nOf9ectVSk | ENG v NZ, 5th ODI 2015, extended highlights |
| m07 | FrARVyykkCU | WI v ENG, 4th ODI 2019 (**test**) |
| m08 | 7oA2t-PdINc | BAN W v IND W, 4th T20I, extended highlights |
| c01–c12 | see manifest | short leg-bye / wide clips and compilations (each its own group) |
| s01–s03 | see manifest | umpire-signal demonstrations (signal rules: dev and test only) |

## 3b. Public delivery-outcome clips (event classifier, TRAIN split only)

Found by searching Kaggle, Hugging Face, GitHub and papers for labelled cricket delivery video. No public
set labels leg byes, so these only add wides, boundaries and normal deliveries. Both are imported by
`scripts/import_external.py`, which drops mirrored augmentation copies and near-duplicates (perceptual
hash) and checks every clip against frames of the held-out test clips (0 overlaps found). They are never
used for testing.

| Dataset | Licence | Clips used | Mapping | CV group |
|---|---|---|---|---|
| [taha1418/Cricket_Delivery_Videos](https://huggingface.co/datasets/taha1418/Cricket_Delivery_Videos) (Hugging Face) | Apache-2.0 | 258 (188 boundary, 70 no_event) | 4 runs → boundary/four, 6 runs → boundary/six, runs/dot/wicket → no_event, byes dropped | one per team pairing (5) |
| [shujaanazhar/cricket-videos-of-legal-wide-lbw-and-no-balls](https://www.kaggle.com/datasets/shujaanazhar/cricket-videos-of-legal-wide-lbw-and-no-balls) (Kaggle) | CC0-1.0 | 113 (36 wide, 77 no_event) | Wide → wide, Legal and LBW → no_event, no-balls dropped | one group |

| [LCric](https://github.com/asap-benchmark/lcric-downloader) (Agarwal et al. 2023), 11 New Zealand domestic matches (YouTube full-match streams) | annotations: research release, cite the paper; videos: YouTube links only | 120 (22 boundary, 98 no_event) | per-ball spans from scoreboard OCR; last 12 s of a span (+2 s) = the delivery that ends it; runs 4/6 → boundary, other non-wide balls → no_event | one per match (11) |

**LCric wides were rejected after checking.** Reading the on-screen scoreboard at the start and end of the
annotated spans showed that the WIDE flag does not line up with a wide in the video (e.g. a "wide" span
reading 4/0 (2 ov) → 5/0 (2.1) → 5/0 (2.2): two legal balls, no extra). The boundary and no_event labels did
line up: 18/18 sampled clips showed the expected score change (+4/+6 for boundaries, a legal ball with
0–1 run otherwise). So only LCric boundary and no_event clips are used. `scripts/import_lcric.py` cuts them;
the annotation download and video links come from the LCric downloader repository.

The Kaggle clips are 1–3 s long and show only the delivery (no umpire signal or aftermath); the report
analyses results with and without these sources (`train_event_clf.py --no-external`).

## 3c. Targeted wide-ball search (added after the first evaluation)

The first test set held only one wide, so YouTube was searched specifically for broadcast overs that
contain wides ("longest over", "11-ball over", "worst over", famous wides). About 35 candidates were
downloaded and screened from frames. Rejected candidates:
- one more video-game clip;
- amateur and club footage, and vertical phone videos;
- news-studio slideshows;
- a re-upload of the Hastings over that is already in training.

14 broadcast sources were kept. Each became its own group, and the train/test split was fixed by a
rule **before any labelling**: `md5(video_id) % 3 == 0` puts a source in test. Two sources were later
excluded on format alone, before their labels were used: w13, a split-screen news re-edit, and w14,
a crossfaded news slideshow. Three more were not labelled for lack of time or value:
- w03, the Tuffey over: 360p, with no-balls mixed in;
- w05, the 1988 match: mostly no-balls;
- w12, the Shaheen over: mostly boundaries.

| Group | Video | Split | Content | Wides labelled |
|---|---|---|---|---|
| w01 | SGARrDOLD2E | train | CPL 2017, 11-ball over | 3 |
| w02 | 2oMdRb6AoFc | train | BBL 2014-15, Brett Lee over | 5 |
| w04 | 3jFTe0VAmH0 | test | IND v PAK, Delhi 1999 | 2 |
| w06 | HOYf1akNS54 | test | BBL final over, Gabba | 1 |
| w07 | WL_MN13h7EA | train | Ashes 2006, Harmison first-ball wide | 1 |
| w08 | YZqJsS5RMvY | train | AUS v IND, Srinath wide (From the Vault) | 1 |
| w09 | luMABsYdznE | test | SL v PAK, big wides (scoreboard never updates) | 0 (3 hard cases) |
| w10 | mZtLJbC42e4 | test | C&G Trophy final 2001, Boswell over | 7 |
| w11 | oafwl7Fst-0 | train | BBL, Tremain over | 4 |
| w15 | jNnIDu9UJ2Q | test | CPL 2024, Roshon Primus over (official CPL upload) | 5 |
| w16 | f9n08ulfOq0 | test | CPL 2026, Cornwall first over (official CPL upload) | 0 (2 fours, 2 sixes, 1 wicket) |
| w18 | A58qnHkaPSo | train | Archive, Max Walker over | 1 |

A second search round added w15–w19. Two of those were excluded on format before labelling: w17, an
edited slow-motion controversy montage, and w19, a fan photo montage. Other candidates were rejected
at screening:
- one more video-game clip;
- edited fan uploads with overlays;
- news mixes and talking-head videos;
- the Bumrah 10-ball over, which is mostly no-balls.

**These labels were made from still frames, not by watching the clips.** They are tagged
`frame_evidence` in `event_labels.csv`, and the evidence for every label is in
`data/manifests/frame_label_evidence.csv`. Method: frames from each proposal plus enlarged
scoreboard crops at its start and end. Rules:
- **Wide** only when the score rises with the ball count unchanged, the umpire's two-arm signal or a
  "WD" ticker entry confirms it, and a no-ball is ruled out (free-hit banner, one-arm signal, ticker).
- **Hard case** (excluded) when the evidence was missing or the clip mixed two outcomes.
- The legal balls in the same overs were labelled too, so that "wide-heavy source" does not become a
  shortcut.

## 4. Pretrained models

| Model | Source / licence | Use |
|---|---|---|
| YOLO26s (COCO) | Ultralytics, AGPL-3.0 | starting point for the fine-tuned player detector |
| YOLO26x (COCO) | Ultralytics, AGPL-3.0 | teacher for pseudo-labelling unlabelled fielders (training data only) |
| YOLO26s-pose (COCO keypoints) | Ultralytics, AGPL-3.0 | umpire body keypoints, frozen |
| OpenCLIP ViT-B/32, `laion2b_s34b_b79k` | LAION / OpenCLIP, MIT | frozen image embeddings (view classifier, context features) |
| BoT-SORT tracker | Ultralytics implementation | multi-object tracking |

Because Ultralytics is AGPL-3.0, this repository is released under AGPL-3.0.

## 5. Datasets considered and not used

- **DeepSportradar cricket-bowl-release** (Kaggle): has person boxes and roles, but its licence is
  CC BY-NC-ND 4.0 (no derivatives), so it was not used for training.
- **SNOW umpire dataset**: the Google Drive links are only partly accessible, so the Roboflow
  umpire-gesture sets were used instead.
- **Cricket Excited Actions (CVPRW 2024)** and the 2022 ball-outcome paper: no Wide or Leg Bye
  classes, and no clear public release or licence.
