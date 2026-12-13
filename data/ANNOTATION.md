# Annotation methodology

There are three kinds of labels, each produced differently.

## 1. Delivery outcome labels (`data/manifests/event_labels.csv`)

**Unit:** one *delivery clip*, running from the start of the bowler's run-up in the main broadcast
view to just before the next delivery, capped at 30 s.

**Proposal (automatic):** `scripts/auto_segment.py`
1. Camera cuts are found with an HSV-histogram distance and an adaptive threshold (`src/cricketcv/shots.py`).
2. Each shot is classified by camera view with the trained view classifier (section 2).
3. Every main pitch-view shot of at least 1.2 s starts a delivery proposal, which runs until the
   next proposal. Short clips and compilations instead offer every shot of at least 1 s.

**Labelling (human):** `scripts/label_events.py` plays each proposal at 2× speed with pause,
seek, slow-motion and extend controls. The annotator presses one key:

| Key | Label | Rule |
|---|---|---|
| `w` | `wide` | the umpire signals wide, or the ball is clearly outside the wide guideline and is called wide |
| `l` | `leg_bye` | the ball hits the batter's body (not the bat or glove) and the batters complete runs, signalled leg bye |
| `4` / `6` | `boundary` + sublabel `four` / `six` | the ball reaches or crosses the rope |
| `n` | `no_event` | any other legal delivery: dot ball, runs off the bat, wicket |
| `b` | `no_event`, tag `other_extra` | byes, no-balls and other extras that are none of the target classes |
| `h` | `hard_case` | compound or ambiguous events (e.g. a leg-bye four, or a wide that runs away for byes) |
| `r` | `replay` | a replay of the previous delivery (not a new delivery) |
| `x` | `skip` | not a delivery (close-up, crowd, graphics, a proposal from a wrong view) |

The annotator labels each clip by the outcome of the ball, using the umpire's signal and the
scoreboard change as evidence. Where a clip stops before the outcome is visible, they extend it
with `c` (+5 s), and the stored end frame is extended to match.

Rules used later:
- `hard_case` clips are **excluded from training and from the headline metrics**. They are
  reported separately.
- `replay` and `skip` are never used as training samples.
- `no_event` includes byes and no-balls (tagged `other_extra`), so the model is not rewarded for
  calling every extra a wide.

**Annotator:** a single annotator (the candidate). Agreement between annotators could not be
measured; this is listed as a limitation.

### 1b. Frame-evidence labels (tag `frame_evidence`)
227 proposals from the targeted wide search (two rounds) (SOURCES.md §3c) were labelled from still
frames, not video playback. Each label carries a written reason in
`data/manifests/frame_label_evidence.csv`. Without playback the rule is stricter than for the labels
made by watching:
- a wide needs scoreboard or umpire-signal confirmation;
- anything unconfirmed is `hard_case` and excluded.

## 2. Camera-view labels (`data/manifests/view_labels.csv`)

The middle frame of a shot is labelled as one of `pitch_view`, `outfield`, `player_closeup`,
`umpire_closeup`, `crowd` or `graphics`. They were labelled from contact sheets of shot keyframes
(`scripts/view_sheets.py`) by a single reviewer. Ambiguous frames are not labelled: dissolves,
reverse angles and side-on replays.

- 262 shots from 3 training matches: m01, m06 and m08.
- Evaluated leave-one-match-out (`train/train_view_clf.py`).
- Test-split matches are never used for the view classifier.

## 3. Player boxes

- **Training:** public Roboflow datasets (see `SOURCES.md`).
- **Gap in those datasets:** three of the four datasets never labelled fielders. Unlabelled
  people would teach the detector that "a person is background", so on Kaggle a COCO-pretrained
  YOLO26x adds person boxes (confidence ≥ 0.5) that overlap no existing label, as class `other`.
  The completion log is saved with the run.
- **Role evaluation:** detector and role outputs on frames from the test matches are checked by
  eye (see `REPORT.md`).

## Splits (`data/splits/splits.csv`)

The split is **by match / source video** and was **fixed before any outcome labelling**.

| Split | Contents |
|---|---|
| test | 2 full matches (m04, m07) + 2 short leg-bye clips (c07, c11) + 2 umpire-signal videos (c05 was excluded after review: video-game footage) + wide-search sources w04, w06, w09, w10, w15, w16 (assigned by md5 rule before labelling) |
| train | everything else, including the multi-match wide compilation (it cannot be grouped by match, so it stays in train) |
| dev | the umpire-signal demonstration video, used only to develop the pose rules |

- No frame or clip of a test match is used to train any component: detector, view classifier
  or event model.
- Model selection uses **grouped** cross-validation inside train, with groups = matches.
- Public detector images are de-duplicated with pHash so the same image cannot be in both
  train and val.
