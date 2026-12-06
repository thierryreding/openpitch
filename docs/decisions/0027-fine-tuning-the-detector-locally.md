# 0027: The detector is fine-tuned locally, on labels and checked tracker choices

- Status: accepted
- Date: 2026-12-06

## Context
The ball is the weak point of the analysis. The detector (0007, COCO weights) finds it
in most frames among many candidates, but with little confidence: the tracker's chosen
ball is a median 12 px across and a median confidence of about 0.2, on full-size and
small-sided footage alike ([models.md](../design/models.md), "Training the ball
detector"). Choosing the wrong candidate (a flare, the fence, a spare ball) or missing
the ball costs about a quarter of the frames, and possession, passes and shots all wait
on it.

A detector fine-tuned on this footage (these cameras, heights, light, balls and kits)
should do better. The material is there:
- hand labels (0013): clicked balls, and the verdicts of Studio's chosen-ball review;
- the tracker's choices, which are right 95 to 99% of the time from confidence 0.35, on
  hand-labeled frames, and plentiful: thousands of seconds of play per tournament day.

Three things constrain how:
- **Privacy.** The footage shows minors. Labels hold coordinates only (0013); training
  needs pictures, which must never leave the computer that made them.
- **Licensing.** The weights are Ultralytics', AGPL-3.0 (0007); fine-tuned weights are
  derived from them.
- **Tools, not scripts** (0014): training is something a club with a GPU can do itself.

## Decision
- **One model, fine-tuned.** The detector that runs today (people and ball, tiled) is
  fine-tuned, not replaced by a second, ball-only model: one pass over the tiles stays
  one pass. So that it does not forget people while learning the ball, the people of a
  training image are labeled by the base model's own detections (confidence 0.5 and up)
  where no person has labeled them.
- **The training set is a manifest, the pictures a cache.** `openpitch train` builds a
  set from videos with their analyses and labels files:
  - **Positives:** hand labels (`manual`, `verified`); and the tracker's chosen ball
    from a confidence (default 0.35), not interpolated, at most a few frames a second
    per recording, spread over the playing time.
  - **Negatives:** frames labeled "no ball" (`done` without a ball), and candidates
    rejected in the review (`verdict: not`), which teach what is not a ball.
  - **Scale:** larger balls shrunk to the far side's size (a tile scaled down), since the
    small balls are the ones the tracker's choices lack.
  - **Pictures:** tiles at the detector's tile size around the labels, plus tiles with
    no ball, cut from the footage when training runs.

  The manifest (each item: the video's fingerprint, frame, pts, tile, boxes and where
  each box came from) is a JSONL file in the user data directory; it holds no pictures
  and no file names, only fingerprints. The pictures go to the cache directory, are
  rebuilt from the videos when missing, and are deleted after training unless kept with
  `--keep-images`. Nothing of it is ever committed, uploaded (`openpitch upload`) or
  shared; `openpitch data` lists and cleans it (0018).
- **Held-out recordings decide.** A set names recordings to hold out (whole
  recordings, never frames of one: neighbouring frames are near copies). After
  training, the new weights detect the held-out recordings' labeled frames and are
  scored with `openpitch eval` beside the base weights. The result is printed and kept
  with the weights.
- **Weights stay local and say what they are.** Trained weights go to the user data
  directory's `models/`, with a model card (JSON): the base weights, the training set's
  manifest digest and counts by source, the settings, the held-out scores, the date and
  the tool's version, and the license, AGPL-3.0 as derived from the base weights. They
  are never committed (0007). `openpitch detect --weights NAME` uses them, and the
  analysis header names them as it names any weights. Sharing trained weights is the
  user's decision and outside OpenPitch; nothing in them identifies a recording, but
  they were made from footage of minors.
- **Where.** `openpitch.core.train` (behind the detector backend, 0007: Ultralytics'
  trainer, imported lazily, `gpu` extra) and `openpitch train` as a job (progress,
  cancel). Studio may later start it; labeling and the chosen-ball review stay where
  the hard cases are made.

## Relation to earlier records
- [0007](0007-ultralytics-as-baseline-detector.md): the trainer is part of the backend
  like the detector; weights still are never committed, now also trained ones.
- [0013](0013-labels-file-for-ground-truth.md): its "training comes later" is this;
  labels stay coordinates only, pictures are made locally.
- [0014](0014-every-analysis-is-an-openpitch-tool.md): training is an OpenPitch tool.
- [0018](0018-tidying-up-per-video-data.md): training sets and trained weights are data
  `openpitch data` knows.
- [0003](0003-jsonl-analysis-file-principles.md): analyses made with trained weights are
  analyses like any other; their header names the weights.

## Consequences
- A club with a GPU can make its detector better on its own footage, and see by how
  much on recordings the training never saw.
- The tracker's confident choices label most of the set; a person's time goes to the
  hard cases, through the review that exists.
- Automatic labels carry the tracker's errors (1 to 5% from 0.35); the held-out score
  shows whether that matters, and the threshold can be raised.
- Training takes hours of GPU time and a few GB of cache per run.
- Open: training the tracker's ball choice itself (a learned scorer over candidates),
  and models trained on other sports' balls.
