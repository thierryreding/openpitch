# 0013: Ground truth lives in a per-video labels file

- Status: proposed
- Date: 2026-11-22

## Context
Detection, tracking and ball selection have been measured on synthetic matches and by
eye on short stretches of real footage. Real numbers need ground truth on real footage:
frames where a person has marked the ball (or that there is none) and, later, every
player. The same marks can train a model on the cameras, light and age groups the
detector struggles with (a ball a few pixels wide on the far side at night).

These marks fit none of the existing files: they are not corrections of an analysis
(the overlay, 0004), which are tied to one analysis and its track ids, and not coach
events (the annotations file, 0005), which coaches send each other. They are many
(thousands of frames), include negatives (this candidate is not the ball), and are used
by developers and training jobs rather than by coaches.

## Decision (proposed)
- Each video gets a labels file, `<video file name>.labels.jsonl`, located like the
  annotations file (0011): next to the video, or in the user data directory when the
  folder is read-only. JSONL, `type`-discriminated, append-only, tied to the video by
  its fingerprint, with the same crash safety.
- Records: `header` (`kind: "labels"`, the video), `label` (a frame by index and pts, a
  class, a box in source pixels, `verdict` `object` or `not` for a negative, `source`
  `manual` or `verified` for an accepted machine detection, author, time), `done` (the
  classes whose objects are all labeled in a frame, so that a missing label means
  "none there": what evaluation and training need), and `delete`.
- Labels hold coordinates only, never images. Crops and training images are made from
  the footage when needed, locally, and are never committed (they show minors).
- Studio writes labels (clicking the ball, reviewing chosen balls as a grid of crops).
  `openpitch eval` scores an analysis against them. Training comes later.

## Consequences
- Evaluation on real footage becomes repeatable: the same labeled frames score every
  change of the detector, tiling, tracking or ball selection.
- Labels of one video do not apply to a recode or a clip of it (another fingerprint);
  mapping them through the lineage (0010) is possible later.
- Labels made against one analysis stay valid when the analysis is redone, since they
  refer to frames and pixels, not to detections or track ids.
