# 0005: Per-video annotations file for coach events and views

- Status: accepted
- Date: 2026-11-08, amended and accepted 2026-11-23 (machine suggestions)

## Context
Coaches annotate goals, corners and notes, and make clips, on laptops that may have no
analysis at all. The overlay (0004) is tied to a view and an analysis, so it cannot hold
these.

## Decision
- Each video gets a separate annotations file (JSONL, `type`-discriminated, append-only).
  It is tied to the video, not to a view or an analysis.
- Records: `header` (`kind: "annotations"`, video hash, optional `derived_from`: the
  lineage copied from the video's provenance tag, 0010), `view` (label, crop, sport,
  pitch model), `event`, `delete` (tombstone). A later record with the same
  `id` supersedes the earlier one.
- Views (twin mode) are defined here before any analysis runs. Analysis headers copy the
  view they were run on.
- A clip is an `event` with `pts_start`/`pts_end`. There is no separate clip record. Clips
  stay virtual unless they are exported. Stored pts are exactly what the coach marked, and
  keyframe snapping (0006) is applied at export time.
- Machine suggestions (the playing time from whistles; later goals, corners) are seeded
  into the annotations file as events with `source: auto`, `status: suggested`, the
  generator (stage, version, a digest of its settings) and a confidence. A person
  reviews them by editing: confirming or adjusting makes them `confirmed`, deleting
  rejects them. There is no separate `review` record.
- Ids of suggestions are derived from the video, stage, event type and time, so the same
  detector run by two coaches gives the same ids and their files merge.
- A later run replaces only its stage's unreviewed suggestions (deleted with `reason:
  replaced`), and leaves out moments a person confirmed, adjusted or rejected.
- Bulk per-frame machine output (detections, tracks, camera motion, calibration) stays
  in files of its own and never goes into the annotations file.
- Files from several coaches merge by `id`. `author` records who wrote what.

## Consequences
- Coaches can share small annotation files without the footage or an analysis, and
  they carry the suggestions too: a coach needs no analysis file to see or review them.
- Whoever prepares the footage can review suggestions before handing the file on.
- Machine output and human decisions now share a file. `source`, `status` and the
  generator keep them apart, and re-runs never touch reviewed events.
- Amended before acceptance: the proposal kept suggestions in the analysis file with
  `review` records here, which would have hidden them from coaches without the
  analysis.
- Still open: the event vocabulary per sport, how video-level events refer to teams, and
  merge conflicts. File naming and location: [0011](0011-annotations-file-location.md).
