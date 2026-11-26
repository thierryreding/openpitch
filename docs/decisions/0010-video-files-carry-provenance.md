# 0010: Derived video files carry their provenance

- Status: proposed
- Date: 2026-11-09, amended 2026-11-25 (the `stitch` step of panoramas, 0012; the `join`
  step of split recordings, 0015) and 2026-11-26 (the `view` step of clips rendered
  through a camera path, 0016)

## Context
Coaches work on recodes: 1080p files made by `openpitch recode`, often from a game file
cut out of a longer raw recording by `openpitch clip`. For them the recode is the
original (see design/workflows.md). Their clips and events refer to the recode. Applying
them to the 4K original later (a better export, analysis on the full resolution) needs to
know which file the recode came from and how its timeline and pixels map back.

The mapping itself is simple. `recode` keeps source timestamps and only scales. `clip`
copies packets and shifts timestamps by the pts of its first keyframe. But a coach's
Studio only ever sees the recode, so it cannot write the link into the annotations file
(0005) itself. The link has to travel with the video file, through cloud storage and
across machines.

## Decision
- Every file written by `clip`, `recode`, `stitch`, `join` and a rendered export (`view`)
  carries its lineage in a container metadata tag `org.openpitch.provenance` (an MP4/MOV `mdta` key, written with
  `movflags=use_metadata_tags`; a Matroska tag, which Matroska upper-cases, so readers
  match the key case-insensitively).
- The value is JSON, `{"v": 1, "steps": [...]}`. Steps run from the original footage to
  this file, one per operation, and each new file appends its step to the lineage of its
  source. A step has `op` (`clip`, `recode`, `stitch`, `join` or `view`), `source` (`content_hash` as in 0008,
  `file_name` as a hint, `width`, `height`, video `time_base`), `pts_offset`,
  `created_at` and `tool`.
- Time maps back per step: `source_pts = seconds / source.time_base + pts_offset`, with
  `seconds` on the made file's timeline. Image coordinates scale to the source size.
  Steps compose, so a recode maps to the raw recording even after the intermediate game
  file is deleted.
- A `stitch` step (a panorama of several cameras, 0012) has more than one source.
  `source` is the first camera, whose timeline the panorama follows, so time maps back
  to it as for the other steps. `inputs` lists every camera with its `source` and its
  sync to the first one (`offset` and `drift_ppm`: a camera's stream time is `t * (1 -
  drift_ppm * 1e-6) - offset` at the first camera's time `t`). `geometry` holds the rig
  geometry and the panorama's projection (about 1 KB, embedded so that it travels with
  the file). Pixels map back to a camera through that geometry, not a scale. A lineage
  with a `stitch` step is a tree: each input's own earlier steps can be found from its
  fingerprint.
- A `join` step (a recording the camera split into several files, joined into one,
  0015) also has more than one source. `source` is the first part, and the joined file
  keeps its timestamps, so time in the first part maps back as for the other steps
  (`pts_offset` 0). `inputs` lists every part in order with its `source`, `start`
  (where its first frame is on the joined timeline, in pts of the joined file's video
  time base, which is the first part's `source.time_base`) and `part_start` (that
  frame's pts in the part, usually 0). A joined time `t` maps to the last part with
  `start <= t / time_base`, at part pts `(t / time_base - start) * time_base /
  part.time_base + part_start`. Image coordinates are the same as in the parts. As
  with `stitch`, the parts' own earlier steps are found from their fingerprints; the
  first part's lineage comes before the `join` step.
- A `view` step (a clip of a panorama rendered through a virtual camera path, 0016)
  maps time like a `clip` step (`pts_offset`: the pts of its first frame in the
  panorama). `view` holds the picture size, the projection and the camera path
  (keyframes in the panorama's pts); pixels map back through it and the layout of the
  `stitch` step before it, not by a scale. A file with a `view` step is not a panorama.
- Readers ignore unknown fields, so steps can gain fields (e.g. a crop for twin-mode
  exports) within version 1. A missing, unreadable or newer tag means no lineage, never
  an error.
- When Studio creates an annotations file, it copies the video's lineage into the header
  `derived_from` (0005).

## Consequences
- Files uploaded for coaches can be traced back to the archived originals by fingerprint,
  and clip markers or events can be moved to the 4K file and snapped on its keyframes
  (markers are stored unsnapped, 0005/0006).
- Tools that rewrite metadata (other editors, some uploaders) may drop the tag. The
  lineage is then lost, but the file still works.
- The file name of each source travels with the file. It is only a hint for finding the
  original; identity is the fingerprint.
- Readers from before the `stitch`, `join` or `view` step see such a file as
  having no lineage (an unknown `op` makes the tag unreadable for them), which is the
  documented fallback. Tags written before these steps read unchanged: the new fields
  are optional.
- Not done yet: reading the lineage to apply annotations to an original. That waits for
  the annotations schema.
