# 0012: Two-camera recordings become one panorama video

- Status: proposed
- Date: 2026-11-22

## Context
One wide-angle camera did not cover the whole pitch well enough, so the tactical
recording moves to two cameras side by side on a bracket, angled outwards
([camera.md](../design/camera.md), [overview.md](../design/overview.md)). A half then
arrives as two recordings, each possibly split into several files, that start at slightly
different moments.

Everything built so far assumes one video file per recording: one timeline, one
annotations file (0005), clip export by stream copy (0006), proxies, the pitch area,
detection and tracking, and one file per clip for coaches. The two recordings could be
combined at three levels:
- in Studio, by showing both cameras in sync (side by side, or switching between
  them) on a shared timeline;
- at ingest, by stitching them into one panorama video;
- in the analysis, by detecting per camera and merging in pitch coordinates.

## Decision (proposed)
- Two-camera recordings are combined at ingest into one panorama video per half, by a
  new core job and CLI command (`openpitch stitch`). It joins each camera's split files,
  synchronizes the cameras from their audio, warps both onto one cylindrical panorama,
  crops it to the band that holds the pitch, and encodes it. Details are in
  [design/panorama.md](../design/panorama.md).
- To Studio and the pipeline the panorama is an ordinary video, like a recording of a
  single fixed camera: clips, export, proxies, the pitch area, detection and tracking
  work on it unchanged, and coaches get one file per clip.
- The panorama carries its lineage like other derived files (0010), with a `stitch`
  step that lists all its sources, each with its time offset, and references the stitch
  geometry. Mapping a panorama pixel back to a camera goes through that geometry, not
  through a scale. This extends 0010's single `source` per step.
- Showing the cameras side by side in Studio stays a fallback, if stitching turns out not
  to work well enough. It would need clips over several videos, which 0005 does not
  cover.
- Later, once pitch calibration exists, detection may run on each camera at full
  resolution and merge in pitch coordinates (the third level). The panorama stays the
  video that people watch and clip.

## Consequences
- Nothing that works on one video has to change, and the rig and the single cameras go
  through the same Studio.
- Every half is encoded once more, on the GPU, before it can be used. The originals
  stay the archive.
- Where the two pictures meet, people close to the camera can appear doubled or cut
  (parallax), and frames of the two cameras are captured up to half a frame apart, so
  fast movement can tear slightly along the seam. Both matter little on the far side of
  the pitch, where most of the play is.
- Both cameras need fixed and equal exposure and white balance, and stabilization off,
  or the seam shows or the geometry drifts (camera.md).
- Annotations of the panorama refer to the panorama. Moving them to a camera's original
  goes through the stitch step of the lineage.
