# 0017: Each camera can be analyzed on its own, and the results merged

- Status: proposed
- Date: 2026-11-26

## Context
0012 combines a two-camera rig's recordings into one panorama video at ingest, and
mentions detecting per camera and merging in pitch coordinates only as a later
improvement. But a stitch can fail or be unusable for a recording: the cameras share
too little of the picture to measure the geometry, or no sound to sync on, one camera
was knocked during a half, people close to the rig double at the seam, a camera was set
to a mode without a lens profile, or there is no GPU to encode the panorama in
reasonable time. Such a recording should still be analyzable, not lost.

## Decision
- Each camera's recording (one file per half, 0015) stays a complete input on its own:
  the pitch area, motion, detection, tracking and whistles work on it as on any
  single fixed camera. Nothing in the pipeline may require a panorama.
- A merge step (core job and CLI command) combines the analyses of the two cameras into
  one analysis of the rig. Time comes from the audio sync, which does not need the
  stitch. Positions go into a shared frame: the pitch, once each camera is calibrated
  to it (phase 3), or until then the rig's bearings, through the camera geometry where
  it could be measured. The same player seen by both cameras in the overlap becomes one
  detection, and tracks that pass from one camera to the other are joined.
- Without a panorama, one camera's recording (the left by default) holds the
  annotations (0005) and is the timeline in Studio, with the other camera shown next to
  it in sync (the second camera view). Clips are exported by stream copy from either
  camera, with the times mapped through the sync.
- A merged analysis reads like a panorama's: views and pitch analysis built later work
  on either, so a failed stitch costs the picture, not the analysis.

## Consequences
- Nothing has to be built before it is needed: per-camera analysis works today. The
  merge waits for the first recording that cannot be stitched, or for pitch
  calibration, whichever comes first.
- A merged analysis spans two videos, while 0003 ties an analysis file to one video
  and keeps image coordinates in its pixels. Building the merge needs a record that
  extends 0003: detections tagged with their camera, in that camera's pixels, on the
  primary camera's time.
- Exporting a clip from the second camera needs the sync result kept with the
  recordings, not only inside a panorama's stitch file.
- Each camera is detected at its full resolution, which helps with small players on the
  far side; it costs about as much as detecting on the panorama.
