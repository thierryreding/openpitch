# Extraction pipeline

## Stages (proposed)
A staged pipeline, so calibration can be redone cheaply:
1. Detect + track (GPU).
2. Calibrate/propagate homography (mostly CPU). Re-decodes the video and reads the overlay
   anchors.
3. Project to pitch coordinates. `pitch_xy` is derived and not stored
   ([0003](../decisions/0003-jsonl-analysis-file-principles.md)). It is recomputed on load
   from image-space foot points and the resolved homography, using vectorized NumPy:
   seconds for a full match at ~25 detections/frame at 11v11.

Image-space fields are primary. The usual workflow runs the extraction pipeline first,
with manual calibration as the fallback when results are bad. Manual calibration before
any model runs must also be possible.

Candidate pipeline: detection + tracking (YOLO + ByteTrack to start,
[0007](../decisions/0007-ultralytics-as-baseline-detector.md)), field keypoint/line
detection, homography to a pitch model.

## Detection (stage 1, first part)
`openpitch detect VIDEO` (`openpitch.core.detect`, a job) writes `frame` records with
detections to the analysis file ([schema.md](schema.md)), one line per frame as soon as
it is done; running it again continues an interrupted run. Studio draws them
([studio.md](studio.md)).
- Detector backends behind `make_detector(DetectorSpec)`: Ultralytics
  ([0007](../decisions/0007-ultralytics-as-baseline-detector.md)), or any
  `"module:factory"`. A backend takes images in the channel order it declares, and
  frames are decoded straight into it: flipping RGB to BGR copied every tile and cost
  more than the inference of a small model. `available_backends()` says which work here
  (Studio's capability check).
- Ultralytics specifics: weights go to `<cache>/models` (downloaded on first use), its
  usage analytics are switched off in the process, fp16 on CUDA. COCO classes map to
  `person` and `ball` (COCO cannot tell players, goalkeepers and referees apart).
- Decoding runs on its own thread, ahead of the detector, and the tiles of 4 frames go
  to the detector together.
- Defaults: `yolo26m.pt`, 1280 px network input, confidence 0.25 (0.05 for the ball,
  see "Ball"), every frame, tiles of 1280 px with 256 px overlap plus the whole frame.

## Tracking (stage 1, second part)
`openpitch track DETECTIONS` (`openpitch.core.track`, a job) links the detections of a
detection run into tracks and writes a new analysis file (`x.tracks.analysis.jsonl`,
since files are append-only) whose header names the tracker and the detection run.
- ByteTrack (Zhang et al., ECCV 2022) in NumPy: a constant-velocity Kalman filter per
  track, confident detections matched first, then low-score ones to the remaining
  tracks (keeps players through occlusions), new tracks confirmed after 2 frames, lost
  tracks kept 30 frames. Greedy IoU matching instead of an optimal assignment (no SciPy;
  rarely different with IoU costs). Frame gaps from a stride are part of the motion
  model. The ball is not tracked (issue 13).
- CPU only, about 1000 frames/s: it runs on a coach laptop from a detection file, and
  can be redone with other settings without detecting again. Studio prefers a tracked
  analysis over a detection run and colors boxes by track.
- On 10 s of real footage: the static Osmo view kept 21 of about 33 people in one track
  for at least 90% of the clip (50 tracks in all). On the Falcon, tracks break whenever
  the camera pans, since the motion model ignores camera motion: only 6 tracks covered
  90%. Camera-motion compensation (as in BoT-SORT) belongs with the PTZ homography work
  (phase 4). Tiled detection gives many short tracks from flickering distant people.

## Pitch area
Detectors find everyone in the picture. The pitch area, a polygon in source pixels drawn
around the pitch in Studio, tells players from the people next to it
(`openpitch.core.pitch`). It is part of the video's view in the annotations file
([schema.md](schema.md)), since the user draws it and it belongs to the footage, not to
one analysis.
- A person is on the pitch if their foot point (bottom center of the box) is inside the
  polygon, or outside it by at most 0.3 box heights: a player on the touchline has
  their feet on the edge, and a step scales with the person's size in the picture.
- Detection stays unfiltered (the raw machine output, reusable with another area).
  Tracking ignores people outside the area: they stay in the tracked file without a
  track id. `openpitch track` uses the area saved for the video unless `--area none`
  or another polygon is given, and records it in the header. Studio hides boxes off
  the pitch.
- On 10 s of the static Osmo view, a 7-point polygon drawn just outside the lines kept
  a median of 21 people per frame (18 to 24) of 33: all spectators along the near rail
  were out and all players in. Over the clip, 11 on-pitch people kept one track for at
  least 90% of it; without the area half of the long tracks were spectators standing
  still.
- Only for cameras that do not move. On a panning camera the pitch moves in the
  picture; there the area has to come from the pitch outline projected through the
  per-frame calibration (phase 4).

## Resolution
Detector input is far smaller than 4K, so distant players can shrink below what the
detector finds. Tiled (sliced) inference cuts the frame into overlapping tiles that the
detector sees at full resolution, plus the whole frame scaled down for large objects.
Detections touching an inner tile edge are dropped (the neighbouring tile holds the
whole object), then per-class NMS by IoU or intersection over the smaller box removes
duplicates and fragments (`openpitch.core.detect.tiling`).

Measured on the RTX 3080 laptop, 10-30 s of real footage, COCO weights:

| footage | setting | frames/s | people per frame (median) | 5th percentile height |
|---|---|---|---|---|
| Falcon 4K30 (PTZ, tracking play) | whole frame, yolo26m | 41 | 20.5 | 69 px |
| | tiled (8 + 1), yolo26m | 4.5 | 28 | 42 px |
| | tiled, yolo26s | 8.5 | 27.5 | |
| | tiled, yolo26n | 13 | 27 | |
| Osmo 4:3 4K, Ultra Wide (static, whole pitch) | whole frame, yolo26m | 21 (stride 2) | 33 | 45 px |
| | tiled (12 + 1), yolo26m | 3.1 | 34 | 43 px |
| | tiled, yolo26s | 5.8 | 33 | |

Findings:
- On the Falcon, tiling's extra detections are mostly people off the pitch (spectators
  behind the far fence, people on the touchline); players were found either way. On the
  Osmo it adds a few of the most distant players (about 5%) at a quarter of the speed.
  So whole-frame detection is a reasonable first pass for both cameras, and tiling an
  option for 11v11 and distant views.
- Both find spectators, coaches and parents. A pitch area (above) keeps only the
  people on the pitch.
- COCO `sports ball` is not a usable ball detector here: it fires on leaves on the turf
  and on lens flares around floodlights, as well as on the ball (issue 13). The ball
  needs a football-trained model and/or temporal filtering.
- GPU inference is about 20 ms per 1280 px image for yolo26m in fp16. Before frames
  were decoded in the detector's channel order, a third of the time went into copying
  tiles.
- NVDEC next to PyTorch: ffmpeg must not use the GPU's primary CUDA context, which
  PyTorch activates with other flags; decoding then fell back to software silently
  (`core.capabilities.hw_accel` gives ffmpeg a context of its own). Detections are the
  same either way; on this 16-core laptop the speed barely changed (inference bound).

## Views and twin mode
A *view* is a source video + crop rectangle + pitch model (e.g. a half pitch). Analysis
runs per view, so twin mode gives two analysis files referencing the same video. Studio
and a CLI can both define crop rects. Physical split clips can still be produced later via
export, which for a crop means a re-encode.

## Calibration and homography
- Manual calibration is always available as an option (the user clicks known pitch points
  in Studio). Auto-detection is the ideal path, and manual is the fallback when it fails.
  Manual keyframes live in the overlay
  ([0004](../decisions/0004-overlay-file-for-user-corrections.md)).
- Pitch/field model interface (proposed): soccer pitch, American football field with yard
  lines and hash marks, so homography and visualization are sport-agnostic. Metric
  internally. Yards are display-only.
- Static tactical camera (proposed first target): one homography per recording, plus an
  occasional refresh/drift check. Much easier than the auto-tracking camera, and a good
  start for learning.
- Pan/tilt/zoom camera (Falcon, proposed): a camera that rotates and zooms about a roughly
  fixed center relates frames by a homography. Calibrate on keyframes (manual or auto)
  and propagate: H(t -> pitch) = H(t -> keyframe) * H(keyframe -> pitch). Get the
  frame-to-frame H from feature matching or optical flow on the static background, masking
  out detected players. Correct drift by re-anchoring to keyframes and/or field-line
  detection. The user can add manual keyframes where propagation fails. Each frame record
  carries its own homography. Deep point trackers (CoTracker, TAPIR) are a heavier
  alternative to evaluate.
- Lens distortion affects homography. The header `source.lens` records the profile.

## Team assignment
- Stored per player detection (decided).
- Proposed: assign per track (not per frame), using the clicked players as color
  prototypes. Overrides can carry a frame range, since track ids can switch.
- How it is computed (e.g. jersey color clustering) is still open (issue).
