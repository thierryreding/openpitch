# 0019: Pitch calibration fits a camera to clicked landmarks, and lives with the view

- Status: accepted
- Date: 2026-11-26

## Context
Phase 3 of the roadmap ([overview.md](../design/overview.md)) maps players and the ball
onto the pitch, so that positions, and later events (kick-offs, set pieces), can be
analyzed. The footage it must work on:
- the two-camera rig stitched into a cylindrical panorama (0012): about 4900x1900 px,
  185 degrees wide, from a mast at the side of the pitch;
- single wide-angle cameras: a DJI Osmo in its rectilinear Standard (Dewarp) mode with a
  lens profile ([camera.md](../design/camera.md)), or cameras whose lens is unknown;
- static cameras that sway on a mast or drift on a tripod, measured by the motion file
  ([pipeline.md](../design/pipeline.md), "Camera sway");
- trainings on part of a pitch, and youth pitches whose size and boxes vary a lot.

Earlier records assumed a homography from the image to the pitch: 0003 derives
`pitch_xy` "from the image-space foot point and the resolved homography", the analysis
schema has a `calibration` record with a 3x3 homography and the clicked points, and 0004
puts manual calibration keyframes in the overlay file. Two things changed since:
- A homography maps a plane seen by a pinhole camera. A 185-degree cylindrical
  panorama is not a pinhole picture: the near touchline bends into a V (0016), and no
  single homography maps it to the ground. Distortion of an unprofiled lens breaks it
  too, more so towards the edges where the far corners are.
- The overlay file (0004) was never built, and the user input that exists today, the
  pitch area, lives in the video's view in the annotations file (0005): drawn once per
  video, before or without any analysis, carried across frames by the motion file. A
  calibration of a static camera is the same kind of input: a person clicks it once per
  video, it must survive re-running detection, and coaches without the analysis (or
  without a GPU) must be able to make and share it.

## Decision
- **Pitch model.** A view of a video gets a pitch: a rectangle of length x width in
  meters entered by the user, with the sizes of the centre circle, penalty and goal
  areas, the penalty spot distance and the goal width, which default to the standard
  full-size ones and can be changed (youth pitches use smaller boxes). Pitch coordinates
  are meters with the origin on the centre spot, x along the length towards the right
  end as seen from the camera, y across towards the far touchline, z up. Landmarks are
  named points of that model: the corners, the ends of the halfway line, the centre
  spot, the centre circle's crossings of the halfway line and of the long axis, the
  corners of the penalty and goal areas, the penalty spots, the goal posts and the
  penalty arcs' crossings of the box. A point may also be any position given in meters
  (a cone, a mark of a training pitch). Points need not cover the whole pitch.
- **One camera model for all footage.** A pixel becomes a ray in the camera's frame:
  - a panorama: through the cylinder of its stitch layout (`.stitch.json`, or the
    `stitch` step of its lineage, 0010/0012), exactly as the virtual camera does (0016);
  - a single camera with a lens profile: through the profile's pinhole model and
    distortion;
  - a single camera without one: a plain pinhole whose focal length is fitted too.
  The calibration is the camera's pose on the pitch: its position (x, y, height above
  the ground) and orientation (yaw, pitch, roll), fitted by least squares to the
  clicked landmarks (at least 4, spread over an area, not on one line). It minimizes
  the angle between each clicked ray and the direction from the camera to its landmark,
  started from a coarse search over positions around the pitch, so it needs no initial
  guess and works for any ray model. NumPy only; OpenCV is not needed.
  Residuals are reported per point in meters on the ground (where the clicked ray meets
  it) and in pixels (where the landmark projects), with their RMS.
- A plain homography (4 points or more) stays available for a pinhole picture as a
  check and a fallback, and is exact for an undistorted rectilinear camera. It is not
  used for panoramas.
- **Stored as user input with the view.** The calibration is part of the view's record
  in the annotations file (0005), next to the pitch area: the pitch model, the clicked
  points (landmark name or meters, and the pixel in the reference picture), the camera
  model it was fitted with (lens parameters included, so a later profile change does
  not move old positions silently), and the fit (pose, residuals). A later `view`
  record with the same id supersedes it, like the area. Editing either the area or the
  calibration keeps the other.
- **Sway first, then the calibration.** Points are clicked on the reference picture's
  pixels: a click on a later frame is mapped to the reference through the motion file,
  and a frame's detections are mapped the same way before they are projected, exactly
  as the pitch area is.
- **Projection is derived on load and never stored** (0003). A detection's ground point
  is the bottom centre of its box (its `foot` when given); for the ball, the bottom of
  its box, marked as approximate since the ball may be in the air. Positions further
  than a margin (default 3 m) outside the pitch rectangle are flagged; rays that miss
  the ground (at or above the horizon) give no position.
- Every step is an OpenPitch command (0014): `openpitch pitch landmarks`,
  `openpitch pitch calibrate VIDEO --point NAME=X,Y ...` (non-interactive),
  `openpitch pitch check VIDEO` (residuals, a refit, and the homography check),
  `openpitch pitch positions ANALYSIS [--csv]`. Studio: Analysis > Calibrate pitch (click
  a point, pick its landmark on a small pitch diagram, see the pitch lines projected
  over the video and the residuals), and a top-down pitch view of the players and the
  ball at the playhead.

## Relation to earlier records
- Supersedes the part of [0004](0004-overlay-file-for-user-corrections.md) that puts
  manual calibration in the overlay: the manual calibration of a static camera lives in
  the annotations file with its view. The overlay keeps team and role corrections.
- Extends [0003](0003-jsonl-analysis-file-principles.md): `pitch_xy` is still derived on
  load and never stored, but from the resolved *camera model* (pose and lens), of which
  a homography is the special case of a pinhole camera. The analysis file's
  `calibration` record and the frames' `homography`/`calibration_id` stay reserved for
  machine calibration of moving cameras (phase 4: one per keyframe or frame), which is
  bulk machine output and stays out of the annotations file as 0005 says.
- Fits [0005](0005-per-video-annotations-file.md): a manual calibration is a person's
  input for the video, like the pitch area, not per-frame machine output.
- Uses the panorama's geometry (0012, 0016): to calibration a panorama is not quite an
  ordinary video, it needs its layout. Without one it is calibrated as an unknown lens,
  which cannot fit 185 degrees well, and `pitch check` says so.
- Prepares [0017](0017-per-camera-analysis-as-a-fallback.md): each camera calibrated on
  its own puts both analyses into the shared pitch frame for the merge.

## Consequences
- A coach can calibrate a video in Studio on a laptop without a GPU or any analysis,
  share it with the annotations, and positions follow for any analysis of that video
  without a new detection run.
- The fit is a few milliseconds, so it is redone on every click and the residuals show
  at once which point is wrong.
- The camera's height and position on the pitch come out of the fit: a plausibility
  check (a mast of 6 m should not come out as 20 m), and later the input the virtual
  camera's following and the merge of two cameras need.
- A ray model costs more per detection than a homography (a few NumPy operations per
  point, still well under a second for a half).
- Motion files measure sway as a homography of the picture. For a panorama that is an
  approximation (a rotated cylinder is not a homography of the picture); for the small
  sway of a mast it is far below the clicking error.
- Older OpenPitch versions ignore the new fields of a view, and one that edits the
  pitch area writes the view again without the calibration (as with camera paths,
  0016). The calibration then has to be redone or the file merged by hand.
- Open: automatic calibration from detected lines (phase 4), moving cameras (Falcon),
  the American football field model, and the pitch area derived from the calibration
  (the pitch outline plus a margin) instead of drawn.
