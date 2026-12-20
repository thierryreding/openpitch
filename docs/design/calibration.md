# Pitch calibration

Pitch calibration maps the picture onto the pitch, so that players and the ball get
positions in meters ([0019](../decisions/0019-pitch-calibration-from-clicked-landmarks.md)).
It builds on the lens geometry of [camera.md](camera.md) and, for the
two-camera rig, on the panorama layout of [panorama.md](panorama.md). The code is
`openpitch.core.pitch` (`model`, `lens`, `calibration`), NumPy only.

## Pitch model
`PitchDims`: a soccer pitch's length and width inside the lines, and its markings: the
penalty and goal areas (depth into the pitch and width along the goal line), the
penalty spot's distance from the goal line, the radius of the centre circle and of the
penalty arc, and the goal width. All default to the standard full size (105 x 68 m,
16.5 x 40.32, 5.5 x 18.32, 11, 9.15, 7.32) and are the user's to change: youth pitches
are smaller, and so are their boxes.

Coordinates are meters with the origin on the centre spot: x along the length towards
the right end as seen from the camera, y across the pitch towards the far touchline, z
up. "Near", "far", "left" and "right" in landmark names are as seen from the camera.

Landmarks (`openpitch pitch landmarks` lists them with their positions):

| group | names |
|---|---|
| corners | `corner_near_left`, `corner_far_left`, `corner_near_right`, `corner_far_right` |
| halfway | `halfway_near`, `halfway_far` (the line's ends), `centre` (the spot) |
| circle | `circle_near`, `circle_far` (on the halfway line), `circle_left`, `circle_right` (on the long axis) |
| each end (`left_`, `right_`) | `post_near`, `post_far`; goal area `six_near_line`, `six_far_line` (on the goal line), `six_near`, `six_far` (front corners); penalty area `box_near_line`, `box_far_line`, `box_near`, `box_far`; `penalty_spot`; `arc_near`, `arc_far` (where the arc meets the box) |

A point may also be any position in meters instead of a landmark: a cone or a mark of a
training pitch. Points need not cover the whole pitch; a training on one half is
calibrated from that half's points.

### Where the size comes from
The size is measured on a satellite map picture, or typed in, and kept by name in the
user's pitch library ([0021](../decisions/0021-pitch-library-and-measuring-on-a-map.md);
`openpitch.core.pitch.measure`, `openpitch.core.pitch.library`):
- The scale is the scale bar's length over its length in pixels.
- Length and width are the means of opposite sides between the four clicked corners.
- The error combines the click error on the corners (the mean of two sides averages it
  down) with the scale bar's relative error (`sqrt(2) * click / bar pixels`).
- Corner angles off square and the mismatch between opposite sides flag wrong clicks
  and oblique pictures.
- Web maps keep one scale over a screenful, so plain distances are enough at pitch
  scale.
- Markings: pitches do not always keep the standard ones, and a wrong box size shows
  in the calibration only as large residuals. Once the corners are placed, the
  markings are drawn onto the picture through the homography from pitch meters to
  the four corners (`pitch_to_picture`; markings are symmetric about both axes, so only
  which pair of sides is the length matters). Each size has handles
  (`marking_handles`: a box's front middle for its depth, its front corners for its
  width, the spots, the circle's top and bottom, the posts); a dragged handle is mapped
  back to the pitch and becomes the size (`marking_value`), the same at both ends. The
  library entry lists the markings fitted on the map (`markings`); the others are the
  standard ones, scaled on a pitch too small for them. On the command line, `-m NAME=`
  measures a marking as a distance between two clicks.
- A map entry also keeps the map picture, the clicks (scale bar ends, then corners) and
  the scale bar's length, so Studio's pitch library dialog can open it again with its
  points and fitted markings. The picture is copied into `maps/` next to the library
  file, named after its content (`store_map_picture`), and referred to relative to the
  library's folder, with the original file's name for display: moving or deleting the
  screenshot breaks nothing, and the library moves with its maps. Like the library, the
  copies stay on the user's computer (0021); the sizes, not the picture, go into each
  video's view. Editing an entry is a new record of the same
  name; a rename is a record under the new name and a `pitch_removed` of the old one
  (`update_pitch`). Typing over a map entry's length or width makes it `given`; its map
  points stay.

When a library pitch is used, its size is copied into the view.

## Lens: pixels to rays
A pixel becomes a ray in the camera's frame (x right, y down, z forward), and a ray a
pixel (`openpitch.core.pitch.lens`). Pixels are continuous source pixels (pixel `i`
covers `[i, i + 1)`).
- `cylinder`: a panorama of the rig. Its layout (`.stitch.json`, or the `stitch` step of
  its lineage) gives the azimuth `theta = theta0 + x / focal` and `h = h0 + y / focal`
  (the tangent of the elevation, down positive) of each pixel; the ray is
  `(sin theta, h, cos theta)`. A proxy or a recode of another size is scaled. This is
  exactly the geometry the virtual camera uses (0016).
- `pinhole` with `source: profile`: a camera profile's intrinsics and OpenCV distortion
  (`k1 k2 p1 p2 k3`, undistorted iteratively); OpenCV's principal point moves by half a
  pixel into continuous coordinates. A profile of the fisheye model becomes a `fisheye`
  lens with `source: profile` and all four terms (and `fy` as `focal_y`). A profile only
  scales to a picture of the same aspect ratio (a proxy, a recode). Another aspect
  ratio is another crop of the sensor (16:9 cut from 4:3), so it is refused.
- `pinhole` with `source: known`: a camera whose lens OpenPitch knows (the DJI Osmo
  Action 6 in Standard (Dewarp) FOV with stabilization off, as for stitching).
- `pinhole` with `source: fitted`: an unknown lens, rectilinear and centred, its focal
  length fitted with the pose (one more unknown, so 5 points at least).
- `pinhole` with `source: given`: a focal length given by the user (`--focal`).
- `fisheye`: a wide lens that is not rectilinear, such as an action camera's Wide or
  Ultra Wide FOV. The distance from the centre grows with the angle off the axis:
  `r = f * theta * (1 + k1 theta^2 + k2 theta^4)`, which is OpenCV's fisheye model
  with two terms. A ray is `(sin theta * x / r, sin theta * y / r, cos theta)`.
  - With `source: fitted`, `f`, `k1` and `k2` are fitted with the pose. `k2` is
    fitted only from 8 points on, since fewer points let it follow the click errors.
  - It is the default for a DJI recording in a FOV setting other than Standard, and
    `--fisheye` asks for it. It approximates a rectilinear lens too (`tan theta` is
    about k1 = 1/3).

  On a real match half in Ultra Wide with stabilization on (3840x2880, 23 landmarks
  over the whole pitch), a rectilinear lens of fitted focal length had an error of
  95 px and 4.4 m RMS. The fitted fisheye had 7 px and 0.8 m (largest 1.8 m, at the
  far end of the halfway line). It put the camera 4.7 m up, 115 degrees across.

The lens is stored with the calibration, parameters included, so the positions of a
video do not move when a profile is replaced; calibrating again picks the new one.

## The fit
The calibration is the camera's pose: its position `C` (meters; z is the height of the
lens above the ground) and the rotation `R` from pitch to camera directions (a pitch
point `X` is seen along `R (X - C)`). Given at least 4 points, not on one line:
1. Search: positions on a grid around the points (25 x 25 across, at heights from 1.5 to
   40 m; with an unknown lens also fields of view from 40 to 140 degrees, for an
   unknown fisheye from 60 to 180 degrees with no distortion). For each,
   the best rotation follows in closed form (Kabsch: the clicked rays onto the
   directions from the position to the landmarks), and the misfit is scored. The grid
   is scored at once in NumPy, about 5000 positions per field of view.
2. Refine the best 6 by Levenberg-Marquardt on all unknowns (rotation vector, position,
   the log of the focal length if it is fitted, and a fisheye's k1 and k2), minimizing the difference between
   each clicked ray turned into the pitch frame and the unit direction to its landmark,
   times the lens's pixels per radian: about the error in pixels. Angles rather than
   meters on the ground, because a point near the horizon has a huge error in meters
   for a pixel of clicking, and the pixel scale because otherwise, with the focal length
   free, a camera far away with a long lens makes every angle small.
3. Keep the best pose above the ground (the mirror image under it fits as well).

It takes 30 to 110 ms (fixed and fitted focal length), so Studio refits on every click.

Results (`FitResult`): per point the error on the ground in meters (where the clicked
ray meets the ground, to the landmark; none if the ray misses the ground) and in pixels
(where the landmark projects, to the click), their RMS and maximum, the RMS angle, and
the redundancy (2 equations per point beyond the 6 or 7 unknowns; 0 would fit any
points exactly and check nothing). A wrongly named point stands out with the largest
error. The camera's angles (`CameraPose.angles`): yaw from looking straight across the
pitch towards the right end, pitch up positive, roll positive when the picture's right
side dips.

A plain homography (normalized DLT) is fitted too as a check, from the undistorted
picture of a pinhole lens to the ground (`homography_check`, 5 points at least). It is
exact for a rectilinear camera, so its error should match the pose's; for a panorama no
homography exists.

On synthetic cameras (tests/test_pitch_calibration.py: a 64 x 45 m youth pitch, a
camera 6 m up and 4 m behind the near touchline; the Osmo's 3840x2160 rectilinear lens
and a 185-degree panorama like the rig's): exact points give the pose back to a
millimetre and a thousandth of a degree; with 1.5 px of clicking noise the position is
within 0.5 m and the angles within 0.3 degrees; an unknown lens gets its focal length
within 2%.

On a real rig panorama (4892x1926, 185 degrees; a still of a training recording): 9
landmarks picked by hand on the still, without zooming tools (the far end of the
halfway line, the centre circle's crossings of it, both near corners, and the near
corners of both penalty areas). With a full-size pitch assumed (105 x 68 m) the fit put
the camera on the halfway line (x -0.1 m), 2.1 m behind the near touchline and 4.4 m up,
level within 1.5 degrees, at 7 px RMS; the near corners, left out of that fit,
projected within 20 px of where the touchline met the goal line. Scanning the size, 102
x 66 m fitted best (5.3 px RMS, 1.7 m on the ground, the camera 4.2 m up); the largest
errors in meters were the far points, where a pixel covers a metre or more of ground
(the far end of the halfway line 4.2 m, the near corners 0.15 m). Leaving one point out
at a time moved it by 1.4 to 2.9 m on the ground, except the far end of the halfway
line (10 m). So: the pose and the pitch size come out plausibly from a few points of a
still, and the far side needs careful clicks (zoomed in) and the real pitch size.
Not yet measured: positions against ground truth.

## Storage
The calibration belongs to the video's view in the annotations file, next to the pitch
area ([schema.md](schema.md)): `pitch` (the `PitchDims`) and `calibration`
(`PitchCalibration`: the points, the lens, the pose and the fit). A calibration in
progress (fewer than 4 points) is saved without a pose. Points are in pixels of the
reference picture: the motion file's first reference, which is the video's first frame
([pipeline.md](pipeline.md), "Camera sway"); a point clicked on a later frame is mapped
there through the motion file, and records the frame it was clicked on.

## A field on the pitch
[0024](../decisions/0024-a-field-on-the-calibrated-pitch.md); `openpitch.core.pitch.field`.
A small-sided game is played on a field marked with cones on a full-size pitch. The
camera is calibrated on the full-size pitch (the reference pitch: its size measured on
a map, its landmarks clicked, as above). The field is a second, optional step:
- Its marks are clicked in the video (`FieldPoint`: a name and a pixel of the
  reference picture), named as seen from the camera: the four corners
  (`corner_near_left` and so on), the middles of the near and far sides
  (`halfway_near`, `halfway_far`), the centre and the goal posts (`left_post_near` and
  so on, `goal_width` apart, 5 m by default). Other landmarks are refused: cones mark
  nothing else.
- The calibration turns each click into a point on the reference pitch's ground, and
  `fit_field` fits the field's centre, angle and size: for a given angle the points in
  the field's axes are linear in the centre and the half sizes (least squares), and the
  angle is searched over the full turn in 2 degree steps, then refined by golden
  section. A half turn with negative sizes fits as well, and is never taken. With the
  size unknown it needs 3 marks that span both sides and measures the size; with the
  size given (either way round, both are tried), 2 marks place it.
- `orient` then turns the field so that its x axis runs along its longer side,
  pointing right as seen from the camera, or away from it when the length points at
  the camera (fields across a full-size pitch). The markings of a measured field are
  scaled to its size (`pitch_dims`, as for the pitch library).
- The view stores the field (`PitchField`: its `PitchDims`, the clicks, the centre and
  angle on the reference pitch, the fit with each mark's error in meters). Calibrating
  the camera again places it again from the same clicks.
- `FieldCamera` wraps the calibrated camera so that its ground coordinates are the
  field's: `Projector(..., field=...)` uses it, so positions, the outside flag,
  smoothing, the pitch view and the team shape all work on the field unchanged, and
  `project_lines` draws the field's lines into the video.
- `field_area` makes a pitch area from the field: its rectangle and a margin around it
  (3 m by default, chosen in Studio and with `--margin`),
  projected into the picture every 0.5 m, cut to the picture.

On synthetic fields (tests/test_pitch_field.py), the centre, angle and size come back
within 0.2 m, 1 degree and 0.5 m with 0.2 m of noise on each mark.

## Positions
Pitch positions are derived on load and never stored (0003; `openpitch.core.pitch.project`).
- The ground point of a detection is its `foot` when the detector gave one, else the
  bottom centre of its box. For the ball that is the bottom of its box: right when it
  rolls, too far away when it is in the air, so ball positions are marked
  `approximate`. (The ball's height could later come from its size in the picture.)
- The ground point is mapped to the reference picture through the motion file
  (`MotionTrack.at`, sway or a knock), then through the calibration onto the pitch,
  like the pitch area.
- A position further than a margin (3 m by default) outside the pitch rectangle is
  flagged `outside`: someone behind a goal or along the rail, or a wrong calibration. A
  ground point whose ray misses the ground (at or above the horizon) has no position.
- `positions(analysis)` reads an analysis frame by frame; `openpitch pitch positions
  ANALYSIS [--csv FILE|-]` summarizes or writes them.
- With a team assignment ([pipeline.md](pipeline.md), "Team assignment"), tracked
  people get their team and role (`positions(analysis, teams=...)`; the command uses it
  whenever the analysis has colour samples).
- Positions jitter with their box's bottom, by up to a metre of depth on the far side.
  For distances and the team shape they are smoothed per track segment, each with the
  meters per pixel at its point (`Projector.jacobian`; [pipeline.md](pipeline.md),
  "Smoothed positions").

## Commands
`openpitch pitch landmarks`, `calibrate`, `field`, `check` and `positions`
([guide/commands.md](../guide/commands.md), "Calibrate the pitch and export positions").
`calibrate` is non-interactive (the points on the command line), so tests and scripts
use it too.

## Studio
Analysis > Calibrate pitch and View > Pitch view ([studio.md](studio.md), "Pitch
calibration and the pitch view"; [guide/studio.md](../guide/studio.md), "Calibrate the
pitch").
