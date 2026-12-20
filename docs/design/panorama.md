# Two-camera panorama

How a recording from the two-camera rig becomes one panorama video
([0012](../decisions/0012-two-camera-recordings-become-one-panorama.md)). Built: the
audio sync (step 2) and `openpitch stitch` (steps 3 to 7, one file per camera at a
time), measured on a training recorded with the two-camera rig. Split files are joined
before the stitch (step 1, `openpitch join`). How to use it:
[guide/stitch.md](../guide/stitch.md).

## The rig
Two cameras of the same model side by side on a bracket, angled outwards, in a
rectilinear FOV with stabilization off: Standard (Dewarp) on the Osmo Action 6, 103.5°
wide, f about 1515 px at 3840x2880. With the axes 76° apart they would cover 180° with
28° of overlap ([camera.md](camera.md)); the rig as built has them about 81° apart:
185° with 22.5° of overlap. Exposure, ISO, shutter and white balance are set by
hand, the same on both cameras, so that the two pictures match at the seam.

## Steps of `openpitch stitch` (a job)
1. **Join segments.** Each camera splits a recording into 16 GiB files, which continue
   frame by frame ([video.md](video.md), "Multi-segment recordings"). They are joined
   into one file per camera first, by stream copy (`openpitch join`,
   [0015](../decisions/0015-split-recordings-are-joined-into-one-file.md)), and the
   stitch takes the joined files. Reading the parts as one stream without the copy
   stays possible later, if the disk space turns out to be a problem.
2. **Synchronize.** The two cameras start at different moments, and their clocks run at
   slightly different rates (a few tens of ppm: up to about two frames over a half at
   60 fps). Both microphones hear the same whistles, shouts and kicks from 10 cm apart,
   so the offset comes from cross-correlating the audio in windows spread over the half,
   and a straight-line fit through the offsets gives both the offset and the drift. A
   clap at the start helps but should not be needed. When the audio fails (wind, one
   microphone covered), Studio's second camera view shifts one camera by hand
   ([studio.md](studio.md), "Second camera"); that offset is not yet passed on to
   the stitch.
   The cameras are not genlocked: their frames are captured up to half a frame apart.
   The panorama uses, for every frame of the first camera, the nearest frame of the
   second.

   **Built: `openpitch sync LEFT RIGHT [--json]`** (`openpitch.core.stitch.sync`, a
   job). Both audio tracks are decoded to mono at 16 kHz. A coarse stage
   cross-correlates their log energy in 10 ms hops (slow changes over 1 s removed) over
   the lags within 10 s of the offset the files' own times suggest, or over every lag
   with at least 30 s of overlap without them or when the narrow search finds no sync.
   The estimate is the difference of the two files' starts. Each file's start is its
   modification time minus its duration (the cameras write a file when the recording
   stops) when that agrees within 3 s with its own creation time (whole seconds) or it
   has none; else its creation time, since copies and `openpitch join` reset
   modification times. The command prints the estimate next to the result, so a camera
   clock that is off shows. A fine stage searches 10 s windows of the left track
   (every 30 s, at least 10) within ±1 s of the coarse offset in the right track by
   GCC-PHAT (the cross-power spectrum normalized by its magnitude, 100 Hz to 7 kHz,
   argmax refined by a parabola). A window's score is the peak over the standard
   deviation of the correlation: noise alone scores about 5, windows of a training
   scored 20 to 90, and from 8 a window takes part in the fit. A robust straight line
   (Theil-Sen, then least squares on the windows within 2 ms of it) gives the offset and
   the drift. "Left" and "right" are only the order of the two files given; nothing
   depends on which side a camera is on. Convention: a sound at left time t is heard at
   right time t − offset(t), offset(t) = offset + drift·t, both in each file's own
   stream seconds; offset > 0 means the right camera started later. With fewer than 3 windows agreeing it fails ("no
   common sound") instead of guessing; with fewer than a quarter it says it is
   uncertain. `nearest_frames` gives, for each frame of the left camera, the nearest
   frame of the right one (by pts, from the frame indexes).

   Measured on a training recording with two cameras, A given first and B second (4K,
   48 kHz AAC; the 13.9-minute part took 10 s on the development laptop, most of it
   decoding the audio). The offset is how much later camera B started:

   | part | offset | drift | residual | windows |
   |---|---|---|---|---|
   | 13.9 min, started together | +1.3259 s | −3.7 ppm (−3.1 ms) | 0.14 ms | 28 of 28 |
   | 3.8 min | +81.918 s | −3.7 ppm | 0.20 ms | 10 of 10 |
   | 4.9 min, camera B at 1080p30 | −45.163 s | −3.4 ppm | 0.11 ms | 10 of 10 |
   | 1 min | −31.466 s | −1.3 ppm | 0.04 ms | 10 of 10 |

   The creation times were 0, 83, −45 and −31 s apart, the file times within 0.2 to
   0.6 s of the audio's offsets (five pairs); the narrow search found every pair, and
   the search over every lag found the same offsets without them. The drift is the same few ppm in every part (about 2 ms over
   10 minutes, a tenth of a frame at 60 fps), and the residuals are a hundredth of a
   frame. A by-hand prototype of the same method agreed within 0.1 ms and 0.2 ppm.
3. **Geometry, once per rig setup.** The rig is rigid, so the warp is computed once and
   reused for every frame: from the camera profiles (focal length, principal point) and
   the rotation between the two cameras, refined on features in the overlap of a few
   frames. A setup that changed (bracket readjusted) needs it again. The geometry is
   stored next to the panorama and referenced by its lineage, so pixels can be mapped
   back to either camera.

   **Built** (`openpitch.core.stitch.geometry`). The cameras are 10 cm apart, so beyond
   a few metres their pictures differ by a pure rotation ``R`` (``d_left = R d_right``
   for the bearings of one point, camera axes x right, y down, z forward). From three
   frame pairs spread over the recording, at full resolution: grayscale with CLAHE
   (3.0, 16x16 tiles; night footage), SIFT (20000 features, contrast threshold 0.01)
   only in the overlap strips (the left camera's right 40%, the right camera's left
   40%), brute-force matching with Lowe's ratio 0.75, the matches of all pairs pooled,
   a homography by MAGSAC (3 px) for the inliers, then ``R`` by Kabsch (SVD) on the
   bearing vectors ``K^-1 [u v 1]``, refitted three times without the matches above
   max(3 px, 90th percentile). The focal lengths are not fitted: they come from the
   profile, 1515 px at 3840 px wide with the principal point in the centre, the same
   for 4:3 and 16:9 (the 16:9 modes crop the sensor vertically; the fits below confirm
   it) and scaled for smaller sizes. Recordings in another mode (by the DJI metadata)
   or without metadata are refused unless a focal length is given. Fewer than 50
   inliers stop it with an error instead of a wrong panorama. The geometry is a JSON
   model (`StitchGeometry`) and goes into `<output>.stitch.json` with the sync, the
   layout and the gains; `--geometry` takes that file for another recording of the
   same setup (the sync is reused only for the same two files, by fingerprint).

   Measured on a training recorded with the two-camera rig (inliers of the pooled
   matches, reprojection error in the left camera):

   | part | inliers | median | 95th pct | angle |
   |---|---|---|---|---|
   | 4:3 4K60, level | 337 of 447 | 1.28 px | 2.57 px | 81.10° |
   | 16:9 4K60, elevated position | 270 of 359 | 1.30 px | 2.61 px | 80.57° |
   | left 16:9 1080p30, right 4K60 | 386 of 483 | 0.85 px (1080p) | 2.11 px | 81.11° |
   | 16:9, rig tilted down a little | 65 of 170 | 2.02 px | 4.14 px | 81.55° |
   | 16:9, rig tilted down steeply | 74 of 158 | 2.29 px | 3.73 px | 81.60° |

   The rotation is almost purely about the cameras' vertical axis (rotation vector
   [−0.93, 81.10, −0.16]° on the level part). A by-hand scan of the focal length
   gave the lowest error at 1500 to 1515 px, which confirms the profile. Tilted down,
   the overlap shows more of the near pitch, where the 10 cm between the cameras
   shows as parallax, and less far scenery: fewer inliers and larger errors, still
   above the limit. The bracket was set up again between parts, so the angle varies
   by half a degree: the geometry is per setup.

   **Ground model** (docs/decisions/0037, `--geometry-model ground`). On a rig tilted
   down most matches are on the ground 3 to 7 m below it, and the lenses' offset shows
   as parallax that the rotation fit takes for a roll of one camera. The ground model
   explains each match either as far (``d_left ~ R d_right``) or as a point on the
   ground plane ``n . X = d`` in the left camera's frame seen from the right lens at
   ``t``: it fits ``R``, ``u = t / d`` and the unit normal ``n`` (8 parameters) by
   Levenberg-Marquardt on the reprojection error in the left camera. Starts: ``R`` of
   the rotation fit, ``u = (0.03, 0, 0)``, the normal of a level rig looking down by 0,
   15, 30, 45 or 60 degrees; the best by a truncated mean square error wins. Each start
   first takes every inlier of the rotation fit as ground (to get near), then in rounds
   assigns each match to the model that explains it better, drops those above max(3 px,
   90th percentile) and refits. Fewer than 20 matches that only the ground explains
   (their far error above the limit): the rotation is kept, with the reason in
   `fallback`. A height (`--height`) only gives ``t`` in metres. The panorama is still
   warped as a rotation, with the corrected ``R``.

   On the night match above (3 frame pairs, 290 matches): rotation 125 inliers, median
   3.05 px; ground 147 inliers (141 on the ground, 6 far), median 0.94 px, the lenses
   14.7 cm apart along the bar (at 3.95 m), ``R`` changed by 2.1 degrees. The pitch
   calibration of the panorama, its points carried over: 12.6 px -> 11.3 px, 3.5 m ->
   1.7 m on the ground, the camera 3.55 m -> 4.24 m high. What remains is mostly the
   penalty areas' lines at both ends, mirrored (+-15 to 22 px along the touchline),
   not the halves: still open.

   Pixels between two stitches of the same recordings (`move_points`): a panorama pixel
   becomes a bearing in the camera that shows it (the one farther from its image
   border, as the seam) and a pixel of the other panorama through that camera. Exact
   beyond a few metres; `openpitch carry` uses it for the pitch area and calibration.
4. **Project.** Both images are warped onto a cylinder around the vertical axis:
   vertical lines (players, goal posts) stay vertical, and 180° fit in one image. At the
   cameras' own angular resolution, 180° are about 4800 px wide.

   **Built** (`openpitch.core.stitch.panorama`). The middle frame is half the rotation
   (``H = exp(w/2)`` for ``R = exp(w)``: a bearing ``d`` of the middle frame is ``H d``
   in the left camera and ``H^T d`` in the right one). The cylinder's axis is the
   rotation axis between the cameras, which is the bracket's pivot and about vertical
   when the rig is level. Column = azimuth, row = tan(elevation), a pixel looks along
   (sin θ, h, cos θ), at the larger camera focal length per radian (`--scale` changes
   it). Remap grids for both cameras are computed once; a still shows the warp.
   A rig tilted down tilts the axis with it and the horizon bends into an arch:
   `--tilt` (the rig looks down by that many degrees) and `--roll` (it leans right)
   turn the axis back by hand. On the training recording a rig tilted down steeply was
   levelled with `--tilt 35` (the far touchline straight); automatic levelling is open
   (below).
5. **Crop.** The pitch fills a horizontal band; the sky above and the foreground below
   are cut. The band is set once per setup (in Studio, like the pitch area) and gives a
   panorama of about 4800x1600 to 4800x2000 px.

   **Built** as `--top`/`--bottom` (elevation in degrees). By default the rows where
   some camera covers at least 90% of the azimuth, limited to 30° up and 45° down: on
   the level 4:3 part 185° of azimuth, 4892x1926 px (+30° to −34.7°), on 16:9 parts
   about 4870x1580. Sizes are even. After `--tilt` the cameras' footprints curve and
   the default band gets thin, so the crop is set by hand. Setting it in Studio is
   still to come.

   **Profiles** (decision 0035, `--profile`, stored in the spec): **normal** is the
   sizing above. **strict**, the default for new stitches, takes the crop as the least
   to show, grows it to 22:9 (rows at the bottom when it is wider, columns at both
   sides when narrower), and sets the focal length so that the size is the nearest
   352n x 144n (whole 16x16 blocks): `panorama.make_layout` via `_strict`. On a mast
   at the touchline, `--top 4 --bottom -55` gives 5632x2304 (n = 16) at 212° of
   azimuth, focal 1522 instead of 1515, bottom at −55.3°; a recode to 1440 rows is
   exactly 3520x1440. Stitch files from before profiles are normal; a new stitch that
   reuses one with `--geometry` is strict unless `--profile normal` is given.
6. **Blend.** Across the overlap a narrow, feathered seam, placed where it cuts the
   fewest people. A seam that moves around people is left for later, if a fixed one
   shows too much.

   **Built** with a fixed seam: each camera's weight follows its distance to its image
   border, the seam is where both are equal (the middle of the 22.5° overlap, at about
   the halfway line on the training recording), feathered over 3° (`--feather`).
   Per-channel gains, measured in the overlap on the geometry's frame pairs (the ratio
   of the means of pixels neither dark nor clipped, each camera moved halfway), hide
   most of the exposure and white balance difference; on the training the cameras'
   blue channels differed by about a third in the overlap (gains 0.86 and 1.17). Seen on the 4:3 part: the halfway line, the centre circle, the far
   fence and goals continue across the seam with no visible step. A player 5 to 10 m
   from the rig, right at the seam, shows a faint doubled leg, and the halfway line on
   the near pitch, 2 to 4 m away, a ghost a few pixels wide. The near railing (1 to
   2 m) is at the outer edges of the panorama, not in the overlap.
7. **Encode.** HEVC (H.264 stops at 4096 px wide), with NVENC when it works, keyframes
   as for other recodes, the audio of the first camera, and the provenance tag with the
   `stitch` step (0012). Then a proxy, like for any video.

   **Built** (`openpitch.core.stitch.run`, a job). The panorama follows the left
   camera's frames and frame rate; each is paired with the nearest right frame by the
   sync. Both videos decode on threads of their own (NVDEC when it works), the encoder
   runs on a third. HEVC yuv420p BT.709 limited range in MP4 (`hvc1`), NVENC or x265
   with recode's "normal" quality and 5 s keyframes, timestamps starting at 0, the left
   camera's audio for the same span by stream copy, and the provenance `stitch` step
   (left camera as `source`, both cameras with the sync as `inputs`, the geometry; see
   [video.md](video.md), "Provenance"). The video is encoded in 30 s parts that are
   renamed into place when complete, so a cancelled run continues; they are joined at
   the end. `--still` writes one frame as an image, `--start`/`--duration` a stretch.
   Cameras recording different sizes work (the left one at 1080p30 and the right at
   4K60: a 30 fps panorama at the finer resolution), with a warning.

## Speed
Measured on the development laptop (RTX 3080 laptop GPU, 16 threads), 4:3 4K60 10-bit
HEVC from both cameras, 4892x1926 panorama, NVENC:

| stage, alone | frames/s |
|---|---|
| decode both cameras (NVDEC, RGB on the CPU) | 44 pairs |
| warp + blend, OpenCV `remap` (CPU) | 52 (36 with the YUV conversion) |
| warp + blend, torch `grid_sample` (GPU, YUV on the GPU) | 49 (42 with the upload/download) |
| NVENC HEVC encode | 48 |

The whole job, with decoding, warping and encoding on separate threads: 28.5 frames/s
with torch (30 s of a training in 63 s, plus about 20 s of setup: sync 11 s, frame
index, geometry 4 s), 18.8 frames/s with OpenCV, where the remap competes with the
decoders' RGB conversion for the CPU. At half size (2446x964) 33 and 31 frames/s:
decoding is the limit. A half of 30 minutes at 60 fps takes about an hour with torch.
The 1080p30 + 4K60 pair runs at 17 frames/s: the right camera's frames are all decoded
and every other one is dropped.

The bottleneck is decoding to RGB on the CPU (two 4K frames per panorama frame).
Faster would be to keep the frames on the GPU from NVDEC to the warp. A 30 fps panorama
from 60 fps cameras would still decode every frame (P-frames need their references) but
convert only half of them to RGB, warp and encode half.

Size: about 22 Mb/s at full size with NVENC "normal", 165 MB per minute (a training
with little motion; a match will be more). About 5 GB per 30 minute half.

## Studio, sharing and analysis
- Studio opens the panorama like any other video ([studio.md](studio.md)). Its proxy
  makes it play on laptops. Clips are marked and exported from it by stream copy. It is
  watched through the virtual camera (below).
- To check the cameras before (or instead of) stitching, Studio shows one camera's
  recording next to the other's in sync, with a seam view of the overlap and a
  shift by hand ([studio.md](studio.md), "Second camera"). It is a view only.
- Sharing: 4800 px wide HEVC may be too large for some phones and tablets to decode in
  hardware (issue 08). `openpitch recode` can scale it down for sharing (for example to
  3840 px wide).
- Analysis: the panorama behaves like one fixed camera, so the pitch area works.
  Players on the far side are small in a 4800 px wide image, so tiled detection is
  likely needed there. Later, with pitch calibration, detection may run on each camera
  at full resolution and merge in pitch coordinates (0012).
- If a recording cannot be stitched (no shared picture or sound, a knocked camera, too
  much parallax, no GPU), each camera is analyzed on its own and the analyses are
  merged, with one camera's recording as the timeline and the other next to it in
  Studio ([0017](../decisions/0017-per-camera-analysis-as-a-fallback.md), accepted).
  Per-camera analysis works today; the merge is not built yet.

## Virtual camera
Watched whole, the panorama looks odd: the near touchline bends into a V. It is viewed
through a virtual camera instead
([0016](../decisions/0016-virtual-camera-paths-for-panoramas.md)): a normal
(rectilinear) view panned across it, or a Panini overview of the whole width. The
panorama stays the master for clipping and analysis.

**Built: viewing** (`openpitch.core.stitch.view`, `openpitch view`, Studio's View >
Virtual camera, [studio.md](studio.md)), camera paths on clips, following the action
and rendering clips from the panorama (below). Rendering from the cameras' originals is
a later step.
- **Layout.** A view needs the panorama's layout (`PanoramaLayout`: `focal` px per
  radian, `theta0` and `h0` of the top-left corner), from `<panorama>.stitch.json`, else
  from the `stitch` step of the file's lineage, which holds the whole stitch file and
  which clips and recodes keep ([video.md](video.md), "Provenance"). Only the layout is
  read (`find_layout`), so a stitch file of another version works. A recode or a proxy
  of another size scales the positions.
- **Frame.** A view is yaw, pitch and horizontal field of view in degrees, in the
  panorama's cylinder frame: the rig levelled by `--tilt`/`--roll`, yaw 0 halfway
  between the cameras and right positive, pitch 0 the horizon and up positive. No roll:
  vertical lines stay vertical at pitch 0 (they converge when tilted, as in any
  camera). Plus an output size and a projection.
- **Rectilinear.** Output pixel (u, v) is the ray ((u − cx)/f, (v − cy)/f, 1) with
  f = (W/2)/tan(fov/2), turned by the pitch about x, then by the yaw about y. Its
  azimuth θ = atan2(X, Z) and h = Y/√(X² + Z²) give the panorama column
  (θ − θ0)·F and row (h − h0)·F.
- **Panini** (d = 1) for the overview: θ = yaw + 2·atan(x/2), h = y·(1 + cos(θ − yaw))/2
  for the normalized output position (x, y). The overview covers the panorama's whole
  azimuth across its width and its rows at the centre column, so the corners crop a
  little sky and foreground instead of showing black. Its pitch only shifts it.
- **Maps** are computed once per view in NumPy (float32: half the time of float64,
  precise to under a thousandth of a pixel) and applied to each frame with OpenCV's
  `remap` (bilinear, black outside the panorama). `view_to_panorama` and
  `panorama_to_view` map points both ways (detections, the pitch area, later camera
  paths and the action to follow); points behind the camera are flagged.
- **Points.** `box_to_view` maps a box by its corners and edge middles (None when part
  of it is behind the camera); `polygon_to_view` cuts a polygon's edges every 0.01 rad
  so they bend as in the picture, and clips it at a plane just in front of a
  rectilinear camera.
- **Clamping.** The field of view stays within 20° to 120° (Studio: 30° to 100°); yaw
  and pitch are clamped so that at most a tenth of the view's width and height lies
  outside the panorama on each side, in the centre row and column (the corners of a
  tilted view reach further).

Measured on the 4:3 training panorama (4892x1926) on the development laptop (one CPU
thread for the maps):

| | maps | remap |
|---|---|---|
| 1920x1080 rectilinear from the full panorama | 52 to 60 ms | 2 to 3 ms |
| 1920x584 overview from the full panorama | 3 ms | 2 ms |
| 1280x720 rectilinear from a 1280x504 preview | 18 ms | 1 ms |
| 1280x390 overview from a 1280x504 preview | 1 ms | 0.4 ms |

So Studio recomputes the maps only when the view changes and remaps every preview
frame. A rendered clip changes its view every frame, so it makes its maps per frame,
coarsely or on the GPU ("Rendering clips").

A view at pitch 0 shows a lot of sky; about −8° frames the pitch from a rig on a
mast, so Studio and `openpitch view` start there (`DEFAULT_PITCH`). Seen on the training: an 80° view at 1920x1080 is about as sharp as the
panorama (1515 px per radian there against 1144 in the view's centre), wider views
soften the edges.

### Camera paths
`openpitch.core.stitch.camerapath`; the record is `camera_path` of a clip
([schema.md](schema.md)).
- **Keyframes** of pts, yaw, pitch and fov (degrees, the frame above). Between them,
  yaw and pitch follow a monotone cubic (Fritsch-Carlson tangents, as in PCHIP): it
  passes through each keyframe, is smooth (C1) and never overshoots, so a camera that
  stops at a keyframe does not swing past it and back, and a run of keyframes in one
  direction pans one way only. The fov is interpolated the same way in
  log(tan(fov/2)), where a zoom by a steady factor looks steady. Before the first and
  after the last keyframe the camera holds still. Catmull-Rom was not used: it
  overshoots wherever the camera stops.
- **Layout.** A path records `layout`, a 12-character digest of the panorama layout it
  was made for (size, focal, edges and the cylinder's basis, rounded). A re-stitch that
  changes the layout (another levelling, geometry, size) makes the same angles look
  elsewhere; `fits` then says no, and Studio and the CLI warn but still play the path.
  A recode or proxy keeps the layout of its lineage, so the path fits it.
- **Editing** (`with_key`, `without_key`): a keyframe set within a tolerance (a frame)
  of an existing one replaces it at that keyframe's time; editing a followed path
  makes it `confirmed`, as adjusting any suggestion does (0005).

### Following the action
`openpitch.core.stitch.follow`, `openpitch follow`, Studio's Analysis > Follow the
action in the clip. Settings are a `FollowSpec`, whose digest is the path's
`generator.params`.
- **Target** per analyzed frame of a tracked analysis, in yaw and pitch (degrees,
  `panorama_to_angles`, the inverse of the view's centre ray): the chosen ball (a
  candidate with a track id from the ball selection, score at least 0.1, filled-in
  balls included: their score is the lower of the two detections around them); else, for
  2 s after the ball was last seen, the players within 15° of where it was (their
  centre weighted by score); else all players, only the tracked ones when the tracking
  had a pitch area (it leaves people outside it without an id). Ball candidates of an
  analysis without a ball selection are ignored. Frames with nobody keep the last
  target. Box centres are aimed at, players are `player`, `goalkeeper` and `person`
  (not referees).
- **Zoom** from the spread of those players: their yaw between the 10% and 90%
  quantiles times 1.4, clamped to 50° to 90° (50° when only one player is there).
- **Smoothing** on a 0.1 s grid: the targets binned to it, then a Gaussian-weighted
  mean (sigma 0.5 s, so about 1 s of targets counts), which also bridges gaps. Binning
  keeps a whole half linear in its length.
- **Dead zone**: the camera stays still while the smoothed target is in the middle 30%
  of half the view's width (and of half its height for the pitch), and otherwise moves
  just enough to keep it at that edge; the fov moves only by more than 6°. A 0.15 s
  Gaussian then rounds off the starts and stops.
- **Keyframes** every 0.5 s from the clip's In to its last frame, each clamped to the
  panorama for a 16:9 picture, stored as a suggested path (`Annotations.suggest_path`:
  a confirmed or hand-made path is kept).
- The job (`follow_clips`) returns the paths and the caller puts them in (`apply_paths`),
  so Studio, which holds the annotations open, stays the only writer.

Measured on synthetic tracks (22 players and a ball, development laptop): 90 µs per
analyzed frame for the targets and 25 ms for the path of 10 minutes, so a whole half
takes a few seconds besides reading its analysis file.

### Rendering clips
`openpitch.core.stitch.render`; Studio's Export clips and `openpitch clip --clip` use it
for clips with a camera path.
- **Range.** The same keyframe-snapped frames a stream copy would export
  ([0006](../decisions/0006-clip-markers-snap-to-keyframes.md)), so Studio's preview of
  the clip matches the file, although a render could cut anywhere.
- **Per frame**: the path's view at the frame's pts (clamped to the panorama like
  Studio's view), the panorama frame seen through it, encoded. 1920x1080 H.264 by
  default with the recode encoders (NVENC when it works here, quality "normal",
  keyframes every 5 s), BT.709 limited range; the panorama is decoded on the GPU when it
  can be. Encoding runs on the main thread, interleaved with the copied audio;
  decoding runs ahead on a thread of its own.
- **Maps per frame.** On a CUDA GPU (`TorchViews`): every pixel's ray, its panorama
  position and `grid_sample` on the GPU, then yuv420p there (the conversion the stitch
  uses). Else (`coarse_view_maps`): the maps at the centres of 8x8 blocks, with one
  block more on each side so nothing is extrapolated, scaled up with OpenCV's bilinear
  `resize`, and `remap`. They are off by at most 0.01 px against the full maps.
- **Lineage**: a `view` step ([video.md](video.md), "Provenance") with the picture size
  and the path. `find_layout` stops there, so a rendered clip is not a panorama.
- **Layout.** A path made for another layout still renders; the result says so (`fits`)
  and Studio and the CLI warn.

Measured on the 4892x1926 training panorama (90 frames/s, development laptop with an
RTX 3080 laptop GPU and 16 threads), 1920x1080 output:

| | maps per frame | render |
|---|---|---|
| GPU maps, NVDEC, NVENC | 0.9 ms | 68 frames/s |
| coarse maps, NVDEC, NVENC | 12 ms | 68 frames/s |
| coarse maps, software decode and x264 | 12 ms | 39 frames/s |
| full maps (for comparison) | 56 ms | |

With hardware decoding both map paths run at the same speed: decoding the large
panorama and converting it to RGB is what limits them. Without the GPU, a 30 s
highlight of this 90 frames/s footage takes about 70 s on the development laptop, and
longer on a coach's laptop.

## Open
- Whether audio sync works in a real match (wind, distance to the action, a whole half).
  So far it has only been measured on a training with the action near the cameras.
- The joined files keep the DJI header (FOV, stabilization) as a tag, but not the
  per-frame `CAM meta` data: automatic levelling from the IMU gravity vector (below)
  would read it from the parts, through the lineage.
- Automatic levelling: `--tilt`/`--roll` are by hand. Candidates: vertical lines
  (goal posts, floodlight masts, fence posts) made vertical, or the gravity vector of the
  DJI IMU in the `CAM meta` track ([video.md](video.md), "Footage facts").
- Setting the crop band (and the levelling) in Studio, like the pitch area.
- Passing an offset set by hand in Studio on to `openpitch stitch`: today the stitch
  always takes the audio sync (or a stitch file's), so a recording without common
  sound cannot be stitched yet.
- A seam that moves around people near the cameras, if the fixed one shows too much in
  matches (a doubled leg at 5 to 10 m on the training).
- Exposure that changes during a recording (automatic exposure): the gains are measured
  once per run.
- How much the bracket moves in wind. Both cameras sway together, so the panorama is
  corrected as one camera ([pipeline.md](pipeline.md), "Camera sway").
- 60 or 30 frames/s for the panorama: 30 fps would halve the warp and the encode, but
  not the decoding.
- Decoding to the GPU without a round trip through system memory, which is the
  bottleneck.

## Test recording
To check the steps above, a few minutes from the rig with stabilization off, manual
exposure and white balance, the same settings on both cameras, a clap at the start, and
people walking across the overlap at different distances from the camera.
