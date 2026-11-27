# Camera calibration

Camera calibration finds a camera's lens geometry: focal length, principal point,
distortion and field of view. It is a setup step, done once per camera and recording
mode. Not to be confused with *pitch* calibration, which maps image points to the pitch
(homography, see [pipeline.md](pipeline.md)); pitch calibration builds on it.

`openpitch.core.camera` implements it with OpenCV (the `cv` extra, imported lazily).

## Workflow
1. `openpitch camera board` makes a ChArUco board that fills a screen: a checkerboard with
   an ArUco marker in each white square, so every corner can be identified even when only
   part of the board is visible. That gives corners up to the image edges, where
   distortion is largest. The image is written as a PNG with its description (the
   `BoardSpec`) next to it as JSON, so calibration always detects exactly the board that
   was shown. `--size` is the screen's native resolution; `--screen-mm`, its physical
   size, is informational: focal length, distortion and field of view do not depend on
   it. The CLI does not detect screens: that needs a GUI toolkit, and the CLI never
   depends on one.
   Or `openpitch-studio --calibration-board` (needs the `studio` and `cv` extras): Studio
   finds the screen's physical resolution and size through Qt, shows the board
   full-screen at one board pixel per screen pixel whatever the desktop scaling, and
   writes the same two files (`--board-output`, default `charuco.png`). Esc or Q quits.
2. Show the PNG full-screen (a web browser with F11 works) and record 20-30 s in exactly
   the mode to calibrate. Keep the camera still and move the screen through the whole
   image, corners and edges included, tilted up to about 45 degrees, at about 0.7-1.2 m.
3. `openpitch camera calibrate VIDEO` detects the board in every 4th frame (decoding on the
   GPU when it can), and picks up to 60 frames that cover the image. It fits four models:
   - a pinhole with no distortion;
   - a pinhole with radial `k1 k2`;
   - a pinhole with OpenCV's `k1 k2 p1 p2 k3`;
   - OpenCV's fisheye model (`cv2.fisheye`: `theta_d = theta (1 + k1 theta^2 + k2
     theta^4 + k3 theta^6 + k4 theta^8)`), for wide FOV settings that are not
     rectilinear (Wide, Ultra Wide).

   It keeps the simplest model whose RMS is within 10% of the best (in that order,
   fisheye before the 5-term pinhole): extra terms fitted on noise only make the edges
   worse. A frame whose board the fisheye solver cannot place is dropped from that fit.
   The fisheye fit starts from a generic wide lens and from the `k1 k2` pinhole fit, and
   keeps the better one: from the generic start, a nearly rectilinear lens (Standard)
   fails. A model that cannot be fitted is listed with the reason (`unfitted`).
   It writes a camera profile: `<video>.camera.json` beside the clip. When the clip's
   folder is not writable (the camera's card mounted read-only), the profile goes to
   the user data directory instead (`cameras/<video>.camera.json`), with a warning
   before decoding (`warning: <folder> is not writable, writing to <path>`). `--output` writes it elsewhere; a folder that cannot be written is
   refused before decoding.

Planned: the whole workflow in Studio, which shows the board and calibrates while the
user moves the laptop in front of the camera.

## Camera profile
A JSON file (`CameraProfile`, `kind: "camera_profile"`, `version: 1`):
- `camera`: model, serial number and firmware, from the recording's metadata where it has
  any (DJI `CAM meta`).
- `mode`: resolution, frame rate, and the camera's FOV and stabilization settings where
  the metadata records them. A profile is valid for one mode only: another FOV setting,
  stabilization (which crops) or resolution needs its own profile.
- `intrinsics` (`fx`, `fy`, `cx`, `cy` in source pixels), `distortion_model` and
  `distortion` (OpenCV order: `k1 k2 p1 p2 k3` with zeros for unused terms, or `k1 k2 k3
  k4` for `fisheye`), `rms_px` (per point, for every model) and `fov` (horizontal,
  vertical and diagonal degrees after undistortion).
- `fits`: every model that was fitted, for comparison; `frames_used`, `corners_used` and
  `coverage` (8x6 image cells with detected corners).
- `board`, `source` (fingerprint and file name of the calibration video), `created_at`,
  `tool`.

`source` and `created_at` are missing from a shared profile, and `camera.serial` is
null; `shared` is true and `note` says what a reader should know, for example that
stabilization was on.

## Sharing and finding profiles
[0022](../decisions/0022-shared-camera-profiles.md); `openpitch.core.camera.share`.
- `openpitch camera share` writes a copy without the serial, the clip and the date. It
  is named `<model>-<width>x<height>-<fov>[-stab].camera.json` and warns where it falls
  short of the bar for shipping: RMS at most 1 px, at least 36 of 48 coverage cells, and
  a note when stabilization was on.
- Shipped profiles are package data in `openpitch/core/camera/profiles/`.
  tests/test_camera_share.py checks each one against the bar and its name.
- `find_profile(video, width, height)` reads the recording's DJI metadata (model, FOV
  setting, stabilization). It takes the first profile of the same model and mode and
  the same aspect ratio: the user's own in `cameras/` of the data directory, newest
  file first, then the shipped ones. Pitch calibration (`lens_for_video`) uses it after
  a panorama's layout. Stitching (`stitch.geometry.lens_for`) uses it when it is
  rectilinear (`none`), and refuses a distorted one. Without a profile, the built-in
  Standard lens (1515 px) and, for pitch calibration, a fitted lens remain.
- No profile is shipped yet: the board clips have to be recorded again
  ([guide/camera.md](../guide/camera.md), "Profiles to record again").

## Results
DJI Osmo Action 6, 4:3 4K at 59.94 fps, Standard (Dewarp) FOV, ChArUco board on a laptop
screen (2560x1600, 21.6 mm squares):

| | model | RMS | focal length | horizontal FOV | vertical | diagonal |
|---|---|---|---|---|---|---|
| stabilization off | none | 0.28-0.30 px | 1512-1517 px | 103.5° | 87.2° | 115.6° |
| stabilization on | none | 0.38-0.46 px | 1734-1800 px | 93.7-95.8° | 77-79° | 106-108° |

- Standard (Dewarp) is rectilinear: the camera removes the lens distortion, and
  distortion terms improve the fit by less than 0.03 px.
- With stabilization off, fits on disjoint halves of the frames agree within 0.3%. With
  stabilization on, they vary by up to 4% in focal length and about 16 px in principal
  point, although the camera stood still: stabilization changes its crop or rotation
  over time. Its geometry is therefore only approximately constant.
- Stabilization crops about 10° of horizontal FOV.
- Wide FOV settings (Wide, Ultra Wide) are not rectilinear; their profiles need the
  fisheye model. On a synthetic fisheye of 126° across, the fisheye fit recovers the
  focal length within 1% (tests/test_camera.py). Not yet measured on the camera. Pitch
  calibration fitted a fisheye to a match half's landmarks instead
  ([calibration.md](calibration.md)): 115° across, 139° corner to corner, with
  stabilization on. Undoing stabilization's crop (1.145x in Standard) gives about 154°,
  close to the 155° the camera quotes for Ultra Wide.

For the two-camera rig (two cameras side by side, angled outwards; see
[overview.md](overview.md)), cameras whose axes are β apart cover β + HFOV with
HFOV − β of overlap. For 180°, β is 76° with stabilization off (28° overlap, about 32% of
the image width at the edge) and 86° with it on (7°, about 11%). Stabilization off gives
an exact geometry and room for stitching; sway from wind could then be removed in
software, from the image or from the per-frame IMU orientation in the DJI metadata.
How the two recordings become one panorama is in [panorama.md](panorama.md).
