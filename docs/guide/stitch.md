# Stitching the two-camera rig

The two-camera rig records a half as two videos, one per camera. `openpitch stitch` turns
them into one panorama video that Studio opens like any other recording. This guide is
for users; how it works inside is in [design/panorama.md](../design/panorama.md).

## Before recording
- Both cameras in Standard (Dewarp) FOV with stabilization off: that is the one mode
  OpenPitch has a lens profile for. Other modes are refused (see `--focal` below).
- Exposure, ISO, shutter and white balance set by hand, the same on both cameras.
- The rig as level as you can get it. Tilting it down to see the near touchline works,
  but the panorama then needs `--tilt` (below).
- Both microphones uncovered: the cameras are synchronized by their sound.

## Install
The `cv` extra is needed; with an NVIDIA GPU the `gpu` extra makes it faster.

```sh
uv sync --extra cv              # or: uv sync --all-extras
```

## Check one frame first
A still is quick (tens of seconds) and shows whether the seam and the crop look right:

```sh
uv run openpitch stitch left/DJI_0001.MP4 right/DJI_0001.MP4 -o check.jpg --still 300 --scale 0.5
```

LEFT is the camera on the left (seen from behind the rig), RIGHT the other one; give
one file of each that cover the same time. `--still 300` is 300 s into the left file.
The command prints how far apart the cameras started, how far they are turned from each
other (about 80 degrees on the rig) and how well the overlap matched: a few hundred
matches with a median error of 1 to 2 px is good. Too few matches stop it with an
error; check that the files are in the right order and from the same moment.

Next to the image, `check.jpg.stitch.json` keeps what was found: the rig geometry, the
sync, the crop and the levelling. Reuse it with `--geometry` for every recording made
without touching the bracket; its tilt, roll and crop carry over unless given again.

## Make the panorama

```sh
uv run openpitch stitch left/DJI_0001.MP4 right/DJI_0001.MP4 -o half1.mp4 \
    --geometry check.jpg.stitch.json --scale 1
```

The output is HEVC in MP4 with the left camera's sound, about 4900 px wide at the
cameras' full resolution. On the development laptop (RTX 3080 laptop GPU) a 4:3 4K60
pair stitches at about 28 frames/s, a bit under half real time; without a GPU it is
much slower (software decoding managed 31 frames/s for one 4K camera there, so at
most about 15 for two). Ctrl+C stops it, and the same command continues where it
stopped (in 30 s steps). `--start` and `--duration` (seconds of the left file) make a
shorter piece, e.g. to check a minute first.

## Options
- `--scale 0.5`: half the size (quicker, smaller files).
- `--tilt D`: the rig looks down by D degrees. If the far touchline bends into an arch,
  try values from 5 to 40 on a still until it is straight. `--roll D` does the same for
  a rig that leans to the right (negative: to the left).
- `--top D` and `--bottom D`: the elevation of the top and bottom edge in degrees, e.g.
  `--top 15 --bottom -40`, to cut sky and foreground. Without them the panorama keeps the
  band both cameras cover. After `--tilt` the corners can go black; set them by hand.
- `--profile strict` (the default) or `normal`: strict makes the panorama one of a few
  sizes, 22:9 in whole 16x16 blocks (5632x2304, 4224x1728, 3520x1440, ...). It shows at
  least the crop: wide crops get more ground at the bottom, narrow ones more at the
  sides, and the scale changes by a few percent. Recodes to 1440, 1152 or 720 rows are
  then exactly 3520x1440, 2816x1152 or 1760x720. `normal` keeps the crop as given.
- `--feather D`: width of the seam in degrees (default 3). Wider hides exposure
  differences, narrower shows fewer doubled people near the cameras.
- `--geometry-model ground`: for a rig looking down, where most of what both cameras
  see is the ground a few metres below them. The geometry then includes the distance
  between the lenses (fitted from the pictures, no measuring needed); without it that
  parallax turns into a small wrong roll of one camera, which tilts the two halves of
  the panorama against each other toward the sides and spoils the pitch calibration.
  `--height M` (the cameras' height above the ground) turns the fitted offset into
  centimetres as a check: a few centimetres to about 20 is right for a rig. With
  `--geometry FILE` it fits again on the same frames and keeps that file's crop.
  Then carry the pitch area and calibration over with `openpitch carry`
  ([commands.md](commands.md), "Stitched again: keep the marks"). The default is still
  `rotation` (docs/decisions/0037).
- `--focal PX`: for cameras without a lens profile (the focal length in pixels at the
  recorded size). Only rectilinear (distortion-free) modes work.
- `--warp cv2`, `--encoder software`, `--no-hwdec`: avoid the GPU.

## What to expect
- The far side of the pitch and the background join without a visible seam.
- People and lines within a few metres of the cameras can look doubled or cut at the
  seam (the cameras are 10 cm apart, so near things are seen from slightly different
  places). The seam is in the middle of the picture, at about the halfway line.
- The two cameras do not take their pictures at exactly the same moment (up to half a
  frame apart), so a fast kick can tear slightly across the seam.
- A camera split into several files (every 16 GiB) is stitched one file pair at a time
  for now.

## Watch it
The whole panorama bends the near touchline into a V. Look at it through a virtual
camera instead: `openpitch view` writes stills of a normal view or of the whole width
([commands.md](commands.md), "Look at a panorama through a virtual camera").
