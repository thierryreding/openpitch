# Calibrating a camera's lens

A camera profile describes how a camera's lens maps the world onto the picture in one
recording mode: resolution, FOV setting and stabilization. Pitch calibration and
stitching use it to get the lens right. Without a profile, pitch calibration fits the
lens from the clicked landmarks instead, which works but is less certain towards the
edges of the picture.

OpenPitch finds a profile by itself, by the recording's camera model and mode (DJI
cameras record both). It looks first at your own profiles, then at the ones shipped with
OpenPitch ([decisions/0022](../decisions/0022-shared-camera-profiles.md)). You only need
your own when no shipped profile has your camera and mode, or to measure your own unit.
How it works inside is in [design/camera.md](../design/camera.md).

## Make the board
```sh
uv run openpitch-studio --calibration-board
```
Studio shows a ChArUco board full-screen, at one board pixel per screen pixel, and writes
`charuco.png` and `charuco.json`. Esc or Q quits. It needs the `studio` and `cv` extras.
`uv run openpitch camera board --size 2560x1600 --screen-mm 345x215` writes the same
files for a screen you show them on yourself (a browser in full screen, F11).

## Record the clip
The profile is only as good as the clip. What makes it good:
1. **The exact mode.** Use the resolution, frame rate, FOV setting (Standard, Wide,
   Ultra Wide...) and stabilization you film with. Every change of mode needs its own
   clip: 16:9 is another crop of the sensor than 4:3, and stabilization crops too.
2. **A still camera.** Put the camera on a tripod or a table and move the screen, not
   the camera.
3. **The whole picture.** Move the board into every part of the picture, the four
   corners and along all four edges above all. That is where the lens bends most, and
   what the profile has to know. Look at the camera's screen or the preview to check the
   board really reaches the edge, partly cut off is fine. The coverage map that
   `camera calibrate` prints shows the parts it reached: `#` covered, `.` not. Aim for
   all 48 cells; a profile to share needs at least 36.
4. **Tilted views.** Tilt the screen up to about 45 degrees, left, right, up and down,
   not only face-on. Tilt is what tells the focal length apart from the distance.
5. **Close enough.** Hold the screen at about 0.7 to 1.2 m, so that the board fills a
   good part of the picture. With a wide FOV (Ultra Wide) go closer, about 0.5 to
   0.8 m: the board looks small there, and it has to reach the corners.
6. **Sharp and slow.** Move slowly, so the board is not blurred, in good light, without
   reflections on the screen. Turn the screen's brightness up.
7. **20 to 30 seconds** is enough.

## Calibrate
```sh
uv run openpitch camera calibrate clip.mp4
```
It takes a minute or two for a 4K clip and prints every lens model it fitted. A `*`
marks the one it keeps: the simplest that fits as well as the others. Look at:
- the RMS of the kept model: well under 1 px (0.3 to 0.5 px is usual);
- the coverage map: few `.` cells, none in the corners;
- the field of view: plausible for the mode (the camera's specifications usually quote
  the diagonal, often with stabilization off).

The profile is written beside the clip (`clip.camera.json`). When the clip's folder is
read-only, for example the camera's card, it goes to `cameras/` in the user data
directory instead (`~/.local/share/openpitch/cameras/` on Linux), with a warning.
OpenPitch finds the profiles in that folder by themselves. Move a profile written beside
the clip there, or give it with `--profile` where a command takes one.

## Share a profile
```sh
uv run openpitch camera share clip.camera.json
```
It writes a copy without what identifies your camera: its serial number, the clip (whose
file name holds the date and time of the recording) and when the profile was made. The
file is named by the camera model and mode, for example
`djiosmoaction6-3840x2880-ultra_wide-stab.camera.json`. A warning says where the profile
falls short of what OpenPitch ships: an RMS over 1 px, fewer than 36 coverage cells, or
stabilization on without a note. To contribute it, add it to
`src/openpitch/core/camera/profiles/`.

## Profiles to record again
The profiles made so far are not good enough to ship yet:
- **Osmo Action 6, 4:3 4K, Standard (Dewarp), stabilization off** (the rig's mode). The
  board covered only 31 of 48 cells: the left and right edges are missing, and the
  top corners and parts of the bottom. Until then, the built-in value (1515 px) stays in use, which this
  profile confirmed (1513 px, no distortion).
- **Osmo Action 6, 4:3 4K, Ultra Wide, stabilization on** (the match camera's mode). It
  meets the bar (0.36 px, 38 cells), but the left edge and two right-hand corners are
  missing. A clip that reaches them would make it complete.
- Not recorded yet: 16:9 4K, and 8K if the camera has it.
