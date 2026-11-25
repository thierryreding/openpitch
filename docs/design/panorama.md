# Two-camera panorama

How a recording from the two-camera rig becomes one panorama video
([0012](../decisions/0012-two-camera-recordings-become-one-panorama.md)). Built so far:
the audio sync (step 2), measured on a training recording with two cameras. The other
numbers are estimates from the single-camera measurements in [camera.md](camera.md) and
[video.md](video.md).

## The rig
Two cameras of the same model side by side on a bracket, angled outwards, in a
rectilinear FOV with stabilization off: Standard (Dewarp) on the Osmo Action 6, 103.5°
wide, f about 1515 px at 3840x2880. With the axes 76° apart they cover 180° with 28° of
overlap ([camera.md](camera.md)). Exposure, ISO, shutter and white balance are set by
hand, the same on both cameras, so that the two pictures match at the seam.

## Steps of `openpitch stitch` (a job)
1. **Join segments.** Each camera splits a recording into 16 GiB files, which continue
   frame by frame ([video.md](video.md), "Multi-segment recordings"). The job reads
   them as one stream per camera, without writing a joined copy.
2. **Synchronize.** The two cameras start at different moments, and their clocks run at
   slightly different rates (a few tens of ppm: up to about two frames over a half at
   60 fps). Both microphones hear the same whistles, shouts and kicks from 10 cm apart,
   so the offset comes from cross-correlating the audio in windows spread over the half,
   and a straight-line fit through the offsets gives both the offset and the drift. A
   clap at the start helps but should not be needed. Studio gets a way to shift one
   camera by hand when the audio fails (wind, one microphone covered).
   The cameras are not genlocked: their frames are captured up to half a frame apart.
   The panorama uses, for every frame of the first camera, the nearest frame of the
   second.

   **Built: `openpitch sync LEFT RIGHT [--json]`** (`openpitch.core.stitch.sync`, a
   job). Both audio tracks are decoded to mono at 16 kHz. A coarse stage
   cross-correlates their log energy in 10 ms hops (slow changes over 1 s removed) over
   the lags within 10 s of the offset the files' own times suggest, or over every lag
   with at least 30 s of overlap without them or when the narrow search finds no sync.
   The estimate is the difference of the modification times minus the durations (the
   cameras write a file when the recording stops), when it agrees within 3 s with the
   creation times (whole seconds); else the creation times, since some copies reset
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
4. **Project.** Both images are warped onto a cylinder around the vertical axis:
   vertical lines (players, goal posts) stay vertical, and 180° fit in one image. At the
   cameras' own angular resolution, 180° are about 4800 px wide.
5. **Crop.** The pitch fills a horizontal band; the sky above and the foreground below
   are cut. The band is set once per setup (in Studio, like the pitch area) and gives a
   panorama of about 4800x1600 to 4800x2000 px.
6. **Blend.** Across the overlap a narrow, feathered seam, placed where it cuts the
   fewest people. A seam that moves around people is left for later, if a fixed one
   shows too much.
7. **Encode.** HEVC (H.264 stops at 4096 px wide), with NVENC when it works, keyframes
   as for other recodes, the audio of the first camera, and the provenance tag with the
   `stitch` step (0012). Then a proxy, like for any video.

## Speed (estimate)
The stitch decodes two 4K60 10-bit HEVC streams. NVDEC decoded one of them at about
82 frames/s on the development laptop (video.md), and two share that decoder, so a
60 fps panorama would take roughly 1.5 times the length of the half there, warping on the
GPU. A 30 fps panorama halves the encode but not the decode.

## Studio, sharing and analysis
- Studio opens the panorama like any other video ([studio.md](studio.md)). Its proxy
  makes it play on laptops. Clips are marked and exported from it by stream copy.
- Sharing: 4800 px wide HEVC may be too large for some phones and tablets to decode in
  hardware (issue 08). `openpitch recode` can scale it down for sharing (for example to
  3840 px wide).
- Analysis: the panorama behaves like one fixed camera, so the pitch area works.
  Players on the far side are small in a 4800 px wide image, so tiled detection is
  likely needed there. Later, with pitch calibration, detection may run on each camera
  at full resolution and merge in pitch coordinates (0012).

## Open
- Whether audio sync works in a real match (wind, distance to the action, a whole half).
  So far it has only been measured on a training with the action near the cameras.
- Where the sync result is stored: `openpitch sync` writes nothing; the stitch job will
  keep it with the panorama's geometry and lineage. Sync across a camera's split files
  (step 1) is not done yet: one file of each camera is synchronized at a time.
- The by-hand shift in Studio for when the audio fails.
- How visible the seam is with players near the camera, and whether a fixed seam is
  good enough.
- How much the bracket moves in wind. Both cameras sway together, so the panorama is
  corrected as one camera ([pipeline.md](pipeline.md), "Camera sway").
- 60 or 30 frames/s for the panorama.

## Test recording
To check the steps above, a few minutes from the rig with stabilization off, manual
exposure and white balance, the same settings on both cameras, a clap at the start, and
people walking across the overlap at different distances from the camera.
