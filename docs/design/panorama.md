# Two-camera panorama (proposed)

How a recording from the two-camera rig becomes one panorama video
([0012](../decisions/0012-two-camera-recordings-become-one-panorama.md)). Nothing here
is built or measured yet: no recording from the rig exists so far. The numbers are
estimates from the single-camera measurements in [camera.md](camera.md) and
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
- Whether audio sync works in a real match (wind, distance to the action).
- How visible the seam is with players near the camera, and whether a fixed seam is
  good enough.
- How much the bracket moves in wind. Both cameras sway together, so the panorama is
  corrected as one camera ([pipeline.md](pipeline.md), "Camera sway").
- 60 or 30 frames/s for the panorama.

## Test recording
To check the steps above, a few minutes from the rig with stabilization off, manual
exposure and white balance, the same settings on both cameras, a clap at the start, and
people walking across the overlap at different distances from the camera.
