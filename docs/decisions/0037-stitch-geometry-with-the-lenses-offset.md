# 0037: The stitch geometry fits the lenses' offset, with the ground below the rig

- Status: accepted
- Date: 2026-12-20

## Context
The stitch measures the geometry between the rig's two cameras as a pure rotation `R`
(0012, docs/design/panorama.md, step 3): features matched in the overlap strips of a
few frame pairs, inliers by a homography (MAGSAC), then `R` by Kabsch on the bearings.
That assumes both lenses look from one point. The design already notes that they do
not (the cameras sit about 10 cm apart on the bracket), and that this matters only
within a few metres.

On a rig tilted down, a few metres is where most matches are. The overlap of the two
cameras is the ground right below the mast, and at night the far side is too dark to
match. On a night match on a 3.9 m tripod:
- three quarters of the stitch's 125 inliers lay 3 to 7 m from the mast (median
  4.5 m), about ten were farther than 10 m;
- the rotation fit left 3.05 px median error, against about 1.3 px on daytime
  recordings with far scenery in the overlap;
- the seam looked clean, but the pitch calibration (0019) could not fit both halves
  of the panorama: 12.6 px RMS (8.8 px after correcting the pitch markings), and it
  put the camera at 3.55 m instead of about 4.0 m;
- letting the right half of the panorama roll freely in the calibration took it to
  6.0 px, with the camera at 4.01 m and a roll of 1.4 degrees about the seam direction
  (the direction the cameras' overlap looks at);
- a refit of the stitch that treats the near matches as points on the ground and fits
  the rotation together with an offset between the lenses: 0.54 px median, an offset
  of 13 cm (about 15 cm at the real camera height) almost exactly along the bar, and a
  rotation that differs from the stitch's by a roll of 2.1 degrees about the seam
  direction, the same way the calibration asked for.

So the parallax of the near ground was taken up as a wrong roll of one camera. A roll
about the seam direction barely moves the matches, which sit around the seam, but tilts
the two halves of the panorama against each other toward the sides. It also tilts the
cylinder's axis, which is taken from `R` (step 4). Everything built on the panorama's
pixels inherits it: the pitch calibration, pitch positions, ball heights from physics
(docs/ideas.md), and later the mapping of per-camera detections into the panorama
(0017).

Options:
- **Only far matches.** Drop matches below some angle. At night there are too few left
  (about ten here), and a tilted rig sees little far scenery even by day.
- **Correct it in the calibration.** Give the panorama's calibration an extra rotation
  for one half. Fixes pitch positions but not the picture, and ties the calibration to
  a flaw of the stitch that each later tool would have to know about.
- **Fit the offset in the stitch.** Model what the near matches really are: points on
  the ground, seen from two lenses a known small distance apart.

## Decision
- The stitch geometry gains the offset between the lenses and the ground plane below
  the rig. A match is either far (it constrains `R` only) or on the ground, where the
  two bearings satisfy the plane-induced homography `R - t n^T / d`: `t` the right
  lens's position in the left camera's frame, `n` the ground's normal in that frame,
  `d` the left lens's height above the ground.
- Only `t / d` can be measured from the matches; `R`, the direction of `t` and `n` do
  not need the height. So the stitch needs no rig measurements: it fits `R` (3), `t / d`
  (3) and `n` (2) robustly, deciding per match whether it is far or on the ground (by
  which fits; matches above the horizon are far). A camera height, when given
  (`--height`, or a rig profile later), only turns `t / d` into centimetres for the
  report and as a check (a lens offset far from the bracket's spacing means a bad fit).
- The geometry model is a choice of the stitch, next to the profile (0035) and
  independent of it: `--geometry-model rotation` (today's fit) or `ground` (this one),
  with any profile. The default stays `rotation` until `ground` has been checked on
  daytime and night recordings; then a new record can make `ground` the default.
  `--geometry` reuse keeps the model of the file it reads.
- With too few ground matches (a level rig by day, far scenery in the overlap), the fit
  falls back to the rotation alone, as today, and says so. With too few far matches the
  ground alone still fixes `R` (a homography of a plane determines the rotation), with
  larger uncertainty; the stitch reports both counts and their errors.
- The panorama is still warped as a pure rotation, about the middle frame of the
  corrected `R` (step 4): right for everything beyond a few metres, which is the
  pitch. The near ground at the seam doubles as it does today. A warp that uses the
  ground plane for pixels below the horizon (which would also join feet at the seam)
  is a possible later step, not part of this decision.
- The geometry is stored as a relative pose of the right camera to the left one: the
  rotation and the offset (in metres when a height is known, always as `t / d`). That
  is the form any camera's pose relative to another takes, so a later record for match
  projects with more sources (docs/ideas.md: corner cameras, a far-side mast) can
  describe every camera alike, by lens, pose in pitch coordinates and time offset. A
  rig's left camera gets its pitch pose from the panorama's calibration (0019) and the
  right one from it through this relative pose; a corner camera from its own
  calibration. The ground plane fitted here is the pitch, so it can be checked against
  the calibration.
- `<output>.stitch.json` records the offset (as `t / d`, and in metres when a height
  was given), the ground normal, the counts and errors of far and ground matches, and
  which model was used (and the panorama's `stitch` provenance step names it). The
  geometry's version goes up; files without the new fields
  read as a pure rotation (offset zero), so existing stitch files and `--geometry`
  reuse keep working.
- A panorama stitched again with the new geometry is a new file (another layout and
  pixels). Annotations go across with `openpitch carry` (events, clips, teams). Pixel
  annotations (the pitch area, calibration points) can be carried too when both
  stitches have the same recordings and sync: through each panorama's geometry, a
  pixel becomes a ray in the left camera and a pixel again in the other panorama. This
  extends carry's rule that pixels are not carried between stitches; analyses are
  computed again.

## Consequences
- The panorama's halves line up away from the seam, and the pitch calibration of a
  panorama fits like one camera's again; heights, positions and ball heights get
  better at no cost to the user.
- The stitch stops treating the near ground as noise. That suits the recommended
  setup (rig on a mast, tilted down to see the near touchline), which is the one where
  the rotation-only fit was worst.
- Reusing a geometry (`--geometry`) across matches stays valid as long as the rig and
  its tilt stay the same; the ground normal belongs to the setup, like `R`.
- Existing panoramas keep their geometry until stitched again. Their calibrations,
  pitch areas and analyses refer to their pixels.
- One more fitted model to test: it must be checked on daytime recordings (where far
  matches dominate and the result should hardly change) and on night ones before it
  becomes the default. Until then both models stay available and can be compared on
  the same recording.
- The lens offset is also what a per-camera analysis (0017) needs to map detections
  near the mast between the cameras exactly.
- Extra sources are not stitched into the panorama picture: a camera tens of metres
  away sees another scene, not a continuation of it. They join through the pitch, with
  the same kind of pose; showing one in the panorama (a corner view picture-in-picture
  where the panorama loses the ball, a ball drawn where another camera saw it) is a
  projection through poses and calibrations, for that later record.
