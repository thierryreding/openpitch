# Ideas

Ideas being explored, before anything is decided. An idea here is not a plan: one that
is taken up becomes a decision record (`docs/decisions/`), a design doc change or an
issue, and its entry here points there. Ideas that are dropped stay, with the reason.

Each entry: what it is, why it might help, what is known, open questions, and its
status (open, taken up, dropped).

## The two-camera stitch and the lenses' offset

**What:** fit the rotation between the rig's two cameras together with the offset
between their lenses, instead of assuming both lenses sit at one point.

**Why:** on a rig with the lenses a hand's width apart along the bar, feature matches
on the ground right below the mast (3 to 7 m away) see the offset as parallax. At night
almost all matches are there: the far side is too dark. A rotation-only fit then takes
up the parallax as a wrong roll of one camera about the seam direction. The seam still
looks clean, but the two halves drift apart vertically toward the sides, and the pitch
calibration cannot fit both halves: it lowers the camera and leaves about 10 px of
error.

**Known (one night match):**
- 3/4 of the stitch's matches lay 3 to 7 m from the mast; about 10 were farther than
  10 m.
- Treating the near matches as ground points and fitting the rotation with a lens
  offset: matches 3.05 px to 0.54 px median, an offset along the bar (13 cm at the
  calibrated height, about 15 cm at the real one), a roll change of about 2 degrees.
- The pitch calibration, with one half free to roll, asked for 1.4 degrees the same way
  and put the camera at the tripod's height (4.0 m instead of 3.55 m).

**Open:**
- To measure on the rig: the distance between the two lenses along the bar (the fit
  expects about 15 cm), the lenses' offset from their mounts' pivots, and the height of
  the lenses above the ground with the tripod fully extended.
- The near ground fixes only offset / height. Take the camera height (and perhaps the
  lens offset) from a rig profile, or fit them with the far matches?
- Fit from the matches alone (a plane-induced homography for the ground plus a rotation
  for far matches), so the stitch needs no pitch calibration?
- A rig profile: lens offset, camera height, the lenses' positions on their bodies.
- Re-stitch existing matches, or correct the calibration only?

- Correction: the map later showed standard markings. The calibration's preference for
  larger boxes (42 m, goal area 19 x 5 m) holds even with one half free to roll (6.0 px
  against 9.5 px with standard boxes), so it absorbs another error of the panorama's
  geometry, probably in elevation: at grazing angles a tenth of a degree moves near and
  far box corners by metres, like a wider box. Marking sizes fitted from video (0025)
  can do the same; a map measurement is the more reliable source.

**Status:** accepted as decision record 0037; to be built.

## A second rig: two views of every point

**What:** a second two-camera rig, so every part of the pitch is seen from two places
far apart. Within each rig the two cameras stay a panorama pair.

**Principle (from the discussion):** the baseline stays one rig, set up by one person:
that is the DIY system this project is for, and every analysis must work on it. Extra
footage is an optional tier for users (see "Tiered setup" below), and for development
extra cameras are also a measuring tool: recorded next to the normal rig at a
few matches, they give the ball's position in 3D wherever two views see it, and so
label the single rig's footage automatically (the ball where the rig misses it, and its
height), for training and evaluating the single-rig models. A few matches in varied
light may be enough; the extra cameras need not be the same model (old phones on light
stands, if steady and calibratable), and could be borrowed first.

**Why:** ball detection is limited by three things: occlusion, the ball's height (one
view cannot tell a high ball far away from a low ball near), and too few pixels on the
far side. Two views far apart help with all three.

**Notes from the first discussion:**
- Stereo *within* one rig cannot give height: its cameras point about 80 degrees apart
  (they share only the seam strip) and their baseline is about 15 cm. At 50 m a 15 cm
  baseline gives about 4.5 px of disparity, so 1 px is about 11 m of depth.
- Two rigs tens of meters apart do: rays from both cross at the ball, accurate to
  centimeters even where the ball is small in one view; detection, not precision, is
  the limit.
- Placement, farthest point of a rig's own area: one rig in the middle of a touchline
  (today), far corners at about 85 m; two corner rigs, each for its half, the far end
  of the halfway line at about 83 m (no gain on far-side pixels); one rig in the middle
  of each touchline, about 60 m, and each rig's far side is the other's near side.
  Opposite touchlines look best on paper; corners were the first idea. Practical:
  access to the far side, spectators, supervision of a second mast.
- Two panoramas from different places cannot be joined into one picture (a "360
  degree view"): the viewpoints differ by tens of meters. They can be joined on the
  pitch: one top-down view, one set of tracks.
- Fallback even without 3D: analyse each rig on its own and merge the tracks on the
  pitch, weighting each detection by how well that rig sees the spot (pixels per meter,
  occlusion).
- No dense 3D reconstruction needed: the pitch is a known plane (the calibration).
  Players stand on it; only the ball needs a second view (or physics, below).
- Time sync between rigs: audio sync is biased by sound travel (about 0.2 s over 70 m,
  depending on where the whistle is); a ball at 25 m/s moves 0.5 m per frame at 50 fps.
  Needs visual events seen by both (kicks, bounces) or several sounds at known places.
  The frames are also up to half a frame apart: interpolate along tracks.

**Layouts compared** (100 x 66 m pitch, masts 3 m behind the lines; distances to the
worst spot on the pitch):

| layout | nearest view | second view | two views within 75 m |
|---|---|---|---|
| one rig, middle of the near touchline (today) | 85 m | none | 0% |
| two rigs, middle of both touchlines | 62 m | 85 m | 92% |
| today's rig + one camera at each far corner | 56 m | 87 m | 91% |
| four single cameras, one per corner | 64 m | 75 m | 100% |

- Four corners: each camera's 103 degree view takes in the whole pitch, so every point
  is seen four times, from clearly different directions; the gain is the second view,
  not the nearest (the centre stays about 60 m from every camera). No stitch: each
  camera is a plain rectilinear lens with its own pitch calibration, so the rig's
  parallax and roll problem goes away. Costs: no single panorama for coaches (needs a
  best-view cut or a top-down view), four tripods and power supplies, masts clear of
  corner-kick run-ups and spectators, sync over up to about 120 m (about 0.35 s of
  sound travel).
- The hybrid keeps today's rig and its panorama for coaches and adds two single cameras
  at the far corners: the best nearest view (56 m) and the far side covered.

**With more than one extra mast** (two views within 75 m whose lines of sight cross at
30 to 150 degrees, a coarse measure):

| layout | nearest view | second view | two good views |
|---|---|---|---|
| baseline + far middle | 62 m | 85 m | 78% |
| baseline + both far corners | 56 m | 87 m | 54% |
| baseline + far middle + one far corner | 62 m | 85 m | 93% |
| baseline + behind both goals | 62 m | 85 m | 80% |
| baseline + far middle + behind both goals | 39 m | 62 m | 100% |

- One extra mast in the far middle is the cheapest step that tests fusion; the far
  middle plus one far corner is the best of the three-mast layouts tried. The two far
  corners alone do worse: their rays in midfield run nearly parallel. Behind the goals,
  the goal frames and nets block the view where shots happen.
- An extra source need not be a new camera: a tracking camera in a fixed (non-tracking)
  mode works if it holds still all match, has stabilization and digital zoom off, gets
  a lens profile, and covers enough: about 108 degrees across from the middle of the far
  touchline, about 90 degrees from a corner.

**What an extra camera needs** (in order): good low light with manual or locked
exposure (sensor size over megapixels; night matches are the hard case); two hours of
continuous recording on USB power without overheating; a constant frame rate and a time
reference; true 4K, stabilization off; about 100 to 110 degrees across for the far
middle, about 90 for a corner. A wide (fisheye) mode is fine for a single camera: the
pitch calibration takes fisheye profiles, only the stitch needs rectilinear frames;
the cost is fewer pixels per degree. Candidates: another action camera of the rig's
family (a large sensor helps at night, and its metadata is already read), phones for
daytime, not budget no-name 4K cameras (weak low light, uncertain resolution).

**Security (CCTV) cameras as extra sources:** built for fixed, weatherproof, long
recording at a constant frame rate; 4K models with large sensors (1/1.2") are made for
colour at night; on one network all cameras share a clock (NTP), which settles coarse
sync; wide fixed lenses (2.8 mm) have strong barrel distortion, fine with a profile.
Against them for a small fast ball: bitrates of about 8 to 16 Mbit/s (a dual-lens 180
degree model: at most 10 Mbit/s for 7680x2160), roughly a tenth of an action camera;
4K often at 20 to 30 fps (the ball moves 1 m per frame at 25 fps); temporal noise
reduction and slow night shutters smear or erase the ball (set noise reduction low, a
fixed shutter of 1/250 s or faster, infrared off); power and network on site (battery,
PoE switch, recording to microSD or a small recorder). Worth one test camera (at least
25 fps at its highest bitrate) before buying more.

**A tracking camera as an extra source:** its recordings are a framed crop (one looked
like 60 to 75 degrees across, with auto-zoom), not the whole pitch, and its overlays
(clock, logo) are burned into the picture. Fixed, at its widest, it could cover part of
the pitch (the far half from a corner). Its lens is to be measured with a board clip
(`openpitch camera calibrate`).

**Open:** where can a second mast stand on the pitches played on; cost; sync method;
how detections from two views are matched (the ball is one object; players need
identity across views).

**Status:** open; exploring.

## Tiered setup: match projects with extra footage

**What:** the two-camera panorama rig stays the baseline: it is how people get a
panorama recording of a match, and it may be enough for most coaches. Anyone with more
footage of the same match (another camera, a phone at a corner) can add it to a match
*project* with a little extra work, and the analysis uses it: the ball where the
panorama loses it (occlusion), 3D positions where two views see something, better
positions on the far side.

**Shape (first sketch):**
- A project per match: the baseline panorama plus any number of extra sources. Today
  everything belongs to one video (annotations, analyses, the data pack), so this is
  new and needs a decision record.
- The common frame is the pitch: each source gets its own pitch calibration (a single
  rectilinear camera is easier than a panorama) and a time offset to the baseline.
- Sync in two steps: coarse from sound (whistles, which are already detected, or a
  clap), where sound travel (up to about 0.35 s across a pitch) does not matter yet;
  then fine on the pitch, once both sources are calibrated and tracked: the offset (and
  drift) at which their players' pitch positions agree. Automatic, to a frame, and
  independent of how far apart the cameras are.
- Fusion: detections of all sources in pitch coordinates, each with an uncertainty
  from how well its source sees the spot (pixels per meter, occlusion); one set of
  tracks; the ball triangulated where two sources see it.
- Analysis runs on the fused tracks; the coaches' video stays the panorama.

**Limits to state:** fixed cameras first (a panning or handheld camera needs a
calibration per frame); phones often record at a variable frame rate; an extra camera
next to the rig adds little, one on the far side or at a corner adds most.

**Open:** what a project is on disk and in Studio; how much of this a coach can do
without the command line; whether extra sources need their own detection run (yes,
probably: GPU time per source).

**Status:** open; direction agreed (the panorama is the baseline, extra footage
optional).

## Fusing detections from several sources, shown in one view

**What:** detect in each source on its own (the panorama's two cameras, corner
cameras), fuse the observations in pitch coordinates (3D for the ball where two
sources see it or a flight fits), and draw the fused result into any view, the
panorama included.

**Shape (first sketch):**
- Each source: detections in its own pixels, its own calibration, a time offset.
- Players: feet onto the pitch; the ball: 3D where possible, else the pitch.
- Fusion, not one source winning per frame: each observation is weighted by how well
  its source sees the spot (pixels per meter, occlusion, detection confidence).
  Sources that agree are strong evidence; where they disagree, the better-placed source
  counts more. The ball selector, which already picks one ball from candidates over
  time, extends to candidates from several sources in pitch coordinates.
- Shown in the panorama by projecting through its calibration: a ball in the air lands
  on the right pixel, a ball hidden from the panorama is drawn where another source saw
  it; players get a box from their feet and a typical height. Studio could also show
  which source saw the ball, a corner view picture-in-picture, or a top-down view.
- Data model: today an analysis is pixels of one video. Fusion needs a source-neutral
  record (tracks on the pitch or in 3D, linked to the observations they came from);
  each view's overlay is computed from it. Touches the analysis schema and the data
  pack (0029): needs a decision record.

**The panorama's own two cameras are the easiest case:** detect on the original left
and right frames instead of the stitched panorama. No resampling (at each camera's
outer edges the original has more pixels per degree than the cylinder), no seam or
blending, two detections in the overlap as a check, and an exact mapping into the
panorama through the stitch rotation alone (no pitch calibration; exact but for the
lens offset, which matters only near the mast). Costs about 1.7 times the detection
time (two 4K 4:3 frames against one panorama).

**Depends on:** good calibrations (the stitch roll fix, the camera height) and sync.

**Status:** open; could start with the panorama's two cameras.

## Ball height from one view and physics

**What:** a ball in the air follows a parabola. With a calibrated camera, its ray in a
few frames plus gravity fixes its 3D flight (start, velocity). Near the camera, the
ball's size in pixels (22 cm) also gives its distance.

**Why:** it needs no new hardware and works on footage we have; with two rigs it still
helps (frames where one rig does not see the ball).

**Tried (night match, tracked ball, JSONL only):**
- Method: 1 s windows along the chosen ball; a ground model (ball on the pitch, constant
  acceleration) against a ballistic one (3D start and velocity, gravity), angular
  residuals in px; candidates grown while the ballistic fit holds; drag optional (it
  changes peaks by less than 0.1 m on these short flights).
- 53 confident flights (ballistic about 1.35 px against 4 to 76 px for the ground):
  peaks median 2.6 m (highest 6.1 m), launch speeds median 12 m/s (highest 23 m/s),
  51 of them in the near half. Of 80 ordinary rolling stretches as a control, 1 came
  out as a flight (a 1 m chip, possibly real).
- Independent check: where the ball passes within 30 m, its size in pixels gives a
  distance that agrees with the ballistic fit (median ratio 0.94, 97% within 25%); on
  the ground it would be 0.56 or less.
- Accuracy: clicking noise about 3 cm; calibration dominates, the camera height above
  all: about 0.2 to 0.4 m on the peak.
- Far half mostly ambiguous: a ground model with free acceleration imitates a lob by
  sliding in depth. A limit on a rolling ball's deceleration (about 0.5 to 2 m/s^2)
  would settle most of these.
- No ball above about 6 m can show up: the strict panorama's top is 4 degrees above the
  horizon, so a ball leaves the picture above about 5.4 m at 20 m and 6.8 m at 40 m.
  Tilting the rig further down (planned for coverage below the mast) would cut more;
  more sky (less tilt, a panorama with a higher top in the middle) keeps high balls.

**Needed for a command:** the stitch or calibration roll fix and a measured camera
height; splitting at kicks and bounces; a deceleration limit for the ground model; a
schema field for ball height or 3D position with its uncertainty; the pitch area as a
volume, so a ball above the pitch is not discarded. Needs a decision record.

**Status:** tried; works for low and medium balls in the near half.

## More and more varied footage

**What:** record more matches for training and evaluation, in different conditions.

**Why:** the far side is short of pixels, and a model trained on one day's footage did
not carry over to other light and lenses (a day-trained model fell from 75% to 54% on a
night match). Variety matters more than volume. A second rig doubles footage per match.

**Status:** ongoing.
