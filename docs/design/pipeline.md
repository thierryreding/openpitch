# Extraction pipeline

## Stages (proposed)
A staged pipeline, so calibration can be redone cheaply:
1. Detect + track (GPU).
2. Calibrate/propagate homography (mostly CPU). Re-decodes the video and reads the overlay
   anchors.
3. Project to pitch coordinates. `pitch_xy` is derived and not stored
   ([0003](../decisions/0003-jsonl-analysis-file-principles.md)). It is recomputed on load
   from image-space foot points and the resolved homography, using vectorized NumPy:
   seconds for a full match at ~25 detections/frame at 11v11.

Image-space fields are primary. The usual workflow runs the extraction pipeline first,
with manual calibration as the fallback when results are bad. Manual calibration before
any model runs must also be possible.

Candidate pipeline: detection + tracking (YOLO + ByteTrack to start,
[0007](../decisions/0007-ultralytics-as-baseline-detector.md)), field keypoint/line
detection, homography to a pitch model.

## Detection (stage 1, first part)
`openpitch detect VIDEO` (`openpitch.core.detect`, a job) writes `frame` records with
detections to the analysis file ([schema.md](schema.md)), one line per frame as soon as
it is done; running it again continues an interrupted run. Studio draws them
([studio.md](studio.md)).
- Detector backends behind `make_detector(DetectorSpec)`: Ultralytics
  ([0007](../decisions/0007-ultralytics-as-baseline-detector.md)), or any
  `"module:factory"`. A backend takes images in the channel order it declares, and
  frames are decoded straight into it: flipping RGB to BGR copied every tile and cost
  more than the inference of a small model. `available_backends()` says which work here
  (Studio's capability check).
- Ultralytics specifics: weights go to `<cache>/models` (downloaded on first use), its
  usage analytics are switched off in the process, fp16 on CUDA. COCO classes map to
  `person` and `ball` (COCO cannot tell players, goalkeepers and referees apart).
- Decoding runs on its own thread, ahead of the detector, and the tiles of 4 frames go
  to the detector together.
- Defaults: `yolo26m.pt`, 1280 px network input, confidence 0.25 (0.05 for the ball,
  see "Ball"), every frame, tiles of 1280 px with 256 px overlap plus the whole frame.

## Tracking (stage 1, second part)
`openpitch track DETECTIONS` (`openpitch.core.track`, a job) links the detections of a
detection run into tracks and writes a new analysis file (`x.tracks.analysis.jsonl`,
since files are append-only) whose header names the tracker and the detection run.
- ByteTrack (Zhang et al., ECCV 2022) in NumPy: a constant-velocity Kalman filter per
  track, confident detections matched first, then low-score ones to the remaining
  tracks (keeps players through occlusions), new tracks confirmed after 2 frames, lost
  tracks kept 30 frames. Matching is an optimal assignment (Hungarian method in NumPy,
  no SciPy) on IoU of boxes enlarged by 30% (buffered IoU, after C-BIoU), which holds
  matches through jittery boxes better than greedy plain IoU. Unlike original
  ByteTrack, lost tracks also take part in the low-score round, and a lost track is
  compared by its last observed box as well as its prediction (after OC-SORT). On 100 s
  of real tiled detections before a kick-off (about 42 people on the pitch, many
  standing close together) these two cut the number of tracks from 494 to 349 and
  nearly doubled the median track length; keeping lost tracks 2 s instead of 0.5 s
  brought it to 220 tracks. The synthetic benchmark barely changed. These numbers come
  from the 155° Ultra Wide view, where distant players are small; the narrower lenses of
  the two-camera rig will show them larger.
  Frame gaps from a stride are part of the motion
  model. The ball is chosen separately ("Ball" below).
- CPU only, about 300 to 400 frames/s (synthetic benchmark below): it runs on a coach laptop from a detection file, and
  can be redone with other settings without detecting again. Studio prefers a tracked
  analysis over a detection run and colors boxes by track.
- On 10 s of real footage: the static Osmo view kept 21 of about 33 people in one track
  for at least 90% of the clip (50 tracks in all). On the Falcon, tracks break whenever
  the camera pans, since the motion model ignores camera motion: only 6 tracks covered
  90%. Camera-motion compensation (as in BoT-SORT) belongs with the PTZ homography work
  (phase 4). Tiled detection gives many short tracks from flickering distant people.

## Playing time
Recordings include warm-ups, the line-up before kick-off and half-time: crowded, slow
to detect and never what anyone wants to analyze. The user marks the playing time in
Studio as *periods* (annotations events of type `period`, [schema.md](schema.md)); the
footage itself stays whole, so analyses and labels of the original keep applying.
- `openpitch track` (`--periods auto`, the default) tracks and chooses the ball only
  inside periods. Frames outside are written unchanged, without track ids, so every
  analyzed frame stays in the file; the gap counts as lost time for the tracks. The
  periods are recorded in the header, so other periods track again.
- `openpitch eval` (`--periods auto`) scores only labeled frames inside periods, and
  Studio's review grid picks frames inside them.
- `openpitch detect --periods auto` decodes and detects only the playing time. It is
  off by default, so that the same command always continues a run already going: a run
  without periods keeps exactly the params it had.

## Whistles
`openpitch whistles VIDEO...` (`openpitch.core.events.whistles`) finds referee whistles
in the audio track and suggests the playing time: the first event suggestion of phase 5
([overview.md](overview.md)).
- Audio is resampled to 16 kHz mono and analyzed in 32 ms frames every 16 ms, each
  frequency whitened by its median over 20 s blocks (steady hums and the fall-off of
  noise towards high frequencies drop out). A frame's tonality is how far the strongest
  peak in 1.8 to 4.8 kHz (seven bins, for the warble of a pea whistle) stands above the
  band median. A whistle is a run of tonal frames (start at 16 dB, keep at 10 dB,
  dropouts up to 80 ms bridged, edges within 15 dB of its peak) of 0.12 to 4 s, with a
  pitch range under 700 Hz and not a harmonic of a stronger tone below the band (a
  horn). About 20 s for a 30-minute file on the development laptop.
- On a real youth match from a static camera by the near touchline, that also finds
  children's shouts and calls near the camera: harmonics of a voice fall into the band,
  and they are often louder than the referee across the pitch (clear whistles peaked at
  34 to 47 dB, shouts at up to 40). Neither a subharmonic test nor the second-strongest
  peak in the band (a voice's next harmonic) nor pitch steadiness alone separated them.
  What does is the referee: one whistle, so one pitch all match. The referee's pitch is
  estimated from the clear whistles (at least 0.6 s, steady, peak 25 dB), and steady
  whistles within 250 Hz of it count as the referee's. Spot checks of spectrograms:
  every candidate from 30 dB up was a whistle, while about two thirds of the weaker
  ones near the referee's pitch were still voices.
- Playing time: a half ends with a referee whistle of at least 1.5 s (half-time and
  full-time whistles are long; whistles in play are short) and starts with the first
  referee whistle after a break. Files are put on one timeline by their creation time:
  a camera's split files continue each other, a stop between recordings is a break. On
  that match (four files, 73 minutes) it found the half-time whistle, the full-time
  whistle and the second half's kick-off (within a few seconds of play resuming, seen
  in the video); the first half's start came about 2.5 minutes early, at whistles
  around the line-up, since that kick-off whistle was too weak to tell apart. Ends are
  reliable, starts need a look.
- Suggestions are printed, and `--apply` seeds them into each video's annotations as
  `period` suggestions (`source: "auto"`, `status: "suggested"`, the generator and a
  confidence; [0005](../decisions/0005-per-video-annotations-file.md)). Studio draws
  them hatched; a person confirms (C), adjusts or deletes each one. Running `--apply`
  again replaces only the suggestions nobody reviewed.
- Every run writes each video's **whistles file**, `<video file name>.whistles.jsonl`
  next to it, else in the user data directory (like the other per-video files,
  [0011](../decisions/0011-annotations-file-location.md); [schema.md](schema.md)):
  every whistle-like sound with its time, length, pitch, peak and whether it was taken
  for the referee's, with the detector settings and the referee pitch. It is bulk
  machine output, so it stays out of the annotations file (0005), and a new run
  replaces it. It is written always, not only with `--apply`: it is cheap and changes
  no decision of a person. Studio draws it on the timeline, so a reviewer can jump
  from whistle to whistle to find the real kick-off.
- In Studio, Analysis > Suggest playing time from whistles does the same as a job
  (`playing_time`): a dialog lists the files of the open video's camera in its folder
  (`footage.match_files`: same serial, else same folder), a joined file in place of its
  parts (by its lineage, [0015](../decisions/0015-split-recordings-are-joined-into-one-file.md)),
  sorted by start, the open video and the others of the same day ticked. The open
  video's suggestions are seeded through the annotations Studio holds, so they appear
  at once and no second writer works on that file; the other videos' are seeded by
  the job. On the match above (both halves joined, plus an 8 s clip between them) the
  list was right as offered, and the job took about 45 s for 72 minutes of 4K footage
  (43 GB, mostly reading the files). It found the same referee pitch (3650 Hz), both end whistles
  and the second-half kick-off; the first-half start was again early, at a weak
  whistle of the line-up, while the kick-off whistle (the loudest of the first ten
  minutes, 43 dB) was 6 W presses further on.
- Open: a learned whistle-versus-voice classifier (labels from these candidates), the
  kick-off from positions once the pitch is calibrated, and whistles marking stoppages
  as events.

## Pitch area
Detectors find everyone in the picture. The pitch area, a polygon in source pixels drawn
around the pitch in Studio, tells players from the people next to it
(`openpitch.core.pitch`). It is part of the video's view in the annotations file
([schema.md](schema.md)), since the user draws it and it belongs to the footage, not to
one analysis.
- A person is on the pitch if their foot point (bottom center of the box) is inside the
  polygon, or outside it by at most 0.1 box heights: a player on the touchline has
  their feet on the edge. The margin is small because the far side of the pitch is
  foreshortened: there a box height of image covers several meters of ground, and 0.3
  let in spectators standing behind the far line (synthetic benchmark below). Users draw
  the area a little outside the lines instead.
- Detection stays unfiltered (the raw machine output, reusable with another area).
  Tracking ignores people outside the area: they stay in the tracked file without a
  track id. `openpitch track` uses the area saved for the video unless `--area none`
  or another polygon is given, and records it in the header. Studio hides boxes off
  the pitch.
- On 10 s of the static Osmo view, a 7-point polygon drawn just outside the lines kept
  a median of 21 people per frame (18 to 24) of 33: all spectators along the near rail
  were out and all players in. Over the clip, 11 on-pitch people kept one track for at
  least 90% of it; without the area half of the long tracks were spectators standing
  still.
- Only for cameras that do not move. On a panning camera the pitch moves in the
  picture; there the area has to come from the pitch outline projected through the
  per-frame calibration (phase 4).
- Another recording of the same setup (the camera stopped and started again, e.g. a
  mast lowered at half-time to change batteries) takes the area over instead of having
  it drawn again (`openpitch.core.pitch.transfer`, `openpitch area copy FROM TO`, and in
  Studio): the two recordings' reference pictures are matched on the static background
  with the motion estimator, and the area is mapped through the homography between
  them. The area lies on the ground, and points of one plane map exactly through a
  homography between two views even if the camera moved a little. A match needs 60
  background points with a median error of at most 2.5 px per 1000 px of width, or it
  is refused unless forced; the view records where the area came from and how well the
  pictures matched (`area_from`).

## Camera sway (static cameras)
A camera on a tall mast sways in the wind: small, quick rotations about the mount. The
pitch area, the pitch calibration and the static spots of ball selection are all
defined in the picture, so sway shifts the picture under them. Redrawing or recomputing
any of them per frame is not the answer; measuring the sway is.
- The mast top moves a few centimetres while the pitch is tens of metres away, so sway
  is, to a very good approximation, a rotation of the camera: pictures are related by a
  homography (`openpitch.core.motion`).
- `openpitch motion VIDEO` (`openpitch.core.motion.run`, a job; OpenCV, the `cv` extra)
  writes the video's motion file ([schema.md](schema.md)): per analyzed frame (every
  2nd by default) the homography to the reference picture, the first frame's, on which
  the pitch area and calibration are drawn. It works on the preview proxy when there is
  one (the camera's LRF, 960 px wide), else on the original scaled to 960 px, with the
  people of the video's detection run masked out.
- Each frame is matched to the reference directly, not frame to frame, so errors do not
  add up over a match: SIFT features (ORB with `--method orb`), a ratio test, MAGSAC
  (1 px), a least-squares refit on the inliers. A fit keeping under a quarter of the matches, or moving the picture
  by more than a quarter of its width, is rejected as chance. A knock is just a larger
  homography as long as the reference still matches; when it no longer does (re-aimed,
  another scene), the frame becomes a new reference, related to the previous one
  through the last frame that matched if possible, else unrelated (the area has to be
  checked).
- Frames within a pixel of the reference store no homography. There is no smoothing
  over time: the estimate's noise (below) is far smaller than the sway, and a swing of
  about a hertz is real motion that smoothing would lag behind.
- Estimator, errors in 4K source pixels over a grid of points on the pitch, 960x720 work
  pictures, sway of 0.5 to 1 degree and a 1.5 degree knock:

  | background | method | median | 95th percentile | ms per frame |
  |---|---|---|---|---|
  | synthetic (grass texture, lines, boards, moving people) | ORB | 0.4-0.5 | 1.0-1.4 | 17 |
  | | SIFT | 0.4 | 1.6-1.7 | 36 |
  | real night footage (static wide view, LRF proxy, warped by known sway) | ORB | 0.7 | 3.3 | 17 |
  | | SIFT | 0.25 | 0.9-1.2 | 78 |

  On real footage SIFT is clearly more precise; more ORB features did not close the gap.
  On a minute of the same camera standing still on its tripod, SIFT kept the pitch band
  within 2.6 px (95th percentile of the worst point per frame 2.0, a median offset of
  0.8): the noise floor. ORB reached 11 px there.
  SIFT is the default: motion runs on the CPU while detection takes hours on the GPU, and
  a half (every 2nd frame of 60 fps) takes about 35 minutes (13 frames/s with decoding,
  next to a detection run). Direct pixel alignment (ECC)
  diverged whenever its start was not close to the answer and took 300 ms, so it was
  dropped.
- `openpitch track --motion auto` (the default) maps the detections into the reference
  picture before the pitch area test, tracking (the Kalman filter then sees the
  players' motion, not the camera's) and ball selection (static spots stay static);
  the detections written keep their source pixels.
- The same machinery, with larger motion and the pitch lines as the reference, is the
  camera-motion compensation the panning Falcon needs (phase 4); sway is its small case.
- An alternative source is the camera's own gyroscope, which the Osmo records in its
  files (stabilization tools read it): exact rotation at a high rate, independent of
  the picture, but camera-specific and in need of time and lens calibration. The image
  method works for any camera, so it came first.
- The two cameras of the rig sit on one bracket and sway together: the stitch geometry
  between them stays fixed, and the panorama as a whole is measured like one camera.
- What sway costs, on the synthetic benchmark (9v9, pitch area; "Synthetic benchmark"
  below): a sway of up to 0.5, 0.3 and 0.15 degrees (yaw, pitch, roll; 13 px at the
  centre of a 4K picture) raised id switches from 43 to 64 a minute and tracks per
  person from 1.2 to 2.2, and cut ball precision from 0.93 to 0.87 and recall from 0.55
  to 0.48 (leaves and lights no longer stay put). Up to a degree with a 1.5 degree knock
  half-way wrecked it: 431 switches a minute, ball precision 0.40. With the motion
  compensated, exact or with the estimator's errors measured on real footage (about
  half a pixel), all of it came back to the scores of a still camera.
- Studio: Analysis > Measure camera motion ([studio.md](studio.md)); the status bar
  then shows how far the worst pitch-area point moved.
- `openpitch motion VIDEO --summary` (`openpitch.core.motion.summary`) reads an
  existing motion file without measuring (`--json` for all of it); a measuring run
  ends with its short form. Over the pitch area's points (a 5x4 grid over the picture
  without one), each measured frame's homography moves the worst point by some pixels:
  their median, 95th and 99th percentile and maximum (and when), the same per 5
  minutes, the change of that displacement between consecutive measured frames (95th,
  99th, max; small against the displacement itself means slow drift, large means
  sway) and the largest move of a single point between them, the fit errors (median,
  95th), and the references (knocks, re-aims) with their times. Last come the jolts:
  the largest single-point moves between consecutive measured frames (`--jolts N`,
  default 5), each at least 3 s from a larger one, at their time in the video (pts
  times time base, so a run with `--start` shows the times of the video, not of the
  run).
- Measured on a real half (28 minutes, static wide view on a tripod on the ground, an
  autumn afternoon; SIFT on the LRF proxy, every 2nd frame; `openpitch motion
  --summary`): the camera did not sway, it drifted. The worst point of the pitch area
  moved a median 8.7 px from the first frame (95th percentile 14.4, 99th 16.9, at most
  19 px in the 4K picture, a quarter of an hour in), slowly over minutes (per 5
  minutes medians of 13, 8, 8.5, 6, 8 and 10 px); between analyzed frames that
  displacement changed by under 1.9 px in 95% of them (3.7 px in 99%). Fit errors were
  a median 0.9 px. That is more than the pitch area's margin for a far player (0.1 box
  heights, about 6 px), so the area and the static spots need the motion even on a
  tripod; tracking itself barely changed with it (1221 against 1224 tracks, the ball
  chosen in 77.8% of frames either way), since a drift that slow looks like no motion
  to the Kalman filter. The run took 58 minutes next to tracking and a detection run.
- Still to do: measuring sway on real windy footage from the mast; the gyroscope as a
  second source; the motion file is read whole when a video opens (fine for a half,
  about 9 MB).

## Ball
The detector keeps ball candidates down to a score of 0.05, and tracking picks the one
real ball among them (`openpitch.core.track.ball`).
- On 10 s of the static Osmo view (tiled detection, every second frame) there were 50
  ball candidates per frame. The ball itself scored 0.05 to 0.7, mostly below 0.25 on
  the far side, while leaves on the turf, the floodlights, a spare ball by the rail and
  a sign scored up to 0.5. So the score cannot tell them apart; behaviour over time can.
- Static spots: leaves and lights stay at one spot, even when detected only now and
  then. Candidates at a spot (0.7 ball sizes, on a grid) where candidates show up in at
  least 10% of the frames within 5 s either side are static: 80 to 95% of all
  candidates. The ball lies still too (before a free kick), so static candidates are not
  dropped: one may only continue a path that arrives within 2 ball sizes (the ball came
  to rest there), never start one, and earns less than a moving candidate, so that a
  leaf next to the path cannot pull it away from a moving ball.
- Static spots with trained weights (0027): those score far fewer leaves and lights,
  and the real ball is most of what shows up at a spot, so 10% took it for static
  wherever it slowed down. Detections by weights other than stock ones (`yolo…`,
  `rtdetr…`, by name) take 50%. Measured as right minus wrong chosen balls on labeled
  frames: on trained weights 46 to 69 and 27 to 50 (two cameras of one match, each
  scored with the weights trained on the other), on stock weights 25 to 26, 54 to 52
  and 130 to 113 (the second camera and an earlier match), so stock weights keep 10%.
- Pitch area: candidates outside are dropped, except above it by up to 10 ball sizes (a
  ball in the air shows above its ground point). This removes the spectators' heads and
  hats in front of the camera and the lights beyond the fence.
- Above the area: on a real 4K half (tiled, every 2nd frame, with a motion file) the
  chosen ball was above the area in 6417 of 41279 detected frames. 3535 of them were a
  lens flare in the dark sky, about 200 px above the far line: its box was 90 px (a
  ball there is 8 to 12 px), so 10 ball sizes of its own reached it, and it was static,
  so a path arriving within 2 of its sizes rested on it for minutes in all, while the
  ball was out of the picture. About 1500 more were bright spots on the fence behind a
  goal, 50 to 70 px (5 to 6 ball sizes) above the area: as high as a shot into the top
  corner, so no margin separates them, and found too seldom (2.5% of them) to be
  static. Neither size nor height tells them from a ball, but time does: the ball
  passes a spot in the air once, they keep coming back. So a candidate that is only in
  the area through the in-the-air allowance is dropped if candidates show up at its
  spot (the static-spot grid) in at least `air_hits` (3) other frames within
  `air_window` (30 s) either side, not counting the `air_skip` (1 s) around it, a slow
  ball's own frames (`openpitch track --air-hits`, 0 turns it off). On the pitch the
  test does not apply: a resting ball there is handled by the static spots.
- Result on that half: the chosen ball above the area in 406 frames instead of 6417,
  none on the flare and 35 near the fence spots; the rest is spread along the far
  line, where high balls go. Of its 234 labeled
  frames, 11 had the chosen ball on the flare or a fence spot; in 4 of them now none is
  chosen (right: no ball there), in the other 7 the path takes some other candidate on
  the pitch, since the ball was out of the picture. Chosen-ball precision 74% to 75%
  (detected 77% to 78%, filled in 21% either way), recall 88% either way, one new
  wrong frame elsewhere on the pitch, where the changed path took another candidate. Labels so far come from
  reviewing the chosen ball, so few of them lie above the area: real high balls there
  are kept by construction (they do not come back to a spot), not measured. On the
  synthetic 9v9 (3 seeds of 60 s) with 6 fence spots (`NoiseSpec.fence`) and the ball
  out of the picture for 10 s (`NoiseSpec.ball_gone`), precision rose from 0.87 to
  0.93 and recall from 0.78 to 0.79 (every 2nd frame: 0.84 to 0.92, 0.69 to 0.71),
  with 260 (95) chosen frames on the fence before and none after; the benchmark table
  below, without fence spots, did not change.
- Still open: while the ball is out of the picture the path takes whatever is left
  (a ring on a player's chest, a boot); a "no ball now" decision needs more than
  candidates above the area.
- Fixed spots: on a small field marked with white cones (4K, Standard FOV, tiled, every
  2nd frame, four games), the far-off check (`openpitch pitch far-ball`: the chosen ball
  more than 12 m from every tracked player) found the chosen ball resting for 5 to 25 s
  at the same few places in several games, moving less than 3 m. About 65 to 70 spots
  per camera had ball candidates in at least 90% of the playing minutes: the cones
  along the field's lines, a few of them the clicked field marks. The static-spot rule
  looks 5 s either side and lets a path that arrives next to a static spot rest there,
  which is right for a ball before a free kick and wrong for a cone the ball rolled
  past. A cone, unlike the ball, is there all day: so a spot (the static-spot grid, its
  cell and the 8 around it) with candidates in at least `fixed_share` (90%) of the
  playing time's minutes (`fixed_slice`, counted only from `fixed_min_slices`, 5, of
  them: a short clip cannot tell) is fixed, and so are the clicked cones (the field's
  marks and the calibration's points in meters, `cone_marks`). Candidates there are
  dropped before the path is chosen: a ball rolling over a cone is followed across it
  like across a missed frame, and filled in, but no path rests or starts there. The
  spots go into the tracked header (`ball_spots`: radius, slices, share, spots with
  their share, clicked points), which Studio draws (View > Show fixed ball spots). With
  a motion file the candidates, and so the spots, are in the reference picture, like
  the clicked points; Studio maps them like the pitch area.
- Result on those two cameras (playing time, about 65 minutes each; 56 and 66 spots
  found, 9 and 7 clicked cones): the long rests on cones are gone. Far-off frames fell
  from 7.2% to 6.0% (280 s to 178 s of far stretches) on one camera; on the other, 6.8%
  to 7.4% (256 s to 246 s), since the path now rests in the first game at another spot
  (a ball or cone there in that game only, not all day). Frames with a chosen ball fell
  by 14% and 8%: the rests on cones, and some ball rolling along a line of cones, which
  is dropped there. Labels will tell how much of that was the ball. Tracking took 8 and
  10 minutes.
- One path: dynamic programming over the frames picks at most one candidate per frame.
  Linking to a candidate a ball could have reached (up to 105 ball sizes per second,
  about 22 m/s, within 0.27 s or 8 analyzed frames, whichever is longer) earns a bonus, gaps cost per second, and starting a new
  segment costs more than an isolated false candidate earns. Segments shorter than 6
  detections are dropped. All in seconds and ball sizes, so it holds for any resolution
  and frame rate.
- Result on that clip: the ball was chosen in 178 of 300 frames, in one segment. Of 40
  chosen frames checked by eye, about 34 were the ball; the rest were bright yellow
  boots next to it and a light beyond the fence that a tighter pitch area excludes.
  Whole-frame detection lost the ball as soon as it was on the far side (it is about 4
  px at the network's resolution), so the ball needs tiled detection on this camera.
- Stored in the tracked analysis: the chosen candidates get a track id per segment, 1
  to n, ahead of the player ids; all other candidates stay without one.
- Gaps: on a real 4K60 half (tiled, every 2nd frame) the chosen ball covered 74% of the
  analyzed frames, but in about 5700 short runs (median 2 frames on, 2 off): 24% of all
  frames were gaps of at most 15 analyzed frames, nearly always with the same segment on
  both sides, and in only 1% of their frames was there any candidate within 20 px of
  the straight line between the two ends. The detector really misses the 8 to 12 px,
  blurred ball now and then; on screen it blinked, and following lost it. So tracking
  fills gaps of at most `fill_gap` (0.5 s by default, `openpitch track --fill-gap`, 0
  turns it off) between two chosen candidates of one segment, inside one playing time
  period, never across a segment or period boundary. The time is the ball's absence (the
  two ends less one frame interval), so 0.5 s fills up to 15 missed frames at 30
  analyzed frames per second. A segment already ends at a gap longer than the path
  links (0.27 s or 8 analyzed frames), so in practice that limit applies first. Every
  analyzed frame in the gap gets one more ball detection with the segment's id and
  `interpolated: true`: the centre moves linearly in time, in the reference picture when
  there is a motion file (both ends mapped there, interpolated, mapped back through the
  frame's own motion), else in the picture, and the box's width and height are
  interpolated too. Its score is the lower of its two ends: consumers with a score
  threshold (following) then treat it like its neighbours, and the flag tells the
  others it was not detected (evaluation scores the detector on real detections only,
  Studio draws it dashed).
- Result on that half: the chosen ball in 96.9% of the playing time instead of 74.3%,
  in 117 runs (one per segment) instead of about 5700, with 12540 frames filled. All
  gaps within a segment were 1 to 7 analyzed frames; the 80 gaps of 8 to 15 frames
  (805 frames) lay between two segments and stay unfilled. Tracking took the same time
  (about 250 s for 55500 frames). Its 125 labels, all from reviewing the chosen ball
  before filling, are at detected frames only, so the filled-in positions are not
  scored yet: a review now also shows filled-in balls.
- Not every gap is a straight line. On two cameras of a later day (stride 2, labels on
  both), filled-in balls were right in 7% and 24% of labeled frames. Split by the gap's
  ends: where they lay apart and no candidate was near the line, 29 of 32 fills over
  three labeled recordings were wrong, most with the label at one end (the ball was
  kicked during the gap); where they lay at one spot, the path itself rested on
  something that was not the ball (`openpitch eval` prints this split). So a gap frame
  now takes a candidate within `fill_snap` (2) ball sizes of the line as the ball (one
  the path left out for its low score, never at a fixed spot), and gets the position
  on the line only if the ball crossed the gap as it moved around it: the path's
  velocity into one end carries it to within `fill_still` (2) ball sizes of the other
  end, on both sides where the path has a frame beyond the end (a ball at rest passes;
  a kick does not). Else the frame stays without a ball. Chosen-ball precision went
  from 60% to 67% and from 54% to 65%, recall from 57% to 56% and 47% to 45%; filled-in
  frames from about 20000 to 8000 per camera.
- Static camera only: on a panning camera static spots move in the picture (camera-
  motion compensation, phase 4). A football-trained ball model would help on both.
- Detection files grow with the candidates: about 1.7 MB per 10 s tiled at 30
  frames/s, so about 300 MB per half.

## Evaluation on real footage
`openpitch eval ANALYSIS` scores an analysis against the labels of its video
([0013](../decisions/0013-labels-file-for-ground-truth.md), `openpitch.core.evaluate`).
Only frames that are analyzed and labeled as done count. For the ball: whether the
detector had the ball among its candidates at all (the most selection can find), and
the precision and recall of the chosen ball of a tracked analysis, with a ball counted
right within one ball size of the labeled one. Labels come from Studio. The detector is
scored on real detections only; the chosen ball as a whole and, apart, where it was
detected and where tracking filled it in (`interpolated`): a label at a filled-in frame
says whether the filled-in position was on the ball. The two recalls add up to the
whole. `--frames` lists the frames the chosen ball got wrong (`BallScores.errors`,
`FrameError`): kind (`elsewhere`, `no_ball`, `missed`), time from the first frame,
distance from the label, filled in or detected, and whether a candidate was on the
labeled ball, which tells a selection error from a detector miss.

## Comparing two analyses
`openpitch compare A B` (`openpitch.core.compare`) shows how two analyses of the same
video differ, without labels: another detector or tiling, another stride, tracking with
or without the camera motion. It refuses files of different videos (fingerprints) and
writes nothing; `--json` gives everything.
- Over the frames both analyzed: people per frame, on the pitch area (foot point
  inside the polygon, no margin) if the video has one, and the small ones there (under
  80 px tall, the far players a tiling change is about); ball candidates per frame.
- The chosen ball (ball detections with a track id, filled-in ones included; a run
  that was not tracked says so; filled-in balls are not candidates): frames where both chose one, in the same place (centres within 10 px) or not,
  and frames where only one did. A's chosen ball where B chose none or another is
  grouped into clusters by place and time (frames within 2 s and 60 px of the previous
  one), and the same for B: frames, span, median spot, the time and frame to look at in
  Studio, and whether it stayed still (90% of the frames within 10 px), which is how a
  leaf or a light taken for a resting ball looks. For each, whether the other run had
  a candidate at that spot: then the selection differed, not the detection.
- The run settings side by side, flattened (`tiles.size`), with a tracked run's
  detection settings lifted from `detections.params` so that a detection run and a
  tracked one line up key by key; settings only one run has are summed up by group.
- Analysis files of a half are about 300 MB: lines are parsed with the standard JSON
  parser into arrays instead of validated as records (validation took 37 s per file,
  plain parsing 3 s). A half against its tracked run takes about 11 s.
- On a real half (tiled detection, every 2nd frame), tracking with the camera motion
  against tracking without it: the ball was chosen in 77.8% of the frames either way,
  in the same place in 97.8% of the frames where both chose one. The rest were about
  240 short clusters a side (most of a second or two), and the other run always had a
  candidate there: selection, not detection, differed, mostly at a few still spots.

## Synthetic benchmark
Tracking and ball selection are measured on synthetic matches with exact ground truth
(`openpitch.core.sim`, `tools/benchmarks/synth_tracking.py`). Nothing is rendered:
players, a referee, spectators and the ball move in pitch coordinates, a camera model
projects them, and a noise model writes the detections a detector would report,
following the real footage above: box jitter of 4% of the height, 3% misses plus more
for small (under 60 px) and covered people, a ball found less often and scored lower
the smaller it is, and false ball candidates (leaves, two floodlights, a spare ball,
boots next to the ball, one-offs). The camera is the rig's panorama (cylindrical, the
Osmo's focal length, 180°) on a 6 m mast 5 m behind the near touchline; spectators stand
beyond both touchlines. It measures the algorithms, not the detector: detector quality
still needs real footage.

Scores averaged over 3 seeds of 60 s at 30 frames/s (MOTA and IDF1 over the players and
the referee; ball recall over frames with the ball in view, "of found" over frames where
the detector reported the true ball, "in play" without dead balls), after tuning:

| scenario | MOTA | IDF1 | id switches/min | tracks per person | spectator boxes | ball precision | ball recall | in play | of found | ball segments/min |
|---|---|---|---|---|---|---|---|---|---|---|
| 9v9, no pitch area | 0.38 | 0.71 | 43 | 1.6 | 57% | 0.93 | 0.55 | 0.54 | 0.95 | 1.7 |
| 9v9, pitch area | 0.91 | 0.90 | 43 | 1.2 | 3% | 0.93 | 0.55 | 0.54 | 0.95 | 1.7 |
| 9v9, pitch area, margin 0.3 (old default) | 0.81 | 0.86 | 43 | 1.2 | 14% | 0.93 | 0.55 | 0.54 | 0.95 | 1.7 |
| 9v9, pitch area, every 2nd frame | 0.91 | 0.87 | 36 | 1.3 | 3% | 0.93 | 0.56 | 0.56 | 0.93 | 2.7 |
| 9v9, no false ball candidates | 0.91 | 0.90 | 42 | 1.2 | 3% | 1.00 | 0.55 | 0.53 | 1.00 | 4.3 |
| 9v9, ball never dead | 0.91 | 0.87 | 47 | 1.2 | 3% | 0.95 | 0.56 | 0.56 | 0.98 | 3.3 |
| 11v11 (105x68 m, 8 m mast), pitch area | 0.79 | 0.83 | 44 | 1.2 | 4% | 0.86 | 0.33 | 0.36 | 0.83 | 9.3 |
| 9v9, swaying camera, not compensated | 0.89 | 0.84 | 64 | 2.2 | 5% | 0.87 | 0.48 | 0.53 | 0.82 | 3.7 |
| 9v9, swaying camera, exact motion | 0.91 | 0.89 | 43 | 1.2 | 3% | 0.94 | 0.56 | 0.55 | 0.95 | 1.3 |
| 9v9, swaying camera, estimated motion | 0.91 | 0.88 | 46 | 1.3 | 3% | 0.94 | 0.56 | 0.55 | 0.96 | 1.7 |
| 9v9, strong sway and a knock, not compensated | 0.85 | 0.49 | 431 | 6.4 | 6% | 0.40 | 0.26 | 0.29 | 0.45 | 1.3 |
| 9v9, strong sway and a knock, estimated motion | 0.91 | 0.90 | 43 | 1.2 | 4% | 0.94 | 0.56 | 0.55 | 0.96 | 2.0 |

The table was measured before gap filling ("Ball"); filling (0.5 s, the default) only
adds ball positions. Measured on its own (9v9, pitch area, 3 seeds of 60 s, without and
with filling), and with `NoiseSpec.ball_dropout` 0.3, an extra 30% chance per frame of
missing the ball whatever its size, like the motion blur on real footage:

| scenario | precision without | with | recall without | with |
|---|---|---|---|---|
| every frame | 0.93 | 0.93 | 0.56 | 0.91 |
| every 2nd frame | 0.93 | 0.92 | 0.56 | 0.88 |
| every frame, dropout 0.3 | 0.89 | 0.89 | 0.39 | 0.84 |
| every 2nd frame, dropout 0.3 | 0.85 | 0.84 | 0.36 | 0.69 |

The simulated ball moves smoothly between detections, so a straight line is close to
it; with a stride and dropouts more gaps are longer than a segment bridges.

Before tuning, 9v9 with the pitch area scored MOTA 0.81, IDF1 0.82, 49 id switches a
minute, ball recall 0.46 and 79% of the detected ball frames kept; every 2nd frame broke
the ball path into 13 segments a minute. What changed, each measured on its own:
- Pitch area margin 0.3 to 0.1 box heights. At the far side a box height covers several
  meters of ground, so 0.3 let in spectators standing 2 to 4 m behind the far line (14%
  of the tracked boxes, 3% with 0.1). An area drawn right on the lines loses almost no
  players at 0.1 (MOTA 0.94). A margin in meters needs pitch calibration.
- Ball gap limit 0.27 s or 8 analyzed frames, whichever is longer: every 2nd frame gives
  as few segments as every frame.
- A ball coming to rest is kept (static candidates may continue a path, never start
  one): 95% of the detected ball frames kept instead of 79%, recall 0.46 to 0.55.
- Tracks matched by an optimal assignment on buffered IoU instead of greedily on plain
  IoU: 40 id switches a minute instead of 49, IDF1 0.86 to 0.90. The matching
  thresholds, the lost-track buffer and heavier Kalman measurement noise changed little
  or made it worse.
- Lost tracks matchable by weak detections and by their last observed box, and kept 2 s
  instead of 30 frames (0.5 s at 60 fps): little change here, where occlusions are
  short (1.2 tracks per person instead of 1.3), but on real footage with people
  standing close together 494 tracks in 100 s became 220 (see "Tracking").

Still open:
- Identity: about 43 switches a minute for 19 people (9 with perfect boxes before the change,
  3 after). Box jitter causes most of them; without appearance (shirt colours, team
  assignment) a tracker cannot do much better on crowded, jittery boxes.
- Ball: the remaining errors are boots and leaves next to the ball (precision 1.00
  without false candidates); recall is bounded by the detector (the ball is reported in
  about 57% of the frames). 11v11 is harder: a smaller, more distant ball.
- Speed: optimal matching halves tracking speed, to about 400 frames/s for the players
  and 320 with the ball on the development laptop: a half at 30 frames/s in about 3
  minutes.

## Resolution
Detector input is far smaller than 4K, so distant players can shrink below what the
detector finds. Tiled (sliced) inference cuts the frame into overlapping tiles that the
detector sees at full resolution, plus the whole frame scaled down for large objects.
Detections touching an inner tile edge are dropped (the neighbouring tile holds the
whole object), then per-class NMS by IoU or intersection over the smaller box removes
duplicates and fragments (`openpitch.core.detect.tiling`).

Tiles are needed only where people are small. With a pitch area (`TileSpec.area`,
`--tile-area auto`, and in Studio whenever an area is drawn), tiles cover only the far
part of it: from its far edge, enlarged by the overlap for the heads of players on the
far line, down to `area_depth` (0.5) of its height plus the overlap, and tiles that do
not touch the area are left out; the near part is the whole-frame pass's. On the static
wide view, players in the far 40% of the pitch were a median 58 to 74 px tall (20 to 25
px at the network's 1280 px input), from there on 140 to 370 px; the ball, about a
seventh of a player's height, needs tiles somewhat further. With the area drawn there,
this gives one row of 4 tiles instead of 12, so 5 network runs per frame instead of 13.
Measured on a minute of play (stride 2, 1798 frames, yolo26m, RTX 3080 laptop):

| tiles | frames/s | people on the pitch per frame | of them under 80 px | ball candidates per frame | frames with a chosen ball |
|---|---|---|---|---|---|
| whole frame (12 + 1) | 2.7 | 22.2 | 14.5 | 45.0 | 76% |
| far part of the area (4 + 1) | 6.9 | 22.2 | 14.6 | 44.9 | 67% |

2.5 times faster, and the detections are the same. The chosen ball agreed in place
in 901 frames; of the 270 frames where only the whole-frame run chose one, 180 were a
leaf lying still on the turf for 47 s that it had taken for a resting ball, and in 197
of the 270 the far-tiled run had a candidate at the same spot (ball selection decided
otherwise, not detection). How the remaining differences split into right and wrong
needs labels.

Measured on the RTX 3080 laptop, 10-30 s of real footage, COCO weights:

| footage | setting | frames/s | people per frame (median) | 5th percentile height |
|---|---|---|---|---|
| Falcon 4K30 (PTZ, tracking play) | whole frame, yolo26m | 41 | 20.5 | 69 px |
| | tiled (8 + 1), yolo26m | 4.5 | 28 | 42 px |
| | tiled, yolo26s | 8.5 | 27.5 | |
| | tiled, yolo26n | 13 | 27 | |
| Osmo 4:3 4K, Ultra Wide (static, whole pitch) | whole frame, yolo26m | 21 (stride 2) | 33 | 45 px |
| | tiled (12 + 1), yolo26m | 3.1 | 34 | 43 px |
| | tiled, yolo26s | 5.8 | 33 | |

Findings:
- On the Falcon, tiling's extra detections are mostly people off the pitch (spectators
  behind the far fence, people on the touchline); players were found either way. On the
  Osmo it adds a few of the most distant players (about 5%) at a quarter of the speed.
  So whole-frame detection is a reasonable first pass for both cameras, and tiling an
  option for 11v11 and distant views.
- Both find spectators, coaches and parents. A pitch area (above) keeps only the
  people on the pitch.
- COCO `sports ball` alone is not a usable ball detector here: it fires on leaves on the
  turf and on lens flares around floodlights, as well as on the ball. Choosing the ball
  over time ("Ball" below) makes it usable on a static camera.
- GPU inference is about 20 ms per 1280 px image for yolo26m in fp16. Before frames
  were decoded in the detector's channel order, a third of the time went into copying
  tiles.
- NVDEC next to PyTorch: ffmpeg must not use the GPU's primary CUDA context, which
  PyTorch activates with other flags; decoding then fell back to software silently
  (`core.capabilities.hw_accel` gives ffmpeg a context of its own). Detections are the
  same either way; on this 16-core laptop the speed barely changed (inference bound).

## Views and twin mode
A *view* is a source video + crop rectangle + pitch model (e.g. a half pitch). Analysis
runs per view, so twin mode gives two analysis files referencing the same video. Studio
and a CLI can both define crop rects. Physical split clips can still be produced later via
export, which for a crop means a re-encode.

## Calibration and homography
- Manual calibration is always available as an option (the user clicks known pitch points
  in Studio). Auto-detection is the ideal path, and manual is the fallback when it fails.
  For static cameras it is built: a camera pose fitted to clicked landmarks, stored
  with the view in the annotations file
  ([calibration.md](calibration.md), [0019](../decisions/0019-pitch-calibration-from-clicked-landmarks.md),
  proposed, which moves it out of the overlay of
  [0004](../decisions/0004-overlay-file-for-user-corrections.md)).
- Pitch/field model interface (proposed): soccer pitch, American football field with yard
  lines and hash marks, so homography and visualization are sport-agnostic. Metric
  internally. Yards are display-only.
- Static tactical camera (proposed first target): one homography per recording, plus an
  occasional refresh/drift check. Much easier than the auto-tracking camera, and a good
  start for learning.
- Pan/tilt/zoom camera (Falcon, proposed): a camera that rotates and zooms about a roughly
  fixed center relates frames by a homography. Calibrate on keyframes (manual or auto)
  and propagate: H(t -> pitch) = H(t -> keyframe) * H(keyframe -> pitch). Get the
  frame-to-frame H from feature matching or optical flow on the static background, masking
  out detected players. Correct drift by re-anchoring to keyframes and/or field-line
  detection. The user can add manual keyframes where propagation fails. Each frame record
  carries its own homography. Deep point trackers (CoTracker, TAPIR) are a heavier
  alternative to evaluate.
- Lens distortion affects homography. The header `source.lens` records the profile.

## Team assignment
Proposed in [0020](../decisions/0020-team-assignment-from-shirt-colours.md); built as a
prototype (`openpitch.core.teams`, `openpitch teams`). Who a tracked person is: a player,
the goalkeeper or a substitute of team 0 or 1, a referee, or other (coaches,
spectators); substitutes since
[0030](../decisions/0030-substitutes-carried-marks-and-colours-per-game.md).

**Colour samples** (`teams sample`, `openpitch.core.teams.sample`), machine output in
`<video>.colors.jsonl` ([schema.md](schema.md)):
- Only keyframes of the playing time are decoded, at most one per second (`--every`):
  seeking to a keyframe decodes nothing else. A keyframe the detection run did not
  analyze (a stride that misses it) is replaced by the next analyzed frame of its GOP.
- Every person detection of a sampled frame at least 24 px tall, and whose shirt is not
  more than a quarter covered by someone in front (a box ending lower in the picture),
  gets a sample.
- The shirt is the upper body below the head and inside the arms: from 17% to 50% of
  the box's height, the middle half of its width. The grass is the median colour of two
  strips beside the lower half of the box; shirt pixels within 14 (CIELAB delta E) of
  it are dropped, and a sample keeps what is left if that is at least a quarter.
- What is left becomes three dominant colours in CIELAB (k-means from lightness
  quantiles; colours under 8% dropped), with their weights: a striped kit gives two.
- Samples belong to detections (frame, index, box), so tracking again reuses them.

**Assignment** (`openpitch.core.teams.assign`), derived on load, never stored:
- A sample's colours become a vector: a soft histogram over a CIELAB grid (6 lightness x
  7 x 7 chroma cells, Gaussian spread), square-rooted so that Euclidean distance is the
  Hellinger distance. A track's vector is the mean of its samples'.
- Marks (person input in the annotations, below) are found on the analysis by their box
  at the nearest analyzed frame (IoU above 0.3). A marked class's prototype is the mean
  of its marked tracks' samples within 20 s of the marks.
- Teams without marks: a weighted k-means of the tracks with at least 3 samples (weight:
  the sample count, up to 30), started from the densest track and then the densest track
  far from the prototypes there are; marks stay in their class's prototype with the
  weight of a long track. Tracks further from their prototype than the members' median
  distance plus 3 robust standard deviations are outliers. Without marks, the larger
  cluster is team 0; goalkeepers and referees come out as other until marked.
- Every sample votes for its nearest class, or other when it is an outlier by the same
  rule on the samples' distances. Votes along a track are smoothed (majority of 5), and
  a run of another class shorter than 4 samples is merged into its neighbour; longer
  runs split the track into segments (identity switches), with the boundary halfway
  between samples. A segment's confidence is its majority's share of its votes, lower
  for fewer than 3 samples.
- A class's colour (drawn for boxes and in the pitch view until a team is given one)
  is the median, per CIELAB channel, of its members' samples' main colours. The
  densest colour of all their colours, as first built, drew a light green kit washed out
  by the sun as near white (its palest shades and the collars bunch up), next to a white
  kit drawn white.
- Substitutes (0030), on a calibrated pitch: the model projects every track's box
  bottoms once (`TeamModel.ground`, through the motion and the calibration, onto the
  field when there is one; 1 s for 1.7 million boxes of four small-sided games,
  with a still camera). A segment sorted
  into a team's players whose feet are more than `sub_margin` (1 m) off the playing area
  in at least `sub_share` (80%) of its frames becomes that team's substitute (source
  `position`). A substitute's mark corrects its segment but is no seed: its samples are
  the team's kit, so it has no prototype. On a recording of four small-sided games, 116
  segments (75 tracks) came out as substitutes.
- Carried marks (0030): a goalkeeper's or referee's marked segment passes its class on,
  with source `carried` (confidence 0.75): to the next segment of its own track (the
  colours changed along it: fog or shade, more often than an identity switch), and from
  a track's end to the track starting within `carry_gap` (2 s) and `carry_reach` (3 m,
  or 2 box heights without a calibration) of where it ended, nearest first, within one
  playing time. Chains go on until a mark, and skip a segment while another marked
  segment holds the class. The limits keep a carried segment like a mark, except
  against a mark. On that recording, 13 goalkeeper and referee marks carried into 10
  more segments, up to 341 s long.
- Goalkeepers by position (0031), on a calibrated pitch: per playing time, the end each
  team defends comes from its marked or carried goalkeepers (the median of their feet
  along the length), else from the kick-off (the teams' players' median positions in
  the first `kickoff_window`, 10 s, at least `kickoff_gap`, 5 m, apart). A colour or
  unsampled segment (not a referee or substitute) of at least `keeper_min` (20 s) whose
  feet are in one end's goal zone in at least `keeper_share` (70%) of its frames
  becomes the goalkeeper of the team defending that end (source `position`, confidence
  its share). The zone: `keeper_depth` (20%) of the length in from the goal line,
  `sub_margin` (1 m) behind it, the middle `keeper_width` (60%) of the width. Per team,
  claims are taken highest share first, never where a marked or carried goalkeeper of
  that team or an earlier claim holds the place (beyond the 1 s tolerance); the part
  that overlaps keeps its colour class. In the limits a position ranks below a carried
  class and above colours, so a goalkeeper by colour alone gives way to it. Measured on
  one camera of four small-sided games (47 x 40 m field) before it was built: 8 of 10
  marked goalkeeper segments were in the zone 70% of the time or more (median 83%),
  65 of 730 player segments (median 8%), some of them unmarked goalkeepers.
- A mark sets its segment's class (source `manual`, confidence 1); two marks of
  different classes on one segment split it halfway between them.
- Limits: at most one referee and one goalkeeper per team at once (`AssignSpec`;
  `--referees 3` with assistant referees). For each such class, its segments are taken
  strongest first: marks, then by how much nearer their mean colour is to the class
  than to the next one (times the sample share, up to 3 samples). A segment that
  overlaps the kept ones beyond the limit for more than 1 s gets its nearest class
  without a limit (a team's player, or other) for the overlap. Each overlap is a
  `Conflict` (class, frames, the track that kept it, the one that gave way, what it
  got). Conflicts within 5 s are one moment (`conflict_moments`), a place worth a mark:
  `teams check`, Studio's Shift+T. On the night half above, with 8 marks all on one
  frame, 5% of the sampled frames had two referees and 8% two goalkeepers of one team.
  The limits left none, from 59 conflicts in 44 moments (347 s of segments that gave
  way).
- `TeamModel` keeps the embedded samples, so a new mark is assigned again quickly.

**Marks and team names** live in the annotations file ([schema.md](schema.md)):
`teams mark`, `teams unmark`, `teams name`, and Studio.

On a real night match half (4K HEVC at 60 frames/s, one camera on the side, two clearly
different kits under yellowish floodlights: one white with dark stripes, one dark;
990 tracks, 1.23 million tracked detections):
- Sampling decoded 1851 keyframes in 374 s on the development laptop's CPU (0.2 s each,
  decoding included), 59181 samples; the colour file is 8.3 MB (the tracked analysis is
  330 MB). Building the model takes 7 s (reading the tracked analysis 5 s); an
  assignment 0.3 s.
- 893 tracks (99.9% of tracked detections) have samples. Without marks the two clusters
  were the two kits: spot-checked on crops of 31 random players (tracks of 10 s or
  more, a random sampled frame each), 28 were right (90%); per sample, 25 of 30 votes.
  The errors: a light kit under the yellow light that shows its dark stripes, blur, and
  an identity switch close to the end of a track (absorbed by the smoothing).
- With five marks (one player of each team, each goalkeeper, the referee) the players
  stayed at 28 of 31. The referee's class held the referee in 12 of 13 spot-checked
  crops (the other: a light shirt under the yellow light), the goalkeepers' classes
  their goalkeepers in 16 of 17 (the other: a blurred dark player), and coaches in long
  dark coats came out as other. Before the second goalkeeper was marked, it went into
  the first one's class (the nearest small class).
- Identity switches are many: 332 of the 893 tracks were split into two or more
  segments.

Still open: goalkeepers suggested from their positions, kits that change between
halves, twin mode, a texture feature for stripes, and an appearance model learned from
marks instead of colours.

Idea, not built: **spot marks.** A mark holds only for the track it is on, so a person
who stands at one place for long (a spectator at the touchline, substitutes, coaches)
needs a new mark every time their track is lost, and in between may be sorted into a
team by their colours. A spot mark would be a place on the pitch (meters, from the
calibration) with a class, usually "someone else": every track that stays within a
few meters of it for most of its time gets that class, whichever track it is. Moving
players pass through the spot without staying, so they keep theirs. It needs a
decision record, since it adds a kind of mark to 0020's; open are how near and how
long count as staying, and whether a mark on a person wins over a spot mark.

## Smoothed positions
Decided in [0023](../decisions/0023-smoothed-positions-and-team-shape.md); built
(`openpitch.core.pitch.smooth`). Raw positions ([calibration.md](calibration.md),
"Positions") jitter with the bottom of their box. On the far side of a pitch filmed
from a low mast, a pixel down the picture is about a metre of depth, so a player
standing still there "runs" several meters a second. Smoothing is derived on load and
never stored, like the positions.
- Unit: a track segment. A segment ends where its track ends, where its class changes
  (cls, team, role from the team assignment: another person), and at a gap longer than
  1 s (`SmoothSpec.max_gap`). Gaps are not bridged. Untracked detections and positions
  off the ground are left out.
- Filter: a constant-velocity Kalman filter (position and velocity) and a
  Rauch-Tung-Striebel smoother, stepped by the time between detections from their pts.
  A stride or a missing frame is just a longer step. The process noise is white
  acceleration, 3 m/s^2 for people and 40 m/s^2 for the ball (kicks).
- Measurement noise per detection: a pixel error of 1 px plus 2% of the box's height,
  times the calibration's meters per pixel at the ground point
  (`Projector.jacobian`: the 2x2 derivative of the pitch position by the pixel, by
  central differences; `positions(..., jacobian=True)` fills `Position.jacobian` and
  `box_height`), plus a floor of 5 cm. So a far detection counts less along the depth
  than across. The sway's own scale (close to 1) is left out.
- Gate: a detection further than 4 standard deviations from the prediction is skipped
  (a wrong box, one frame of another person).
- Speed: segments are cut into windows of 512 detections that overlap by 64 at each
  end, and all windows are smoothed at once in NumPy, 256 at a time. 1.2 million
  detections (about a tracked half) take under 3 s on the development laptop. The
  windowed result is within 2 cm of smoothing a segment whole.
- Why not Savitzky-Golay: it needs even sampling and one noise for all points, and fits
  the ends of a segment poorly. The Kalman filter takes uneven steps and per-detection,
  direction-dependent noise as they come, gives velocity too, and is the tracker's motion
  model.

On synthetic tracks (tests/test_smooth.py; noise drawn as the defaults assume):
- A 4 m/s straight run on the far side for 20 s (0.1 m across and 1 m of depth per
  pixel, boxes 30 px tall, 60 frames/s): the raw path is 26 times the true 80 m, and the
  smoothed path is within 1%. The position error drops from 1.6 m to 0.2 m RMS. With a
  stride of 2 or 4 the error stays under 5%.
- A circle at 2.7 m/s: the smoothed path is within 3%; smoothing does not cut corners.
- Walking from the near to the far touchline: weighting by the calibration's meters per
  pixel beats one mean noise for all detections.

Not measured yet: positions and distances against ground truth on real footage.

## Team shape
Decided in [0023](../decisions/0023-smoothed-positions-and-team-shape.md); built in
core, as a command (`openpitch.core.pitch.shape`, `openpitch shape`) and as Studio's
Team shape panel ([studio.md](studio.md), "Team shape"). It needs no player identity:
at each instant, a team's players are the smoothed segments assigned to it then.
- Range: a period, a clip, `--from`/`--to` in seconds (pts times the time base, as the
  `time` column of `pitch positions`), or by default the marked playing time, else the
  whole analysis (`ranges_for_analysis`). Open ends stop at the first and last smoothed
  position.
- The segments are sampled on an even grid (0.2 s, linear between detections). Every
  instant weighs the same, so shares are shares of time whatever the frame rate, the
  stride or the gaps.
- Classes: the players of team 0 and 1, and their goalkeepers (`0`, `1`, `0g`, `1g`, as
  in the team assignment). Referees and other are left out, and so are positions more
  than 3 m outside the pitch.
- Per class: a heatmap (1 m cells, person-seconds per cell; positions within the margin
  outside the lines go to the edge cells), the mean position, and the share of time in
  the left, middle and right thirds of the length (as seen from the camera).
- Per team, from its players only (a goalkeeper in goal would set the depth every
  time), at each instant with at least 4 of them: the centroid (their mean), the width
  (across, y) and the depth (along, x). From 8 players on, width and depth leave out
  the outermost player at each side, so one wrongly assigned person does not set them;
  they read a little smaller than the full extent. The summary is the mean over the
  instants with a shape.
- Per team and instant, also how bunched up it is: the area of the convex hull of its
  players (m², Andrew's monotone chain) and their spread, the mean distance from their
  centroid. From 8 players on, both leave out the one player furthest from the
  centroid, for the same reason. The summary adds the mean of each and the share of
  instants with a hull under 300 m² (`ShapeSpec.small_hull`, a circle about 20 m
  across): young players crowding the ball. Players hidden in a crowd are missed by
  the detector more often, so a hull reads small rather than large when they bunch up:
  take it as a lower bound there.
- The side a team defends is the side of its goalkeeper's mean position, when the
  goalkeeper is known in the range; then the summary names the defensive and attacking
  thirds too.
- Output: `<prefix>.summary.csv` (per class), `<prefix>.series.csv` (per instant and
  team), `<prefix>.heat.csv` (cells with time in them), and a PNG per class: the
  heatmap over the pitch's lines, far touchline at the top, one blue ramp from light to
  dark (topping out at the 99th percentile of the visited cells, so a bench at the
  touchline does not wash out the pitch), empty cells white. PNGs are written with zlib
  only, since no image library is a base dependency.

On synthetic teams (tests/test_team_shape.py) the centroid, width, depth, thirds and
heatmap totals come out as constructed, and a full command run on a small calibrated
analysis gets the formation back within a metre.

Open (0023): per-player statistics (needs tracks linked into people), possession and
the shape in and out of possession (needs a reliable ball), which way a team plays
without a known goalkeeper. Lines, pressing, passes and shots are listed as later
analyses in [overview.md](overview.md), "Roadmap".
