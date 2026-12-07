# Studio

The PySide6 desktop application (`openpitch-studio`, `openpitch.studio`). Today it does
the clipping MVP: open a video, play and scrub it, mark clips on a timeline, export them
by stream copy. Analysis views come later ([architecture.md](architecture.md)).

## Window
- Preview on top, a transport row, the timeline below, the clip list on the right
  (hidden unless View > Clip list was turned on: remembered in `studio-state.json`'s
  `options`, `studio/recent.py`; the preview then takes the width). The
  transport row is an icon bar in the middle (start, previous keyframe, previous frame,
  play/pause, next frame, next keyframe, end: `QToolButton`s whose default action is the
  Playback menu's action, so they follow its enabled state and show its shortcut), the
  time on the left and the frame on the right. Videos open from File > Open, the command line, or drag and drop.
- Timeline (`studio/timeline.py`): x is time from the first frame, so variable frame
  rate footage is drawn true to time. A ruler with adaptive ticks, keyframe ticks once
  they are at least 4 px apart, the clips, the pending In marker and the playhead: a
  rounded box on the ruler with the current time, and a thin line under it through the
  lanes. Wheel zooms around the pointer, Shift+wheel and a middle- or right-drag pan
  (as on the picture; panning never seeks), +/-/0 zoom in, out, whole video. Click or drag to seek (in the ruler band always, even over a clip) (keyframe preview while dragging, the exact frame on release). Dragging
  the edge of a clip moves its In or Out: the snapped range follows while dragging, the
  preview shows the clip's first or last frame, and the change is saved on release.
- Each clip is drawn twice: the range as marked, and around it the keyframe-snapped
  range that the export copies, so the preview matches the export
  ([0006](../decisions/0006-clip-markers-snap-to-keyframes.md)). The clip list shows
  In, Out, length and the exported range. Titles are edited in place. The timeline
  does the same without it: each bar has its title (playing time "Game N" until named),
  a tooltip with In, Out, length and the export, Ctrl+click selects several (the
  hidden list keeps the selection, `Timeline.selection`), a double click renames (Clips > Rename
  clip, F2), and a right click without dragging opens the clip's menu (rename, go to In
  or Out, playing time or clip, confirm a suggestion, export, delete; a right drag
  pans).
- Keys: Space play/pause; Left/Right one frame; Shift+Left/Right previous/next keyframe;
  Ctrl+Left/Right 10 s; Home/End. I marks In and O marks Out of a new clip; Out includes
  the frame on screen. Shift+I and Shift+O move the selected clip's In or Out to the
  frame on screen (plain I/O never change an existing clip: an earlier version did that
  for the selected clip, and since a new clip is selected, marking the next one changed
  the last one instead). Esc cancels a pending In and deselects. Delete or Backspace deletes the selected clips. Ctrl+E exports the
  selected clips (all if none is selected). W and Shift+W go to the next and previous
  referee whistle. V toggles the virtual camera and Shift+V the overview of a
  panorama ("Virtual camera"). K sets a camera keyframe of the clip at the playhead
  and Shift+K deletes one ("Camera paths"). Ctrl+= (or Ctrl++), Ctrl+- and Ctrl+0
  zoom the picture in, out and back to fit ("Zoom").

## Zoom
A far ball is 8-12 source pixels of 4K footage, 3-4 pixels of the fitted preview: too
small to see, let alone click. The picture zooms (`studio/zoom.py`, without Qt, and
`VideoView`), outside the virtual camera (which has its own wheel, and pans with the same buttons)
and the seam view.
- **Zoom.** The wheel over the picture zooms about the pointer (1.25x per notch), the
  keys about the middle (1.5x), from fit up to 8 screen pixels per source pixel (a 10
  pixel ball 80 pixels wide), at least 4x for small videos. A corner of the picture
  shows the factor over fit ("4x").
- **Pan.** Middle-drag or right-drag only (right for touchpads), also for the virtual
  camera's view. The left button always belongs to the tool on: a label, a team mark,
  a calibration point, the area's points; it never pans, so a click zoomed in acts
  where it goes down. While editing the area, a right-click on a point still deletes
  it; right-drag elsewhere pans. Space is play/pause, so it
  does not pan.
- The zoom and the source pixel in the middle stay across steps, seeks and playback,
  and are clamped so the picture always fills the view; opening a video and entering
  the virtual camera fit it again.
- Every mapping between screen and source pixels goes through the zoomed picture's
  rectangle (`VideoView._target`): clicks for labeling and the area, hit-testing of
  area points and edges, detections, the area, the label and the ball ring.
- **Detail.** Zoomed in past the preview's own pixels, a frame server of its own
  (`FrameServer(box=None)`, full size, no frames kept on the way) decodes the frame on
  screen at full resolution once the playhead and the view have rested for 200 ms,
  never while playing. Until it arrives (and while playing) the scaled preview is drawn,
  soft. Only the visible part of the image is drawn (`QPainter.drawImage` with a source
  rectangle: well under 1 ms for a crop of a 4K frame), without smoothing once a pixel
  is two screen pixels or more, so the ball's pixels stay crisp.
- **Labeling.** Zoomed in, a click on the ball (or Enter) centres the view on the label
  as labeling moves on half a second, so a ball that moves slowly stays in view; N
  leaves the view where it is, and a pan after the click is kept until the next one.
- Whistles (the video's whistles file, [schema.md](schema.md)) are ticks in a thin lane
  at the bottom of the timeline: the referee's orange, those long enough to end a half
  (`RefereeSpec.end_seconds`) full height. Other whistle-like sounds are hidden unless
  View > Show all whistle-like sounds is on, then drawn faint. Hovering a tick shows
  its time, length, pitch and peak; clicking it seeks there. The file is loaded when a
  video opens and after the whistles job.
- Marks are layers (`MarkLayer`: a key, a name, a colour, its `LayerMark`s): the
  referee's whistles, the other whistle-like sounds (with Show all), the team marks (each
  in its class's colour), the point events of the annotations, a layer per
  `event_type`, and the ball labels (`labels:*`: frames done with a ball, done without
  one, rejected candidates, spare balls), from the labels file read without creating it
  when the video opens, or the labeler's while labeling, refreshed after each label
  and after a review. Playback > Next/Previous label (Alt+Right/Left, or L,
  Shift+L) and Next/Previous no-ball label (Alt+Shift+Right/Left, or Alt+L,
  Alt+Shift+L; turns label mode on) step through `label_stops()`; `[` and `]` were not
  used because they need AltGr on a German keyboard. The Alt+arrows are the second
  camera's nudges too: labeling closes the second camera and opening one ends
  labeling, and the label jumps are disabled while a second camera is open (Qt runs
  neither of two enabled actions with the same key; `test_no_two_actions_share_a_key`
  lists the pairs allowed to share one). Collapsed (the default) they share the one thin lane; expanded (the
  triangle at the lane's left, or View > Marks in layers) each layer has a lane with its
  name, and the timeline grows while the preview gives up the space. A new kind of mark
  is a new layer. Hover and click work per lane as for whistles.

## Recent videos
File > Open recent lists the last ten videos opened, newest first, and the open dialog
starts in the folder of the last one (`studio/recent.py`). They are kept in
`studio-state.json` next to the configuration file: state Studio remembers, not a
setting. A missing or damaged file is an empty history.

## Clips are annotations
A clip is an `event` with `pts_start`/`pts_end` in the video's annotations file
([0005](../decisions/0005-per-video-annotations-file.md), [schema.md](schema.md)). Each
edit appends one line at once, so a crash loses nothing. The file sits next to the video,
or in the user data directory when the video's folder is read-only
([0011](../decisions/0011-annotations-file-location.md)). In that case a warning stays
in the status bar, with the file's path as its tooltip: copying the video does not
copy the clips.

Files change on disk while Studio shows them: `openpitch data compact` replaces them,
`data move-back` moves them, other programs append
([0018](../decisions/0018-tidying-up-per-video-data.md), [data.md](data.md)). Studio
watches the open video's annotations, the labels while labeling, and the analysis on
screen (`studio/watch.py`: a `QFileSystemWatcher` on the files and their folders, so a
file replaced by a rename is watched again). When one changed, and not by Studio's own
appends (the file's stamp, as of Studio's last write, still matches), a bar in the
status bar offers Reload; nothing reloads by itself. Writing never waits for it: before
an append, the annotations and labels objects reload a file someone else changed, so a
change never goes into a replaced file. When the open video's files are in the data
directory although its folder can be written, a bar offers Move back (also File > Move
files next to the video), which runs `openpitch.core.data.tidy.move_back` for this video
and reopens the files from their new place.

Playing time (a `period` event, [pipeline.md](pipeline.md), "Playing time") is marked
like a clip: In and Out, then Clips > Playing time (P) turns the selected clips into
periods, or periods back into clips. Periods stay in the clip list (in italics, so
they can be edited and deleted like clips), are drawn green on the timeline with the
time outside them shaded, and are not exported by Export clips unless selected.
Detection, tracking and the ball review from Studio use them.

Machine suggestions (so far the playing time from whistles: Analysis > Suggest
playing time from whistles, or `openpitch whistles --apply`) are drawn hatched with a dashed outline and marked "suggested" with their confidence in the
list. Clips > Confirm suggestion (C) confirms the selected ones, or all; an edit (In,
Out, title, P) confirms one as well, and Delete rejects it, which later runs respect
([0005](../decisions/0005-per-video-annotations-file.md)).

## Decoding
The UI thread never decodes. A frame server (`studio/frames.py`) owns one
`VideoDecoder` on a `QThread` of its own. The UI posts requests and the server always
serves the newest one, dropping the rest, so neither scrubbing nor playback queue up
behind a slow decode. Frames are decoded at most 1280x960 (the conversion to RGB is much
cheaper than at 4K), with hardware decoding when it works; only the zoomed-in view's
detail is decoded at full size ("Zoom").
- Modes: `keyframe` (the keyframe at or before, while dragging), `exact` (stepping,
  after a drag) and `play` (exact, without caching the frames decoded on the way).
- The decoder keeps the 8 frames before a requested one (`keep_before`), so stepping
  back that far is free without converting a whole GOP on every random access, and
  decodes on across a keyframe instead of seeking when that is cheaper
  (`forward_slack`, one GOP), which playback needs.
- Every request carries a generation number, so frames of a previously opened video are
  dropped.

## Proxies
With a proxy ([video.md](video.md), "Proxies") the preview decodes the proxy and maps
frames through time; the timeline, markers and export stay on the original. Opening a
camera proxy (`x.LRF`) opens its original (`x.MP4`) when it is next to it, so a
recording has one set of annotations, in the original's pts. A lone LRF opens as a video
of its own. A second
frame server on the original decodes the exact frame once the playhead has rested for
200 ms, on its own thread so scrubbing never waits for it; the frame label says "proxy"
until it arrives. Proxies always decode in software: on a small H.264 stream that is
faster than NVDEC. View > Preview from proxy turns it off. File > Make proxy runs
`make_proxy` as a job and switches to it.

## Playback
Playback follows the wall clock, never more than 0.25 s ahead of the frame on screen and
never backwards. A decoder that cannot keep up plays in slow motion, showing every frame
it decodes, instead of skipping ahead: a seek costs far more than decoding on (2.2 s
against 45 ms per frame on 4K60 Osmo footage in software), so skipping made it fall
further behind. After repeated slow-downs the status bar suggests making a proxy. No
audio yet.

Measured through Studio on the RTX 3080 laptop (16 threads), medians:

| footage | preview | scrub | exact frame | playback |
|---|---|---|---|---|
| Osmo 4K60 10-bit, LRF proxy, software | 960x720 | 17 ms | 32 ms (proxy), original after 2.2 s | real time |
| Osmo, no proxy, software | 1280x960 | 91 ms | 2.25 s | about 10 frames/s |
| Osmo, no proxy, NVDEC | 1280x960 | 28 ms | 0.6 s | about 25 frames/s |
| Falcon 4K30 HEVC, software | 1280x720 | 97 ms | 0.31 s | real time |
| Falcon, NVDEC | 1280x720 | 22 ms | 0.16 s | real time |

The first open of a 17 GB Osmo file from a USB disk took 20 s (the frame index,
[0009](../decisions/0009-frame-index-disk-cache.md)); later opens take well under a
second. Coach laptops are untested (issue 06).

## Analysis overlay
Studio loads an analysis of the open video ([schema.md](schema.md)) on a thread of its
own: the first file next to the video (or in the user data directory) whose fingerprint
matches, a tracked one before a detection run, or one chosen with File > Open analysis.
Boxes are drawn in source pixels over the original or the proxy, colored by track (or by
class), with the track id; between analyzed frames of a strided run the last analyzed
frame shows, up to the stride. D toggles them. While a file loads (a match's
is hundreds of MB, tens of seconds), the status bar says "Loading analysis <file>…". Of the ball candidates, a tracked analysis
shows the chosen ball only; a detection run shows candidates scoring at least 0.25.
- Analysis > Detect players runs `detect_video` as a job, offered only when a detector
  backend works here (`available_backends`), with Analysis > Detection settings: whole
  frames (default, near real time) or tiles (the distant ball, several times slower;
  only over the far part of the pitch area when one is drawn, `TileSpec.area`), every
  frame or every 2nd. A run continues a file with the same settings
  (`output_for`); other settings get a file named after them
  (`<video>.tiles-s2.analysis.jsonl`), so runs never collide. When it succeeds,
  tracking runs at once as a second job (pitch area, ball selection).
- Analysis > Track players runs the tracker on the detection run on screen (or the one
  a tracked analysis on screen came from, to track again); it is CPU only and always
  available. Before the analysis has loaded it takes the detection run the headers of
  the files next to the video name (`detections_among`), so it need not wait for a
  large file. When it is unavailable, its tooltip says why (no detection run yet, a job
  running, the file still loading).

## Pitch area
Analysis > Draw pitch area: clicks on the picture add points in source pixels, Enter or
a click on the first point finishes, Backspace removes the last point and Esc cancels
(while drawing, these keys act on the area, not on clips). The area is saved as the
view record of the annotations file and drawn as a dashed outline. People outside it
([pipeline.md](pipeline.md), "Pitch area") are hidden; View > Show people off the pitch
draws them faint and dotted instead. Track players passes the area to the tracker.
Since the area is in image coordinates, it is only right for a camera that does not
move, or whose motion was measured: Analysis > Measure camera motion (offered when
OpenCV is installed) runs the motion stage ([pipeline.md](pipeline.md), "Camera sway")
as a job. With a motion file, the area is drawn where it is in each frame, the off-pitch
test maps the boxes into the reference picture like tracking does, an area drawn on a
moved frame is stored in the reference picture, and Track players passes the motion
file.

Analysis > Edit pitch area changes a drawn area without redrawing it: drag a point (the
cursor changes over one; dragged off the picture on screen, it stays on its edge, and
zoomed in, the view auto-pans while it is held past the edge), double-click an edge to insert a point there, right-click a
point (or press Delete over it) to delete it, keeping at least three; Esc ends. Every
change is saved as a new view record, like drawing. Points are shown where they are in
the frame on screen and stored in the reference picture through the camera motion, so
editing on a moved frame keeps the area in place. While editing, clicks on the picture
do nothing else, and Delete acts on the points, not on clips.

Analysis > Take pitch area from another recording… (offered when OpenCV is installed)
picks another recording of the same camera setup and runs the transfer
([pipeline.md](pipeline.md), "Pitch area") as a job; the area is saved with its
`area_from` record and the status bar gives the match quality and asks for a check
(Edit pitch area). A poor match asks before it is used.

## Pitch calibration and the pitch view
Analysis > Calibrate pitch ([calibration.md](calibration.md),
[0019](../decisions/0019-pitch-calibration-from-clicked-landmarks.md)) opens a
dock (`openpitch.studio.pitchcal`): the pitch's size and markings, a pitch diagram to
pick the next landmark (dots; placed ones filled, the next ringed), the points with
their residuals in meters and pixels, the camera's position and angles and the RMS
error, Delete point and Done. In the list, Delete or Backspace deletes the selected
point (`PointTable` takes those keys from the window's Delete clip shortcut while it
has the focus, through Qt's shortcut override) and selects the next one. The window side is a mixin of the main window
(`PitchTools`); the fitting is core's.
- Clicks on the picture place the selected landmark, in source pixels of the frame on
  screen, mapped to the reference picture through the motion file. Zoomed in, a click
  places; middle- or right-drag pans. The next landmark without a point
  is selected after each click. Every change (a point, a deleted point, the pitch's
  size) refits and appends the view to the annotations file, with the pitch area kept.
- While calibrating, the pitch lines of the fitted camera are drawn over the picture
  (pink over a dark shadow), and each point as a cross with its name and a line to
  where its landmark projects: the error, on screen. The lines follow the camera motion
  like the pitch area. Calibrating shows the panorama itself: starting it leaves the
  virtual camera, entering the virtual camera ends it. Drawing or editing the pitch
  area and labeling the ball are disabled meanwhile; Esc ends.
- The lens is found once per video (`lens_for_video`: the panorama layout, a known
  camera, else an unknown lens with the focal length fitted). Points keep the lens they
  were clicked with.
- A field on the pitch ([0024](../decisions/0024-a-field-on-the-calibrated-pitch.md);
  [calibration.md](calibration.md), "A field on the pitch"): the panel's "Small field
  on the pitch (cones)" checkbox, available once the camera is calibrated (its tooltip
  says so before), switches the same panel to the field. The pitch's size rows give way
  to the field's (measured from the marks, or known with its length and width), its
  goal width, Pitch area from the field with its margin (3 m by default) and Remove
  field. The diagram shows the field's
  outline, halfway line and goals, and offers only its marks (corners, the middles of
  the near and far sides, the centre, the posts). Clicks, drags (the same `PointDrag`
  with a live refit), Delete point and the table work on the field's marks, which are
  placed through the calibration (core's `place_field`) and saved with the view.
  The field's lines are drawn over the picture in cyan, beside the full-size pitch's
  pink ones. Calibrating the camera again places the field again from its clicks.
  With a field, the pitch view, smoothing and the team shape use it (`play_dims`, the
  projector's `FieldCamera`), and the pitch view draws its outline only.

View > Pitch view (Shift+P) docks a top-down diagram of the pitch, near touchline at the
bottom: per frame the detections shown in the overlay, projected through the motion
and the calibration, in team colors (grey without a team) with track numbers, the ball
in yellow, and people further than 3 m outside the pitch faint; a caption counts the
people on the pitch. Without a calibration or an analysis it says so.

Tracked people are drawn where their track was smoothed to
([0023](../decisions/0023-smoothed-positions-and-team-shape.md); pipeline.md,
"Smoothed positions"). Smoothing needs a track's detections before and after the
frame, so while the pitch view is shown, the whole analysis is smoothed once in the
background (`openpitch.studio.smoothing.BackgroundSmoother`, core's `smooth_job`):
about a minute for a match half, in a worker process beside the window's jobs, so
Studio and its jobs stay usable. The status bar shows its progress, and until it is
done the pitch view shows raw positions and says so. It runs again when the analysis,
the calibration (1.5 s after the last change, so dragging a landmark does not start it
over and over), the pitch or the camera motion change, and stops a run no longer
wanted. Segments end at track ends and gaps only, not at team changes, so marks do not
need it again. On a real half, five minutes of raw positions add up to 9.6 m/s per
person; smoothed, 2.1 m/s.

## Teams
[0020](../decisions/0020-team-assignment-from-shirt-colours.md);
[pipeline.md](pipeline.md), "Team assignment". The window side is a mixin
(`openpitch.studio.teams.TeamTools`).
- When a tracked analysis is loaded and its colour samples exist, a `TeamLoader` thread
  builds the `TeamModel` from the analysis already in memory (a few seconds for a half);
  then the assignment is made on the UI thread (0.3 s for a half), and again after
  every mark.
- Analysis > Sample shirt colours runs `sample_colors` as a job in a worker process
  and rebuilds the model when it is done.
- Boxes of tracked people are drawn in their class's colour, a little thicker: the
  team's display colour from the view if set, else the colour found for the class's
  shirts, grey for other; substitutes in their team's colour faded halfway to grey.
  Unassigned tracks keep their track colour. The pitch view takes the same colours.
- Analysis > Mark teams (T): a click on the picture picks the smallest tracked box
  under it on the frame shown, and a menu offers the eight classes (named from the view's
  team labels, "Team A"/"Team B" otherwise) and, on a marked box, removing the mark. The
  mark is saved with the analyzed frame's box (`openpitch.core.teams.marks.add_mark`),
  replacing a mark on the same box. On a team's player the menu also offers to draw
  the team in that player's shirt colour (`track_color`), saved for the playing time
  under the cursor when it has its own entry for the team, else for the view. Esc or T
  ends.
- Team names follow the cursor: `_team_infos` takes `teams_at` the current frame, the
  playing time's own names and colours where it has them
  ([0026](../decisions/0026-game-files-carry-their-view-and-analysis.md),
  [0030](../decisions/0030-substitutes-carried-marks-and-colours-per-game.md)), else
  the view's. Analysis > Name teams… (`TeamNamesDialog`) edits the names and colours
  for the whole video, or for the playing time under the cursor (`name_team(...,
  period=N)`); a name or colour left as the whole video's is not the game's own.
- File > Export clips carries the video's data onto each copied clip
  (`export_clips(carry=True)`, [video.md](video.md), "Exports carry the recording's
  data").

## Labeling the ball
Analysis > Label the ball writes ground truth to the labels file
([0013](../decisions/0013-labels-file-for-ground-truth.md)); the logic is in
`openpitch.studio.labeling`, without Qt. A click labels the ball and moves on half a
second, to the next analyzed frame within one stride (a label there is scored, and
trained with its own people); N marks the frame as having no ball; Enter takes the chosen ball of a tracked
analysis. A click within 1.5 sizes of a ball candidate of exactly that frame (also the
weak ones that are not drawn) takes the candidate's box: it is exact at full resolution,
while the click lands on the scaled preview. Elsewhere the label is a box of the last
labeled size around the click. While labeling, Backspace clears the frame and Esc ends
(they act on the labels, not on clips), and the pitch area cannot be edited.

Analysis > Review the chosen ball (`openpitch.studio.review`) shows the chosen ball of a
tracked analysis in pages of 40 crops (8 ball sizes, at least 96 source pixels, from
the full-resolution frame), picked evenly over the video among frames without a ball
label, keyframes first: a keyframe decodes on its own, any other frame needs the frames
from the keyframe before it. On the 4K60 HEVC Osmo footage (a keyframe a second) that
took a page from 76 s to 7 s in software and from 22 s to 3.4 s with NVDEC. Crops decode
on a thread of their own, in frame order, and show as they arrive. A crop starts
unjudged; clicking marks it the ball, right-clicking not a ball, Shift+click or a
middle click a spare ball (class `spare_ball`, not the ball in play), "Mark the rest
as ball" marks the unjudged ones the ball; saving labels the ball ones as the ball
(`verified`), the spares as `spare_ball` labels (the frame stays not done for the ball)
and the others as negatives, which keeps those frames out of later pages. Unjudged ones
get no label (ground truth holds only what a person is sure of) and
are skipped for as long as the dialog is open.

## Second camera
For a two-camera rig ([panorama.md](panorama.md)) people check the overlap and the sync
themselves ([0014](../decisions/0014-every-analysis-is-an-openpitch-tool.md)): Second
camera > Open second camera… shows the other camera's recording next to the open video
(`studio/second.py`). It is a view, not a second timeline: the main video keeps the
timeline, clips, annotations and overlays, and the panorama stays the video that is
clipped and analyzed ([0012](../decisions/0012-two-camera-recordings-become-one-panorama.md)).
- **Sync.** Opening it runs `sync_videos` (main = left in the sync's convention) as a
  job with progress; it reads only the audio. The result (offset, drift, windows that
  agree, verdict) stays in the status bar. On failure ("no common sound") the status
  bar says so and the offset is set by hand (Set offset…, or the nudges). Open second
  camera from a stitch file… takes the sync of a `<panorama>.stitch.json` instead
  (`StitchSources`: only the sources, their hashes and the sync are read), found by
  content hash whether the open video was the stitch's left or right camera
  (`SyncResult.swapped`), and puts the stitch's left camera on the left.
- **Following.** Every main frame asked for (seek, step, scrub, playback) asks a third
  frame server, on a thread of its own, for the second camera's nearest frame by pts
  (`nearest_frames`, with the shift by hand added to the offset: `SyncResult.shifted`),
  in the same mode (keyframe while dragging). It decodes the second camera's proxy (the
  DJI `.LRF`) like the main preview; there is no exact frame of its original. Where it
  has no frame (it started later or stopped earlier) the view is blank with a note.
- **Shift by hand.** Alt+Right/Alt+Left show the second camera one of its frames later
  or earlier, Alt+Shift+Right/Left 0.1 s. The status bar shows the total offset and the
  shift. The shift is not saved.
- **Layout.** The two pictures side by side, each with its folder and file name, the
  main one on the left until Swap sides (X): folders get mixed up, and which edges meet
  matters for the overlap. Seam view (S) shows the left picture's right half next to the
  right picture's left half, meeting in the middle, each in the space a whole
  picture had (`VideoView.crop`; overlays and clicks map through the crop). Detections
  and the pitch area stay on the main picture.
- Closing it, or opening another video, returns to the single view. The pair is not
  remembered between sessions.

## Virtual camera
A panorama ([panorama.md](panorama.md), "Virtual camera") is watched through a virtual
camera ([0016](../decisions/0016-virtual-camera-paths-for-panoramas.md)), in
`studio/virtual.py`. When a video opens, its layout comes from its `.stitch.json` or the
`stitch` step of its lineage (from the probe the frame server made); without one, or
without OpenCV, the View menu's entries are disabled.
- **Modes.** View > Virtual camera (V) toggles a 1280x720 rectilinear view, starting at
  the panorama's centre, 8° down, 80° wide; View > Panorama overview (Shift+V) toggles
  the Panini overview, 1280 px wide, and back to the camera or the panorama it came
  from. The camera keeps its place while the overview is
  shown and while the video plays. It is reset when another video opens.
- **Mouse.** Dragging moves the scene with the pointer (by the field of view per
  picture width for each pixel); the wheel zooms by 10% of the field of view per notch,
  from 30° to 100°. The view is clamped to stay mostly inside the panorama. The
  overview does not pan.
- **Frames.** The frame servers are unchanged: they decode the panorama (its proxy, the
  original once the playhead rests), and the UI thread remaps the decoded frame through
  the view. The decoded frame is kept, so a change of view remaps it without a new
  decode. Maps are cached per image size (proxy and original) until the view changes;
  drags and wheel steps are coalesced by a zero-delay timer. On the 4892x1926 training
  panorama (preview 1280x504): 0.7 ms per frame, 28 ms per change of view (the maps),
  playback at real time.
- **Overlays.** Detections are mapped into the view (each box by its corners and edge
  middles; boxes partly behind the camera are left out). The pitch area is drawn
  through the view, its edges cut finely so they bend, and clipped behind the camera.
  Drawing or editing the area and labeling the ball click on the panorama, so starting
  them leaves the virtual camera, and turning the virtual camera on ends them.
- The view itself is not saved; clips keep camera paths (below).

### Camera paths
A clip of a panorama can carry a camera path ([panorama.md](panorama.md), "Camera
paths"; `camera_path` in [schema.md](schema.md)).
- **The clip.** Keyframe actions work on the clip at the playhead: the selected clip if
  it covers the playhead, else the last clip that does. They need the virtual camera
  (not the overview); outside a clip the status bar says so.
- **K** (Clips > Set camera keyframe) stores the current view (yaw, pitch, fov) at the
  playhead's pts. Within one frame interval of an existing keyframe it replaces that
  keyframe's view and keeps its time. The first keyframe records the panorama's layout
  digest. **Shift+K** deletes the keyframe within a frame of the playhead; deleting the
  last one removes the path.
- **Following.** Whenever a frame is shown (playing, scrubbing, stepping, entering the
  virtual camera) inside a clip with a path, the view is set from the path at that
  frame's pts before the frame is remapped, so picture, overlays and the label agree.
  A drag or wheel step on the view pauses following, so the user can look around and
  set a keyframe; a seek of any kind except playback's own frame requests, Play, K and
  Shift+K resume it. The pause is simple state, not saved.
- **Timeline.** Keyframes are small triangles on the clip's lower edge, filled for a
  reviewed or hand-made path, hollow for a suggested one. The clip list's last column
  says "camera path, N keyframes", "suggested, C confirms" and "made for another
  stitch" when the path's layout digest is not the open panorama's (it still plays,
  and the status bar warns once per clip when it does).
- **Review.** A followed path is a suggestion (0005): Confirm suggestion (C) confirms
  the selected clips' suggested events and paths (all of them if none is selected); K
  or Shift+K on it confirms it too (an adjustment reviews a suggestion).
- **Following.** Analysis > Follow the action in the clip (enabled for a panorama with
  an annotations file) runs `openpitch.core.stitch.follow.follow_clips` as a job for
  the selected clips, else the clip at the playhead, on the tracked analysis on screen,
  else the video's newest tracked file. The job only computes; Studio puts the paths
  into the annotations it holds (`apply_paths`: a reviewed or hand-made path stays),
  then follows the new path at the playhead.
- **Export.** In a panorama, Export clips renders a clip with a camera path through it
  (`ClipRequest.camera_path`, `openpitch.core.stitch.render`, 1920x1080 H.264) over the
  same keyframe-snapped range a copy would have; clips without a path are copied as
  before. The status bar says how many were rendered, and whether a path was made for
  another stitch.

## Team shape
Analysis > Team shape (Shift+H) opens a dock (`openpitch.studio.shape`, decided in
[0023](../decisions/0023-smoothed-positions-and-team-shape.md); [pipeline.md](pipeline.md),
"Team shape"). Its time ranges come from the annotations: all playing time (or the
whole analysis when none is marked), each period when there are several, each clip,
and the In mark to the playhead, resolved when Compute is pressed.

Compute works from what Studio holds in memory, not from the file again: the smoothed
positions of the whole analysis, which the pitch view uses too (see "Pitch
calibration and the pitch view"; the panel being open starts them as well), cut by the
current team assignment (core's `tracks_by_class`), then `shape_of_tracks` over the
range. That runs on a thread of its own (`ShapeWorker`, like the team loader): about
2 s for a whole half, under a second for ten minutes. New marks compute the shown range
again, quietly. Until the positions are smoothed (about a minute after the analysis
loads), Compute waits for them, and the panel says so with the progress. Here the
smoothing runs before the cut by teams, while `openpitch shape` cuts first: a track
whose identity switched is smoothed across the switch, over a fraction of a second;
on a real half the numbers agree within 1 m² of hull. The result shows:
- a heatmap per class (each team's players, each goalkeeper), drawn by core's
  `heat_image`, far touchline at the top like the pitch view;
- per team: players seen on average, mean width, depth, hull area and spread, the
  share of time with a hull under 300 m², the centroid, the side it defends and its
  time in its own, the middle and the attacking third;
- the shape over time: hull area, spread, width or depth per team in its colour, as a
  running mean of 5 s (`ShapeTimeline`), the ranges one after the other with their
  breaks marked and the 300 m² line on the hull. The frame on screen is marked; a
  click goes there.

Until it can compute, the panel says why (no tracked analysis, no calibration, no
team colours, a job running). A result belongs to the analysis it was computed on; it
is cleared when another analysis is shown.

## Feedback
- **Why an action is unavailable.** Every menu action that can be greyed out says
  why in its tooltip, after what it does (`openpitch.studio.feedback.set_available`):
  no video open, a job running, the file still loading, a step to do first ("Mark a
  clip first", "Track players first", "Sample shirt colours first"), or another mode
  to finish first (drawing or editing the pitch area, labeling the ball, calibrating).
  Menus show tooltips, so hovering a greyed-out entry tells.
- **What Studio waits for.** Work on Studio's own threads shows in the status bar
  until it is done (`WaitLabel`): opening a video (with its indexing progress), an
  analysis loading, the tracks being sorted into teams. Jobs have their progress bar
  and Cancel instead (below).

## Jobs
Export, proxy generation, the second camera's audio sync, detection, tracking, camera
motion and the whistles run as jobs in a worker process (`openpitch.core.jobs`, [architecture.md](architecture.md)).
Progress and Cancel are in the status bar, so Studio stays usable during long jobs
(detection of a whole match).
Cancelling leaves no partial file (a detection run continues where it stopped).

Suggest playing time from whistles first asks which recordings belong to the match
(the files of the open video's camera in its folder, a joined file in place of its
parts, the same day ticked; reading their headers takes well under a second). The job
(`openpitch.core.events.whistles.playing_time`) writes every file's whistles file and
seeds the other videos' annotations; the open video's suggestions come back with the
result and are seeded through the `Annotations` Studio holds, since a second instance
writing the same file would leave Studio's copy stale. The status bar then gives the
referee pitch, the referee whistles and the halves suggested, or says that no referee
pitch or playing time was found.

Export always asks for the output folder. The dialog starts in the last export folder,
else in the video's folder if it is writable, else in the home folder: exports are
for passing on, and a read-only card or drive is never a useful default.

## Still to do
Points in meters (cones) in the calibration panel (the command line takes them), a
pitch area made from the calibration, trails in the pitch view, audio
playback, point events with a sport vocabulary (issue 09), multi-file recordings
as one timeline (video.md).

Feedback while Studio waits still needs polish in places: dialogs that read files
(the whistles dialog's headers, the pitch library) and the pitch view show nothing
while they read, and a menu entry that is unavailable only shows why when hovered.

## Dragging points
`openpitch.studio.drag.PointDrag` is shared by every draggable point of the video view:
the pitch area's points and the calibration landmarks.
- A dragged point stays on the part of the picture on screen.
- Zoomed in, the view pans towards the pointer while it is held past the edge. Nothing
  happens within a dead zone of 10 px. Beyond it, the speed grows by 0.25 px per tick
  (16 ms) for each pixel further past, up to 30 px per tick.
- Panning stops at the picture's border, which the zoom clamps, and the point stops
  there too.
- A dragged landmark refits the camera at most every 0.1 s while it moves, shown and
  not saved, and is saved where it ends.
