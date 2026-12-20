# Using OpenPitch Studio

Studio is the desktop app: play footage, mark clips, export them for other coaches, and
look at player detections. This guide is for users; how it works inside is in
[design/studio.md](../design/studio.md).

## Install and start
Coaches install the coach build: see [install.md](install.md). From a checkout of the repository, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --extra studio                          # Studio only
uv sync --all-extras                            # also detection (needs an NVIDIA GPU)
uv run openpitch-studio                          # start Studio
uv run openpitch-studio path/to/game.mp4         # start Studio and open a video
```

`uv sync` installs exactly the extras you name and removes the others, so always list
all you need (`--all-extras` installs every one; the `gpu` extra is several GB). `--software-decode` turns off hardware decoding, in case a GPU driver
misbehaves.

Installers for Windows and macOS are still to come.

## Open a video
File > Open (Ctrl+O), or drop a file on the window. File > Open recent lists the last
ten videos (missing ones greyed out), and the open dialog starts in the folder of the
last video you opened. The first time a video is opened,
Studio reads it once to build an index of its frames: about 20 s for a 17 GB file on a
USB disk, and well under a second on every later open.

The status bar shows the format, the frame rate and how the video is decoded.

**Proxies.** 4K footage, especially 4K60 HEVC, may not play smoothly. Studio then plays
a small copy, a *proxy*, and still shows the exact frame of the original once you stop.
- DJI cameras write one next to every recording (`.LRF`), and Studio uses it
  automatically. Opening the `.LRF` itself opens the `.MP4` next to it, so clips always
  belong to the original recording.
- For other cameras: File > Make proxy, or `openpitch proxy VIDEO...` on the command
  line (it is stored in OpenPitch's cache, not next to the video). When playback cannot
  keep up, the status bar suggests making one.
- View > Preview from proxy switches it off.

Clips are always exported from the original, at full quality.

**A game with its data pack.** A game shared with its data (`openpitch upload`, or
`openpitch pack`) comes as the video and a small `.opk` file beside it, or as one video
with the pack inside it. Opening such a video, with no data of its own yet, unpacks the
pack in the background and opens the video again with its teams, tracks and clips
(the status bar says so). From then on it is like any other video: clips, events and
team marks you add are saved in its own files, never in the pack. The pack has the
tracked players and the ball and their shirt colours, so teams can be corrected; it
has no untracked detections, so players cannot be detected or tracked again from it.

## Play and move around
The buttons centred above the timeline go to the start, the previous keyframe, one frame
back, play or pause, one frame forward, the next keyframe and the end; hovering one
shows its key. The time is on their left, the frame on their right.

| Key | |
|---|---|
| Space | play / pause |
| Left / Right | one frame back / forward |
| Shift+Left / Shift+Right | previous / next keyframe |
| Ctrl+Left / Ctrl+Right | 10 s back / forward |
| Home / End | start / end of the video |
| Ctrl+G | go to a time (10:00.90, as the timeline shows it, or as `openpitch eval --frames` lists it) or a frame (f36018) |
| W / Shift+W | next / previous referee whistle (once whistles were found) |
| Alt+Right / Alt+Left (or L / Shift+L) | next / previous ball label (any kind) |
| Alt+Shift+Right / Alt+Shift+Left (or Alt+L / Alt+Shift+L) | next / previous "no ball" label, in label mode (turned on if off) |
| Ctrl+L | show or hide the clip list (hidden at first, remembered; hidden by itself while calibrating the pitch) |
| Shift+T | next team conflict: two referees or goalkeepers at once (once teams were sampled; `openpitch teams check` lists them) |
| Shift+H | team shape panel: heatmaps, width and depth, thirds |
| click the triangle at the left of the marks (or View > Marks in layers) | marks in a lane per type (whistles, team marks, goals, ...) or all in one |
| click or drag in the timeline | go there (in the ruler at the top, or on the red time box, even over a clip) |
| mouse wheel over the timeline | zoom in and out around the pointer |
| Shift+wheel, or middle- or right-drag on the timeline | scroll the timeline sideways (as on the picture) |
| + / - / 0 | zoom in / out / whole video |
| V / Shift+V | virtual camera / overview of a panorama (see "Watch a panorama") |
| mouse wheel over the picture | zoom the picture in and out around the pointer |
| Ctrl+= / Ctrl+- / Ctrl+0 | zoom the picture in / out / fit it to the window |
| middle- or right-drag on the picture | move the zoomed picture, or turn the virtual camera (the left button never pans: it labels, marks or places) |

Zoomed in, the picture is sharp once you stop for a moment: Studio then shows that frame
from the full-resolution video (while playing it is the softer preview). The zoom stays
while you step and play, and the corner of the picture shows how far you zoomed in.

When the decoder cannot keep up, playback slows down instead of skipping, and the
frame label says when the picture shows the proxy.

## Mark clips
1. Go to where the clip should start and press **I** (In).
2. Go to where it should end and press **O** (Out). The clip appears on the timeline,
   with its title on its bar ("Clip 1", playing time "Game 1", until you name them).

I and O always start a new clip. To change a clip, select it (click it on the timeline,
or in the clip list), then:
- **Shift+I** / **Shift+O** move its In / Out to the current position, or
- drag its edge on the timeline.

Hovering a clip's bar shows its In, Out, length and what the export copies.
Double-click the bar (or **F2**) to rename the clip. **Right-click** it for a menu:
rename, go to its In or Out, make it playing time (or a clip again), confirm a
suggestion, export it, delete it. **Delete** (or Backspace) deletes the selected clips,
**Esc** cancels a pending In and deselects. Deleting playing time asks first
(a suggested one is just rejected). Everything is in the Clips menu too.

The clip list beside the video (View > Clip list, Ctrl+L) is hidden at first; Studio
remembers whether you show it. It lists every clip with its In, Out, length and
exported range, and selects several clips at once (Ctrl- or Shift-click). On the
timeline, **Ctrl+click** a clip to add it to the selection (or take it out); export,
Delete and P then act on all selected clips, and a plain click selects one again.

**Why two ranges?** Clips are exported without re-encoding (fast and lossless), and
such a cut can only start and end at a *keyframe*, which cameras write every 0.5 to 2
seconds. So the export may start a little before your In and end a little after your
Out. The timeline shows this exported range around the marked one, and the bar's
tooltip (or the list's "Exported" column) gives its times.

**Where clips are saved.** Clips are saved as you go, in a small file next to the
video: `game.mp4.annotations.jsonl`. Copy it along with the video and the clips come
too. If the video's folder cannot be written (a camera card, a read-only or shared
drive), clips are saved in OpenPitch's data folder instead, and the status bar keeps a
warning: hover over it to see where the file is.

When the folder can be written again (the card was copied to a disk, say), Studio says
so in the status bar: **Move back** (or File > Move files next to the video) puts the
clips, labels and analyses next to the video, where they travel with it.

If another program changes the clips file while it is open (for example `openpitch
data compact`, see [commands.md](commands.md), "Tidy up the files of a video"), the
status bar says so and offers **Reload**. You can keep working meanwhile: Studio reads
the file again before it saves your next change, so nothing is lost.

### Mark the playing time
Recordings usually include the warm-up, the line-up before kick-off and half-time.
Mark the playing time once per video, and detection, tracking and labeling leave the
rest out:
1. Go to the kick-off and press **I**, go to the half-time whistle and press **O**.
2. With that clip selected, press **P** (Clips > Playing time). It turns green on the
   timeline and the time outside it is shaded.

Do the same for the second half if it is in the same video. P again turns playing
time back into a clip. Nothing is cut: the video stays whole.

The referee's whistles can suggest it for you:
1. Open a video of the match and choose **Analysis > Suggest playing time from
   whistles…**.
2. The list shows the recordings of the same camera in the video's folder, by start
   time, with their length. The open video and the others recorded that day are
   ticked. Untick what is not part of the match (a warm-up clip, another game). A file
   joined with `openpitch join` is listed instead of its parts.
3. **Find whistles** runs in the background (Cancel is in the status bar), about a
   minute for a whole match. When it is done, the status bar says which whistle it
   took for the referee's, how many it found and how many halves it suggests.

The suggestions appear at once, hatched on the timeline and marked "suggested" in the
clip list; the other videos of the match get theirs when you open them. The whistles
are drawn as small orange ticks under the timeline, the long ones at the end of a half
taller. Hover over a tick to see its time and length, click it to go there. View >
Show all whistle-like sounds also shows the sounds not taken for the referee's
(shouts, other whistles), faint.

Review each suggestion. The end of each half (the long whistles) is usually right;
the kick-off may be a few minutes early, at a whistle during the line-up, so check it:
- **W** jumps to the next referee whistle, **Shift+W** to the previous one. From the
  suggested start, press W until you see the kick-off.
- Select the suggestion and press **Shift+I** there (or drag its In on the timeline)
  to move its start; **Shift+O** or dragging its Out moves the end. Adjusting a
  suggestion confirms it.
- **C** (Clips > Confirm suggestion) keeps the selected suggestions as they are, or all
  of them if none is selected. Renaming confirms it too.
- **Delete** rejects it: running the whistles again will not bring it back.

Running it again (say, after an update) replaces only suggestions nobody has
confirmed, adjusted or deleted, and replaces the whistles. They are saved next to the
video as `game.mp4.whistles.jsonl` (or in OpenPitch's data folder if the video's
folder cannot be written).

The same from the command line, giving all files of the match in order:

```sh
uv run openpitch whistles game-part1.mp4 game-part2.mp4 game-part3.mp4
uv run openpitch whistles game-part1.mp4 game-part2.mp4 game-part3.mp4 --apply
```

The first prints the whistles it took for the referee's and the suggested playing time
(and saves each video's whistles for the timeline); `--apply` also saves the playing
time as suggestions.

## Two cameras side by side
With the two-camera rig you can look at both recordings in sync before stitching them
([stitch.md](stitch.md)): is the overlap right, are the cameras in sync?
1. Open one camera's recording as usual (say the left one).
2. Second camera > Open second camera… and pick the other camera's recording of the same
   time. Studio synchronizes the two by their sound, which takes a few seconds; the
   status bar then says how much earlier or later the second camera started and whether
   the sound agreed ("in sync" or "uncertain, check by eye").
3. Play, step and scrub as usual: the second picture always shows the moment of the main
   one. Where the second camera was not yet or no longer recording, it stays black with
   a note.

The main video is the one you work on: clips, playing time, detections and the pitch
area belong to it. The second picture is for looking only.

| Key | |
|---|---|
| X | swap sides (which camera is on the left) |
| S | seam view: only the inner halves, larger, to look at the overlap |
| Alt+Right / Alt+Left | second camera one frame later / earlier (label jumps while labeling: labeling closes the second camera, opening one ends labeling) |
| Alt+Shift+Right / Alt+Shift+Left | second camera 0.1 s later / earlier |

Each picture shows its folder and file name, so you can tell which is which. Put the
left camera (seen from behind the rig) on the left: in the seam view the lines (the
halfway line, the centre circle) should run on from one half into the other.

If the sound does not match (wind, a covered microphone), the status bar says
"no common sound". Then set the offset yourself: Second camera > Set offset… (seconds
the second camera started after the main one, negative if before), and fine-tune with
the Alt keys while watching something sharp, like a ball being kicked. The status bar
shows the total offset. It is not saved.

After stitching, Second camera > Open second camera from a stitch file… takes the
sync the panorama was made with from its `.stitch.json`, without listening again.
Second camera > Close second camera returns to the single picture.

## Watch a panorama
A stitched panorama ([stitch.md](stitch.md)) shows 185 degrees at once, and the near
touchline bends into a V. View > Virtual camera (V) shows it like a normal camera
pointed at part of the pitch instead:
- Drag the picture with the middle or right mouse button to look left, right, up and
  down; the picture follows the mouse.
- The mouse wheel zooms in and out (30 to 100 degrees wide).
- View > Panorama overview (Shift+V) shows the whole width at once, with straight
  touchlines and natural players. Shift+V again goes back.
- V again shows the panorama itself.

Playing, stepping, the timeline and clips work as usual; the view stays where you put it
while the video plays. Detections and the pitch area are drawn in the view. Drawing or
editing the pitch area and labeling the ball go back to the panorama, since they work on
it.

### Camera paths on clips
A clip can remember where the camera looks, so that it pans and zooms with the play:
1. In the virtual camera, go inside a clip (select it, or move the playhead into it).
2. Look where the clip should start and press K (Clips > Set camera keyframe).
3. Move on in the clip, look somewhere else, press K again. Between keyframes the
   camera moves smoothly from one to the next; before the first and after the last it
   holds still.

Keyframes are small triangles on the clip in the timeline. While the video plays or you
scrub inside the clip, the camera follows its path. Dragging or zooming the view by hand
stops following until you move the playhead, press Play or set a keyframe, so you can
look around and then press K. K on a keyframe (within a frame) moves it; Shift+K
deletes the keyframe at the playhead.

To let Studio make the path: select the clips (or move the playhead into one) and choose
Analysis > Follow the action in the clip. It needs the panorama's tracking (Detect
players, then Track players). The camera follows the ball, else the players near where
it was last seen, else all players, zooms with how spread out they are, and only moves
when the action leaves the middle of the picture. The same is `openpitch follow`
([commands.md](commands.md)).

Such a path is a suggestion: hollow triangles, "suggested" in the clip list. Clips >
Confirm suggestion (C) keeps it; setting or deleting a keyframe confirms it too.
Following again replaces only a path that is still a suggestion. A path made for an
earlier stitch of the panorama (stitched again with other settings) is marked "made for
another stitch" and may look elsewhere than intended; it still plays.

Studio offers it for a panorama with its `.stitch.json` next to it, and for clips and
recodes of one. It needs OpenCV (`uv sync --extra cv`). `openpitch view` writes the same
views as stills ([commands.md](commands.md)).

## Export clips
File > Export clips (Ctrl+E) exports the selected clips, or all of them if none is
selected (playing time only when selected). Choose the folder to export to; Studio suggests the last folder you
exported to. Files are named after the video and their times, for example
`game_001230-001315.mp4` for 12:30 to 13:15, and existing files are never
overwritten.

In a panorama, a clip with a camera path ("Camera paths on clips") is exported as a
normal 1080p video that pans and zooms along the path, ready to send to players. That
takes longer than copying: with an NVIDIA GPU about as long as the clip, without one
about two to three times as long. Clips without a path are copied as before.

Progress and a Cancel button are in the status bar, and Studio stays usable while it
runs. Cancelling keeps the clips that are already finished.

**Games of a tournament day.** A copied clip takes the video's data for its time along,
as files next to it: the pitch area, the calibration and the field, the teams, the
clips, playing time and team marks inside it, and the detections, tracks and shirt
colours. Opened in Studio, an exported game has its positions, teams and team shape
straight away, without detecting again. So for a recording of several games: mark each
game as playing time, analyze and mark the teams once on the whole recording, then
select the playing times and export them, one file per game. Changes made on the
recording afterwards do not reach files already exported. A recode of an exported game
gets the data with `uv run openpitch clip --carry FILE` ([commands.md](commands.md),
"Split a recording into games").

## Player detection
This needs the `gpu` extra and an NVIDIA GPU (other machines open existing analyses
only).

- **Analysis > Detect players** runs the detector over the whole video and draws boxes
  around the people it finds, then tracks them (below) on its own. It writes
  `game.mp4.analysis.jsonl` next to the video (or in the data folder). Cancelling and
  starting again continues where it stopped.
- **Analysis > Detection settings** chooses how:
  - *Whole frames* (default): fast. On a laptop RTX 3080 it keeps up with 4K at
    30 frames/s and takes about 2.5 times the length of 4K at 60 frames/s. It finds the
    players, but loses a ball on the far side.
  - *Tiles*: looks at the picture in full-resolution pieces and finds the distant ball
    too. Use it for the ball. With a pitch area drawn, only the far half of the pitch is
    cut into pieces (near the camera everyone is large enough anyway), which on a wide
    view needs a third of the pieces; without one, about 3 frames/s on that laptop (an
    evening for a half).
  - *Every 2nd frame*: twice as fast, and enough for analysis.

  A run with other settings goes to its own file (for example
  `game.mp4.tiles-s2.analysis.jsonl`), so nothing is overwritten.
- **Analysis > Track players** links the boxes into tracks, so each player keeps a
  number and a color while they stay in view, and picks the ball. It runs after every
  detection, and on its own after you change the pitch area. It runs on any computer and
  takes a few minutes for a half. It writes `game.mp4.tracks.analysis.jsonl`.
- **D** shows or hides the boxes. File > Open analysis (Ctrl+Shift+O) opens another
  analysis file of the same video. Studio opens the best one automatically.

The detector finds everyone in the picture, including spectators, coaches and parents.
Draw a pitch area (below) to keep only the people on the pitch. On cameras that pan,
tracks break whenever the camera moves.

**The ball.** The detector also marks dozens of possible balls per frame: leaves,
floodlights, boots. Track players picks the real one by how it moves and shows only
that one, as a yellow ring (large enough to see even where the ball is a few pixels
wide). Where the detector missed the ball for a moment (at most half a second between
two detections), tracking fills in where it probably was, drawn as a dashed ring: on a
fast ball it may be a little off. Review the chosen ball and Enter show and judge the
filled-in position like a detected one. Without tracking, Studio shows only the confident candidates. The ball is found
best with tiled detection (Detection settings > Tiles), since a ball on
the far side is only a few pixels wide, and only on a camera that stays still.

White cones look like a ball to the detector. Tracking leaves out spots where possible
balls show up in nearly every minute of the playing time (90% by default), and the
cones you clicked for the field or the calibration: the ball is never chosen there,
though one rolling past is followed across. View > Show fixed ball spots draws them as
dashed red rings, and the status bar says how many there are, so one look shows whether
they are the cones. Tracking files made before this have none: run Track players again.

### Pitch area
Tell Studio where the pitch is, so people next to it are left out:
1. Analysis > Draw pitch area.
2. Click around the pitch, a little outside the lines, so that players on the touchline
   are inside. Use as many points as you need: wide-angle cameras bend straight lines.
   Backspace removes the last point, Esc cancels.
3. Press Enter, or click the first point again.

People whose feet are outside the area are now hidden (View > Show people off the pitch
shows them faintly), and Track players leaves them out. After changing the area, run
Track players again. Analysis > Clear pitch area removes it. The area is saved with the
clips, in the annotations file.

To adjust it instead of drawing it again: Analysis > Edit pitch area. Drag a point to
move it, double-click an edge to add a point there, right-click a point to delete it.
A point dragged past the edge of the picture stays on the edge, so points right at the
edge are easy to place. Zoomed in, holding it past the edge of the view moves the
picture that way, faster the further past you hold it. Esc when you are done.

If the camera was stopped and started again (for example a mast lowered at half-time to
change batteries), the next recording is aimed a little differently. Instead of drawing
its area again: open it, then Analysis > Take pitch area from another recording… and
pick the recording that has the area. Studio matches the two pictures and moves the area
accordingly; check it and adjust it if needed. On the command line:
`uv run openpitch area copy first-half.mp4 second-half.mp4`.

This works for a camera that stays where it is aimed (a fixed wide-angle camera). If it
sways on a tall mast in the wind, run Analysis > Measure camera motion once: Studio then
moves the area along with the picture, and Track players corrects for the sway (run it
again afterwards). When it is done, the status bar says how far the picture moved
under the area. On a camera that pans to follow play, the pitch moves too far in the
picture for this.

The command line has more settings, e.g. tiled detection for distant players:

```sh
uv run openpitch detect game.mp4 --help
uv run openpitch track game.mp4.analysis.jsonl
```

### Calibrate the pitch
Calibrating tells Studio where the camera stands, so that players and the ball get
positions on the pitch in meters. It needs no analysis and no GPU, and is saved with the
clips. Do it once per video (or per recording, if the camera was moved).
1. Analysis > Calibrate pitch. A panel opens on the right, and the clip list makes room
   for the picture until you are done (Ctrl+L brings it back). A panorama is shown as
   itself (the virtual camera is turned off).
2. Enter the pitch's size and its boxes: youth pitches are often smaller than the
   full-size defaults. A wrong size gives wrong distances. Pick a pitch you measured
   before from the Library list. Or press Measure on a map (also Analysis > Measure
   pitch on a map): open a screenshot of a satellite map with its scale bar, click the
   bar's two ends and type its length, then click the pitch's four corners. Wheel zooms,
   right drag pans, and a click on a placed point moves it. Then the markings show on
   the picture at their standard sizes. Club and youth pitches do not always keep them:
   where a box, the penalty spot, the centre circle or the goal is painted elsewhere,
   drag its small square onto the painted line (or type the size). Fitted markings turn
   white; Standard markings forgets them. Save in library keeps the size and the fitted
   markings under a name for every video filmed there, with the map picture and your
   clicks. Edit… next to the list (also Analysis > Pitch library) shows every saved
   pitch: change its sizes, markings, name or note, duplicate it, remove it, or Measure
   again on map, which opens its picture with the points where you left them (if the
   picture has moved, open it again and the points follow).
3. Pick a landmark on the small pitch diagram (a corner, where the halfway line meets a
   touchline, the centre spot, a corner of a penalty or goal area, a penalty spot...),
   then click exactly that spot in the video. Zoom in with the wheel to click
   precisely; drag with the middle or right button to move around. The next landmark is picked for you; pick another
   one on the diagram whenever you like. Clicking a landmark again replaces its point,
   or drag a point to move it: the camera is refitted as you drag, so the pitch lines
   follow and show when it sits right.
4. From 4 points on (5 for a camera Studio does not know), the camera is fitted. The
   pitch lines are drawn over the video in pink: if they lie on the real lines, the
   calibration is good. Each point shows a short pink line to where its landmark should
   be, and the list gives its error in meters and pixels. A point far off the others
   is usually the wrong landmark: select it in the list and press Delete (or Delete
   point), then click it again. The next row is selected, so Delete can be pressed
   again.
5. The panel also shows where the camera is: its height should match the mast or
   tripod. Done or Esc ends.

Use points spread over the part of the pitch you see, near and far, left and right;
points on one line are not enough. For a training on part of a pitch, that part's
landmarks are enough.

A camera in a wide FOV setting (Wide, Ultra Wide) bends straight lines, more towards
the edges of the picture. Studio fits that bending too, from the same points. It needs
about 8 points or more, spread right into the corners and along the edges of the
picture. The pitch lines then follow the curved lines in the video.

#### A small field on the pitch
Small-sided games are often played on fields marked with cones on a full-size pitch,
sometimes two side by side, each filmed by its own camera. Calibrate the camera on the
full-size pitch first, as above: its size from the map (the cones do not show on it)
and the landmarks of the part you see; half the pitch is fine. Then:
1. Tick **Small field on the pitch (cones)** at the top of the panel. It is greyed out
   until the camera is calibrated.
2. Pick a mark of the field on the diagram, as you see it from the camera: the near
   left corner is the cone nearest you on the left, and so on. Then click that cone in
   the video, at its foot. Do the four corners; the middles of the near and far sides,
   the centre and the goal posts help too.
3. With the four corners (or three marks across both sides), the field is measured:
   the panel gives its size and how far each cone is off. Its lines are drawn in cyan
   over the video. If you know its size, choose "Its size is known" and enter it; then
   two cones are enough.
4. **Pitch area from the field** sets the pitch area to the field and the **Area
   margin** around it (3 m by default), so detection and tracking leave out the other
   games next to it. A smaller margin leaves out substitutes and coaches standing close
   to the line, but keep enough for a throw-in. Where people stand closer still, edit
   the area afterwards (Analysis > Edit pitch area: drag a point, double-click an edge
   to add one) to pull it in just there. Track players again after changing it.

From then on the pitch view, heatmaps, thirds and the team shape are on the field.
The field's length is its longer side; for a field lying across the pitch, its far end
counts as its right end. Remove field goes back to the full-size pitch. The cones'
places are a little less certain on the far side (about a metre), so cones on both
the near and the far side give a better field than the near ones only.

View > Pitch view (Shift+P) shows the pitch from above with the players (in their
team's color once teams are assigned, see Teams below, with their track number) and the ball at the
playhead; people outside the pitch are faint. The ball's position is approximate: it is
right while the ball rolls, and too far away when it is in the air.

Positions from the video jitter, by a metre or more on the far side. When the pitch
view is open, Studio smooths every track in the background (about a minute for a half;
the status bar shows how far it is), and from then on shows the players where their
smoothed track was. Until then the caption says "raw positions until smoothed".
Changing the calibration smooths again.

On the command line: `uv run openpitch pitch calibrate`, `check` and `positions`
([commands.md](commands.md), "Calibrate the pitch and export positions").

### Teams
Studio can tell the two teams apart by their shirts, and find the goalkeepers and the
referee once you have shown it one of each. It needs a tracked analysis.
1. Analysis > Sample shirt colours. Studio looks at one picture per second of the
   playing time (a few minutes for a 4K half, no GPU needed) and remembers the shirt
   colours of everybody on it, next to the analysis. Tracking again later keeps them.
2. The boxes now have the colour of their team; people Studio cannot place (the
   referee, the goalkeepers, coaches) are grey. The pitch view uses the same colours.
3. Analysis > Mark teams (T), then click a person and pick who they are: a player, the
   goalkeeper or a substitute of team A or B, the referee, or someone else (coaches,
   spectators). Mark one player of each team first; then one goalkeeper of each team
   and the referee, which finds them for the rest of the half. A box that is wrong can
   be marked too: a mark always wins. Click a marked person again to remove the mark.
   T or Esc stops.

Substitutes and coaches wait at the line, often inside the pitch area. Once the pitch
is calibrated, Studio finds substitutes by themselves: someone in a team's kit who
stays off the playing area (the field, if there is one) is that team's substitute,
drawn in the team's colour, faded. A player taking a throw-in is off only for a moment.
Mark a substitute Studio missed as "substitute", never as "someone else": that would
teach "someone else" the team's colours. Coaches are "someone else".

A goalkeeper or referee mark carries on: where fog or shade make the shirt look like
the other team's along the same track, and to the track that starts right after and
close by when the track breaks. One mark near the start of a game often holds for long
stretches; mark again where it went wrong.

Once the pitch is calibrated, Studio also finds goalkeepers by themselves: whoever
stays in front of a goal is the goalkeeper of the team defending it, even where fog or
a kit close to the other team's hides it in the colours. Which team defends which goal
comes from the kick-off, or from a goalkeeper mark in that game.

Players are followed by tracks, and a track sometimes jumps from one player to another
when they cross; Studio notices when the shirt changes and splits the track there.

A mark holds for the part of the track it is on. After a track is lost (players
crossing), the new track is sorted by its shirt colour again, so marks spread over the
half do better than many marks at one moment: one player of each team, the referee and
the goalkeepers near the start, the middle and the end teach Studio their colours as
the light changes. Only one referee and one goalkeeper per team can be on at once.
Where more people look like one of them, Studio keeps the best fit and counts the
others as players. Analysis > Next team conflict (**Shift+T**) jumps to the next such
moment; mark who is who there with T.

Analysis > Name teams… names the two teams (the two kits) and sets the colour they are
drawn in. Usually the two kits are the same all day. On a tournament day the same kits
are worn by different teams from game to game, or the other team wears another kit: put
the cursor in a game's playing time and choose "Playing time only" to give that game its
own names or colours; outside it those of the whole video apply. An exported game
(below, "Export clips") takes them along.

Studio picks a colour from all the team's shirts, which fog or a low sun can wash out.
To take one player's instead, click a typical player in a clear stretch while marking
teams (T) and choose "Draw … in this player's shirt colour". In a game with its own
entry for that team, the colour is the game's.

Marks are saved with the clips, and work for every coach who has the analysis and the
colours. On the command line: `uv run openpitch teams` ([commands.md](commands.md),
"Who is in which team"), which also names the teams and sets their colours.

### Team shape
Analysis > Team shape (**Shift+H**) opens a panel that sums up how each team played
over a stretch of time. It needs a tracked analysis, the pitch calibration and the
teams (above).
1. Pick the time: all the playing time, one period, one clip, or from the In mark (I)
   to the playhead.
2. Compute. The first time after opening a match, Studio smooths the players'
   positions first, in the background, about a minute for a half (the panel shows how
   far it is; opening the panel starts it, so it is often done by the time you press
   Compute). After that, Compute takes a second or two, and marking people with T
   updates the numbers by itself.
3. The panel shows a heatmap per team and per goalkeeper (pick whose) on the pitch,
   far touchline at the top, and for each team:
   - the players seen on average (more than are on the pitch means people were put in
     the wrong team);
   - the mean width (across the pitch) and depth (along it) of its shape, and its
     centroid;
   - the hull area: the area inside the outermost players, and how often it was under
     300 m² (a circle about 20 m across), that is, how often the team bunched up; and
     the spread, the players' mean distance from their centre;
   - the side it defends, from where its goalkeeper was, and its time in its own, the
     middle and the attacking third.

Below, a plot shows the hull area (or the spread, width or depth) of both teams over the
chosen time, in their colours, with the 300 m² line. A red line marks where the
playhead is; click the plot to go to that moment and watch it. Players hidden in a
crowd are sometimes missed, so when a team bunches up its hull reads a little small.

The numbers are about the team, not single players: a player's track is lost whenever
players cross, so who ran how far needs more work. On the command line:
`uv run openpitch shape` ([commands.md](commands.md)), which also writes CSV files and
the heatmaps as pictures.

### Label the ball
Labels are the ground truth that tell how well detection and ball selection work on
your footage (and, later, what a model trains on). Analysis > Label the ball (**B**):
- **Zoom in on the far side first** when the ball is small (mouse wheel over it, or
  Ctrl+=), then click: a far ball is only a few pixels of the whole picture. While you
  label, the view follows the ball you clicked; drag with the middle or right mouse
  button to look elsewhere, Ctrl+0 shows the whole picture again.
- **Click the ball.** Studio saves it and moves on half a second, to a frame the
  detector looked at (with "Every 2nd frame" it skips the others). A click near one of
  the detector's ball boxes takes that box exactly. The caption says "not analyzed" on a
  frame the detector skipped: a label there still trains, but `openpitch eval` cannot
  score it.
- **N** only if there is no ball in the picture (out of the picture, a break with no
  ball in view). A ball hidden behind a player is not "no ball": skip the frame.
- **Enter** accepts the ball Studio chose (after Track players), if it is right.
- **Backspace** clears the frame, **Esc** or **B** ends.

**Your labels on the timeline:** expand the marks (the triangle at their left, or View >
Marks in layers) to see a lane each for ball labels (green), "no ball" (dark grey), "not a
ball" (red) and spare balls (yellow); hovering a tick says what it is and whether you
clicked it (manual) or confirmed Studio's choice (verified). **L** / **Shift+L** go to
the next / previous label of any kind, **Alt+L** / **Alt+Shift+L** to the next /
previous "no ball" only, and the status bar says which label it is ("label 12 of 220:
no ball (manual)"). They work while labeling: jump, then click the ball, press N, or
Backspace to clear a wrong label.

**Faster, after Track players:** Analysis > Review the chosen ball shows Studio's chosen
ball in 40 frames at once, each as a close-up from the full-resolution video. **Click**
a close-up where the box is on the ball (green frame), **right-click** one where it is
not a ball (red cross), then Save: the first are labeled as the ball, the second as "not
a ball" (the hard cases, worth the most for training later). Close-ups left unmarked are
saved as nothing, so a guess never ends up in the labels (they are not shown again until
you reopen the review). When most are right, mark the wrong ones and press **Mark the
rest as ball**. Clicking again undoes a mark. The next 40 follow. Frames marked "not a
ball" are left for clicking the ball in them.

**Spare balls** (by the touchline, behind a goal): **Shift+click** or **middle-click**
the close-up (yellow, "spare"). It is a ball, just not the one in play: `openpitch
eval` counts the choice as wrong, and training (`openpitch train`) learns it as a ball,
so the detector keeps finding balls and the tracker learns to choose. Do not
right-click spares: "not a ball" would teach the detector that a ball is not one.

A few hundred frames, spread over different parts of the game, are enough to measure.
Labels are saved in `game.mp4.labels.jsonl` next to the video (or in the data folder).
They hold positions only, no pictures. Then, on the command line:

```sh
uv run openpitch eval game.mp4.tracks.analysis.jsonl
```

prints how often the detector found the ball and how often the chosen ball was right:
in all, where it was detected, and where tracking filled it in between two detections
(the dashed ring). The filled-in ones are split by the two ends of their gap: at one spot
(the path rested on something, and the fill sits there too) or apart (the ball moved; a
wrong fill with your label at one end means the ball was kicked during the gap). Add
`--frames` to list every frame where the chosen ball was wrong,
with its time on the timeline: the ball chosen elsewhere, chosen when you labeled no
ball, or not chosen at all, and whether the detector had found it (then ball selection
picked the wrong candidate) or not. Look at those frames to check your label first.

### Labeling your first match
1. Open the video (for DJI cameras the `.MP4`; the `.LRF` next to it makes it play
   smoothly).
2. Mark the playing time (I at kick-off, O at the whistle, then P), so the warm-up and
   half-time are left out.
3. Draw the pitch area (Analysis > Draw pitch area), along the bottom of the boards or
   fences around the pitch, so that lights and people beyond them are left out. Draw it
   before detecting: tiled detection then only covers the far part of the pitch.
4. Analysis > Detection settings: *Tiles* and *Every 2nd frame*. Then Analysis > Detect
   players. A half takes a few hours on a laptop GPU; you can cancel and continue later,
   or run it on the command line instead:
   `uv run openpitch detect game.mp4 --stride 2 --periods auto --tile-area auto`.
   Studio continues a run
   with the same settings either way.
5. When detection is done, tracking and the choice of the ball follow on their own (on
   the command line: `uv run openpitch track game.mp4.analysis.jsonl`). The yellow ring
   is the ball Studio chose.
6. Analysis > Review the chosen ball: judge pages of 40 close-ups, a few seconds each to
   load. Ten pages make a good first set.
7. Analysis > Label the ball (B) for frames the review cannot cover: where Studio chose
   nothing or the wrong thing. Click the ball, or N if there is none.
8. Measure: `uv run openpitch eval game.mp4.tracks.analysis.jsonl`.

## Privacy
Footage of youth teams shows minors. Analysis files hold the positions of every person
in the video, and annotations may name players: share them like the footage itself.
The same goes for labels.
