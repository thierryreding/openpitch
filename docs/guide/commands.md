# OpenPitch commands

Everything Studio does, and some checks it does not show yet, is also a command:
`uv run openpitch --help` lists them, `uv run openpitch COMMAND --help` explains one.
This page covers the checks that help before and after an analysis. How they work is in
the design docs linked from each section.

## Check a folder of recordings
```sh
uv run openpitch footage "path/to/session"            # a folder, searched recursively
uv run openpitch footage left/ right/ --json          # the full result as JSON
```
Shows, per camera, each recording with its start, length, resolution and frame rate,
codec and, for DJI cameras, the FOV setting and stabilization. Files a camera split a
long recording into are shown as one recording. With two cameras it pairs the
recordings made at the same time and says how much later the second one started.

Read the warnings before analyzing or stitching:
- **mismatch**: the two cameras of a pair were not in the same mode. Stitching needs
  the same resolution, frame rate and FOV on both.
- **several partners** / **no partner**: a camera was stopped or started on its own.
- **settings**: an FOV setting without a lens profile (use Standard (Dewarp)), or
  stabilization on (turn it off on a tripod or mast).

See [design/video.md](../design/video.md), "Checking footage".

`openpitch probe VIDEO` shows a DJI recording's exposure (ISO, shutter, white balance;
of a joined file, read from its camera data sidecar) and warns when it changed during the
recording, or when the shutter was slow or ISO high for a while. Which settings to use,
and how to check them at the pitch: [recording.md](recording.md).

## Join a recording the camera split
```sh
uv run openpitch join Links/X_0005_D.MP4 Links/X_0006_D.MP4   # the parts, in order
uv run openpitch join Links/X_0005_D.MP4                      # finds the parts after it
uv run openpitch join Links/X_0005_D.MP4 --remove-parts       # then delete the parts
uv run openpitch join Links-20261212-1628.mp4 --remove-parts  # later
uv run openpitch join A.MP4 B.MP4 -o half1.mp4 --no-proxy
```
A camera splits a long recording into files of 16 GiB (about 28 minutes at 4K60). Join
them before anything else: `openpitch footage` shows the files of each such recording
and the `openpitch join` command for them. The joined file goes to the folder above the
camera folder, named after it and the time the recording started (local time): the
parts in `Links/` become `Links-20261212-1628.mp4` in the match folder, one file per
camera. `-o` chooses another name. An existing file is never overwritten.

Nothing is re-encoded: it takes as long as copying the files (under a minute for a
19 GB half on a fast USB SSD) and needs that much free space. The DJI `.LRF` proxies
are joined too (`Links-20261212-1628.lrf`), and the parts' pitch area and events are
copied into the joined file's annotations if it has none yet. The camera's data tracks
(DJI: exposure, camera clock, debug data, about 350 MB per hour) go into
`Links-20261212-1628.mp4.camdata` next to it, with the parts' own tags: keep it with the
video as part of the archive; it is never uploaded or shared.

The joined file is the archive ([0036](../decisions/0036-joined-recordings-are-the-archive.md)).
`--remove-parts` deletes the parts and their proxies, after asking (`--yes` does not ask),
and only once the parts are the files that were joined (fingerprints), the joined file
and its sidecar hold every packet joined from them, and the joined file reads to its
end; a camera folder left empty is removed. Joins made before 0036 have no sidecar and
are refused: join their parts again.

It refuses files that do not continue each other (another mode, or a gap in time);
`--force` joins them anyway. See [design/video.md](../design/video.md), "Multi-segment recordings".

## Split a recording into games
```sh
uv run openpitch clip day.mp4 --period 1 -o "game 1.mp4"    # playing time 1
uv run openpitch clip day.mp4 --period 2 --period 3 -d games/
uv run openpitch clip day.mp4 12:30-13:15                  # any range
uv run openpitch recode "game 1.mp4" --carry               # a smaller game, with its data
uv run openpitch recode "game 1.mp4" --crop 16:9 --carry   # cut to the pitch, in 16:9
uv run openpitch clip --carry "game 1 small.mp4"           # an export made earlier
```
`clip` copies a range without re-encoding (it starts and ends on keyframes, so it can be
up to a keyframe interval longer on each side). With `--period N` the range is playing
time N: on a tournament day where one recording holds several games, mark each game
as playing time, analyze the whole recording once, and export the games.

Each exported file gets the recording's data for its range, as its own files next to
it: the annotations (pitch area, calibration, field, the teams named as in that playing
time, the events and team marks inside it), the detections and tracks, the shirt
colours, the labels and the camera motion, moved to the file's timeline. It has
everything the recording had for that game: open it in Studio, or run `pitch
positions`, `shape` or `teams show` on it, without detecting again. The analyses say
which recording file and range they were cut from. `--no-carry` exports the video
alone.

Files the export has already are kept; `--force` replaces them (annotations and labels,
which a person made, are kept under another name, never deleted). Changes made on the
recording later reach an exported game only when it is exported again.

`--carry FILE` gives the data to a file exported before, or to a recode of one (`clip`,
then `recode --height 1080`): it follows the file's lineage to the nearest file whose
data is at hand next to FILE (or next to VIDEO when given), scaling pixels to a recode's
size. `recode --carry` does the same right after recoding. `recode` alone writes only
the video, since a recode of a whole recording would copy all its analyses. See
[design/video.md](../design/video.md), "Clip export".

`recode --crop 16:9` cuts the picture down before scaling: around the video's pitch area
(drawn, taken over or made from the field), with room above the far side for a
person's head (from the calibration, else estimated), a margin, and grown to 16:9. A 4:3
camera on a mast mostly films sky, trees and the ground in front of it; without them a
1080p game shows the players about twice as large. `--crop-fit width` keeps the
picture's whole width and only cuts above and below. `--crop X,Y,W,H` gives the
rectangle in the video's pixels (even numbers). The command prints the rectangle, and
says how much of the pitch area is cut when it does not fit. The crop is recorded in
the output's lineage, so `--carry` (now or later with `clip --carry`) moves the data
onto it: boxes outside the crop are dropped, boxes and the pitch area cut by its edge
are clipped, and the calibration stays the same camera. A camera profile still applies
to the cropped file.

## Share a game with its data
```sh
uv run openpitch pack "game 1.mp4"               # game 1.mp4.opk beside it
uv run openpitch pack "game 1.mp4" --embed       # game 1_data.mp4, the pack inside
uv run openpitch unpack "game 1.mp4"             # the pack beside it, else inside it
uv run openpitch upload --folder Cup "game 1.mp4"            # the video and its pack
uv run openpitch upload --folder Cup --embed "game 1.mp4"    # one file
uv run openpitch upload --folder Cup --no-data "game 1.mp4"  # the video alone
```
A game's data files are large (a 15-minute 4K game's tracks file is about 80 MB). A
data pack holds what a coach needs to watch it: the annotations, the tracked players
and ball (boxes rounded to half a pixel) and their shirt colours, compressed, about 2
MB a game. Untracked detections (most of a tracks file), labels and camera motion are
left out. Studio unpacks a pack when it opens a video with no data of its own, and
`unpack` does the same: the usual files are written next to the video, and the pack
is never changed. Unpacking keeps files the video has already; `--force` replaces
them (its annotations are kept under another name).

A pack beside its video belongs to it by fingerprint, and is refused for another
video. `--embed` writes a copy of the video (stream copy, same format) with the pack
inside it: an attachment in MKV, a box of its own at the end of an MP4, which players
skip. The copy is a new file with a lineage step (`embed`) back to the plain video, so
data made on it maps back to the video it was copied from. Tools that rewrite MP4s
may drop the box; the video still plays.

`upload` sends each video's pack along by default (made in OpenPitch's cache folder,
so nothing is written next to the video), the copy with the pack inside with
`--embed`, and the video alone with `--no-data`. A video with no data goes alone, with
a note. A pack made again from the same data is the same file, so uploading it again
is skipped; a copy with the pack inside is new each time, so uploading it again needs
`--replace`. See [design/sharing.md](../design/sharing.md).

## How far the camera moved
```sh
uv run openpitch motion game.mp4                 # measure (needs the cv extra), then summarize
uv run openpitch motion game.mp4 --summary       # summarize the motion measured before
```
Studio's Analysis > Measure camera motion and `openpitch motion` measure how a camera
on a tripod or mast moved. The summary says how far the worst point of the pitch area
(or of a grid over the picture, if no area is drawn) moved from the first frame: the
median, the high percentiles and the maximum with its time, and per 5 minutes. A few
pixels is the measurement's own noise. A small change between measured frames next to
a large displacement means the camera drifted slowly; a large one means it swayed.
New references are knocks or re-aims: check the pitch area at their times.
The summary ends with the largest jolts: the sudden moves between two measured frames,
at their times in the video, at least 3 s apart (`--jolts N` lists more). A ball hitting
the mast, or someone knocking it, shows up there.

See [design/pipeline.md](../design/pipeline.md), "Camera sway".

## Calibrate the pitch and export positions
```sh
uv run openpitch pitch landmarks --length 64 --width 45 --box 12x26 --six 4x12
uv run openpitch pitch calibrate game.mp4 --length 64 --width 45 --box 12x26 --six 4x12 \
    -p corner_far_left=812,402 -p corner_far_right=3010,398 -p halfway_far=1915,380 \
    -p centre=1920,620 -p left_box_far=1180,470 -p @-20,-15=1400,900
uv run openpitch pitch check game.mp4
uv run openpitch pitch positions game.mp4.analysis.jsonl --csv positions.csv
uv run openpitch pitch far-ball game.mp4.tracks.analysis.jsonl
```
`landmarks` lists the named points of a pitch of that size (meters from the centre
spot, x to the right end as seen from the camera, y to the far touchline). Studio's
Analysis > Calibrate pitch is easier for clicking them; `calibrate` takes them on the
command line: each `-p NAME=X,Y` is a landmark and its pixel in the first frame
(`--frame N` for pixels read on another frame, mapped through the motion file), `-p
@MX,MY=X,Y` a point at a position in meters (a cone). `--add` adds to the saved points,
`--dry-run` only prints. The sizes default to a full-size pitch; enter those of the
pitch you play on.

`far-ball` checks ball selection without labels: it lists where the chosen ball was
more than 12 m (`--far`) from every tracked player, longest first, with the time in the
video (Ctrl+G in Studio), the playing time, the ball's place on the pitch and how far it
moved. A ball that stays put at the same place in several games is likely a cone or a
spare ball; one that moves tens of meters in seconds is likely in the air (its ground
point is guessed from the box's bottom). The summary (share of frames, seconds in all)
compares two tracking runs; `--json` prints it all.

The lens is found by itself:
- the cylinder of a stitched panorama;
- a known camera (DJI Osmo Action 6 in Standard FOV);
- a fisheye whose focal length and distortion are fitted too, for a DJI camera in a
  wide FOV setting (Wide, Ultra Wide), or with `--fisheye`;
- otherwise an unknown rectilinear lens whose focal length is fitted.

`--profile` or `--focal` give the lens instead. Fitting the distortion needs points all
over the picture, edges and corners included. The output shows where the camera
is (its height is a good plausibility check) and, per point, how far off it is in
meters on the ground and in pixels: a point far off the others is usually a wrong
landmark or a wrong pixel. `check` shows the saved calibration again, fits it afresh
and, for a rectilinear lens, compares it with a plain homography.

### A small field on the pitch
```sh
uv run openpitch pitch field game.mp4 -p corner_near_left=410,2210 \
    -p corner_far_left=1290,1405 -p corner_near_right=2950,2240 -p corner_far_right=2400,1410
uv run openpitch pitch field game.mp4 -p corner_near_left=410,2210 \
    -p corner_near_right=2950,2240 --size 40x25 --area
uv run openpitch pitch field game.mp4 --remove
```
For a small-sided game on a field marked with cones on a full-size pitch: calibrate
the camera on the full-size pitch first, with its size from the map and the landmarks
of the half you see (`calibrate`, above). Then `field` places the field played on:
each `-p NAME=X,Y` is one of its marks and its pixel, named as you see it from the
camera: `corner_near_left`, `corner_far_left`, `corner_near_right`, `corner_far_right`,
`halfway_near` and `halfway_far` (the middles of the near and far sides), `centre`,
and the goal posts `left_post_near` and so on (`--goal-width`, 5 m by default). With
the four corners (or three marks across both sides), the field's size is measured;
with `--size LxW`, two marks are enough. It prints the size, where the field lies on
the pitch and how far each mark is off: a mark far off the others is usually a wrong
name or pixel. `--area` also sets the pitch area to the field and `--margin` meters
around it (3 by default).

From then on, positions, the pitch view and the team shape are on the field: its size,
its goals, its thirds. The field's length becomes its longer side, and its right end
is the one to the right as seen from the camera (the far one, for a field lying
across the pitch). `--remove` goes back to the full-size pitch. See
[design/calibration.md](../design/calibration.md), "A field on the pitch".

### The pitch's size
```sh
uv run openpitch pitch measure --scale 1630,1012:1742,1012=20 \
    -c 212,180 -c 1402,166 -c 1418,948 -c 228,962 \
    -m penalty_depth=212,400:420,398 --save "home ground" --note "map, autumn"
uv run openpitch pitch library list
uv run openpitch pitch library add "away ground" --length 64 --width 45 --box 12x26
uv run openpitch pitch calibrate game.mp4 --pitch "home ground" -p ...
```
`measure` takes the pitch's size from a satellite map picture (a screenshot with the
map's scale bar in it): `--scale` is the pixels of the scale bar's two ends and its
length in meters, `-c` the four corners where touchlines and goal lines meet, in any
order, and `-m` other distances (`penalty_depth`, `penalty_width`, `goal_area_depth`,
`goal_area_width`, `penalty_spot`, `circle_radius`, `goal_width`). It prints the size
with its error, the four sides and how far each corner is off square. A large angle
means a wrong click. Zoom the map in as far as the whole pitch still fits: the longer
the scale bar in pixels, the better. Studio's Tools > Measure pitch on a map does the
clicking.

`--save NAME` keeps the size in your pitch library, a file in the user data directory
(`library list` shows where). It names places, so keep it out of the footage folders
and out of any repository. `library add` takes a size you know (taped, or from the
club), `library rename OLD NEW` renames one, `library remove` drops one. Every command that takes a pitch size takes
`--pitch NAME`, and the size options change it. Markings you did not measure are the
full-size ones, scaled down on a small pitch: measure the boxes too when the map shows
them.

`positions` puts every detection of an analysis on the pitch, through the video's
calibration and its motion file: a summary, or with `--csv` one row per detection
(frame, pts, time, track, class, team and role (from `openpitch teams`), x, y in
meters, and flags: `approximate` for the ball, whose box bottom is on the ground only
when it rolls; `outside` for positions more than `--margin` meters outside the pitch).
Positions are never stored: calibrate again and run it again.

See [design/calibration.md](../design/calibration.md).

## Who is in which team
```sh
uv run openpitch teams sample game.mp4.tracks.analysis.jsonl
uv run openpitch teams show game.mp4.tracks.analysis.jsonl
uv run openpitch teams mark game.mp4 --analysis game.mp4.tracks.analysis.jsonl \
    --track 12 --frame 4200 --team 0
uv run openpitch teams mark game.mp4 --frame 9000 --box 1999,1259,2020,1322 --role referee
uv run openpitch teams name game.mp4 --team 0 --label Home --color "#1030a0"
uv run openpitch teams name day.mp4 --team 0 --label "Blue 2" --period 3
uv run openpitch teams name day.mp4 --team 1 --color "#20a040" --period 3
uv run openpitch teams mark game.mp4 --frame 9000 --box 80,1210,110,1290 --team 1 --role substitute
uv run openpitch teams show game.mp4.tracks.analysis.jsonl --csv teams.csv
uv run openpitch teams check game.mp4.tracks.analysis.jsonl
```
`sample` decodes one keyframe per second of the playing time (`--every` for fewer) and
saves the shirt colours of the people on it next to the analysis (`game.mp4.colors.jsonl`):
a few minutes for a 4K half, CPU only, and it continues where it stopped when
interrupted. Tracking again with other settings keeps the samples.

`show` sorts the tracks by shirt colour into two teams, and lists the classes with their
shirt colour, how many tracks each has, and the marks. Without marks the larger team is
team 0, and goalkeepers and referees count as other. A mark tells it who someone is:
`--team 0` or `1` for a player, `--role goalkeeper` or `--role substitute` with a team,
`--role referee`, or `--role other` (coaches, spectators). One player of each team names the teams; one goalkeeper or referee finds
the others in the same colours; and a mark always wins on the part of the track it is
on (tracks that change person midway are split where the colours change). Marks go into
the video's annotations, as the box at that frame, so they survive tracking again.
`unmark VIDEO ID` deletes one. `--csv` writes every track segment: frames, times, team,
role, confidence, and whether a mark set it.

There is one referee and one goalkeeper per team at a time. When more tracks look like
one of them at once, the ones that fit best keep the role, and the others become a
player (or other) for that time. `check` lists those moments, with the time as on
Studio's timeline, the frame, and which tracks were involved. A mark on the right person
there settles it. `--referees 3` allows assistant referees; `--referees 0` and
`--goalkeepers 0` turn the limits off (on `show` too).

Substitutes wait at the line in their team's kit. On a calibrated pitch, a track sorted
into a team whose feet stay more than 1 m off the playing area (the field, if there is
one) most of the time is that team's substitute; a player taking a throw-in is off only
briefly. A substitute's mark corrects that person only: it teaches no colours, since
the shirt is the team's. Marking a substitute in the team's kit as other would teach
"other" the kit's colours.

A goalkeeper's or referee's mark carries on: along its track where the shirt's colours
change (fog, shade), and to the track that starts within 2 s and 3 m of where the
marked one ended (a track break), until the next mark. `show` lists these carried
segments and counts the substitutes found by position.

On a calibrated pitch, goalkeepers are also found by where they stand: someone who
spends at least 20 s, 70% of it in front of one goal (the fifth of the length nearest
the goal line, in the middle of the width), is the goalkeeper of the team defending
that goal, whatever their shirt looks like. Which team defends which goal comes from a
goalkeeper mark in that playing time, else from the kick-off, when each team stands in
its own half. A playing time recorded without its kick-off needs one goalkeeper mark.
A goalkeeper found this way teaches no colours, and marks and carried marks come first.
`show` counts them.

`name` sets a team's name and drawing colour. Team 0 and 1 are the two kits: on a
tournament day, where the same kits are worn by different teams from game to game, or
the other team wears another kit, `--period N` names or colours a team in playing time
N only (an empty `--label` or `--color` removes it there).

`openpitch pitch positions` fills its `team` column, and adds `role`, once there are
colour samples.

See [design/pipeline.md](../design/pipeline.md), "Team assignment".

## The team shape over a time range
```sh
uv run openpitch shape game.mp4.tracks.analysis.jsonl
uv run openpitch shape game.mp4.tracks.analysis.jsonl --period 2 -o half2
uv run openpitch shape game.mp4.tracks.analysis.jsonl --clip press --no-png
uv run openpitch shape game.mp4.tracks.analysis.jsonl --from 600 --to 900
```
Needs the pitch calibration and the colour samples (see the two sections above). The
range is the playing time marked in Studio, or the whole analysis if none is marked.
`--period N` takes one period, `--clip` one clip (its title, number or id), and
`--from`/`--to` cut the range in seconds (as in the `time` column of `pitch positions`).

Positions are smoothed per track first, so the jitter of distant boxes does not count.
For each team, the output shows the centroid of its players, the mean width and depth
of their shape, the mean area of its convex hull (the area inside the outermost
players) and how often it was under 300 m² (bunched up), the spread (the players' mean
distance from their centre), and the share of time in the left, middle and right thirds (as seen
from the camera). Goalkeepers are not part of the shape. When a team's goalkeeper is
known, the side it defends is shown too. Files, next to the analysis unless `-o PREFIX`
says otherwise:
- `PREFIX.summary.csv`: one row per class (`0`, `1`: the teams' players, `0g`, `1g`:
  their goalkeepers), with the defensive and attacking thirds when the side is known;
- `PREFIX.series.csv`: the shape every `--step` seconds (0.2 by default), with the hull
  area and the spread;
- `PREFIX.heat.csv`: seconds spent per cell of `--cell` meters (1 by default);
- `PREFIX.0.png` and so on: the heatmaps over the pitch, unless `--no-png`.

See [design/pipeline.md](../design/pipeline.md), "Smoothed positions" and "Team shape".

## Compare two analyses
```sh
uv run openpitch compare game.mp4.analysis.jsonl game.mp4.tracks.analysis.jsonl
uv run openpitch compare old.tracks.analysis.jsonl new.tracks.analysis.jsonl --json
```
Both files must be analyses of the same video. The report shows the settings of both
runs side by side (a `*` marks what differs), people and ball candidates per frame
(on the pitch area too, if one is drawn), and for tracked runs where the chosen balls
agree. Where they do not, it lists the largest clusters, e.g. "180 frames over 47 s at
(2679, 1843) from 20:09, still": jump to that time in Studio to see who was right. A
still spot is often a leaf or a light taken for a resting ball. "had a candidate
there" means both runs detected the thing and only chose differently.

See [design/pipeline.md](../design/pipeline.md), "Comparing two analyses".

## Track players and choose the ball
```sh
uv run openpitch track game.mp4.analysis.jsonl
uv run openpitch track game.mp4.analysis.jsonl --fill-gap 0 -o /tmp/nofill.analysis.jsonl
```
Studio runs this after detection; on the command line it writes
`game.mp4.tracks.analysis.jsonl` (or `-o`). It prints how many frames have a chosen
ball, e.g. "ball: in 81000 frames (21000 interpolated), 900 segments". The detector
misses a small, fast ball now and then; where it was missed for at most half a second
between two detections of one ball path, the position is filled in (interpolated).
`--fill-gap SECONDS` changes that limit, `--fill-gap 0` turns it off.

A ball in the air may show above the pitch area, but a lens flare in the sky or a
bright spot on the fence behind it shows there too. Such a spot keeps coming back,
while the ball passes once, so above the area a candidate is not taken where
candidates showed up in 3 other frames within 30 s (`--air-hits N`; `--air-hits 0`
turns the test off).

Cones look like a ball too, and they stay put all day. A spot where candidates show up
in at least 90% of the playing time's minutes (`--fixed-share`, 0 turns it off; it needs
5 minutes of playing time) is a fixed object, and so are the cones clicked for the field
or the calibration: the ball is never chosen there, and a ball rolling past one is
followed across it. The output says how many there are; Studio shows them (View > Show
fixed ball spots). `openpitch pitch far-ball` shows what is left far from the players.

Leaves and lights stay at one spot too, more briefly. A candidate at a spot where
candidates show up in at least 10% of the frames within 5 s is static: it may continue
a ball path that came to rest there, but never starts one. Weights trained on your own
footage (below) find far fewer of those, so with them the share is 50%: otherwise a
ball lying still for a moment would count as static. `--static-share` overrides both.

See [design/pipeline.md](../design/pipeline.md), "Ball".

## Train the detector on your footage
```sh
uv run openpitch train day1.mp4 day2.mp4 --hold-out match.mp4 --dry-run   # what it would learn from
uv run openpitch train day1.mp4 day2.mp4 --hold-out match.mp4 --name ball-1
uv run openpitch detect day3.mp4 --weights ball-1                           # use the new weights
uv run openpitch data training                                              # sets, weights, pictures
```
`train` fine-tunes the detector (people and ball, as it runs today) on recordings that
have been tracked (Track players). It learns from:
- the balls you labeled in Studio, and the ones you accepted in Review the chosen ball;
- the tracker's chosen ball where its confidence is 0.35 or more (`--conf`), at most
  one frame a second of play (`--per-second`), spread over the playing time;
- frames you labeled "no ball" and candidates you rejected, as what is not a ball;
- the people the base model found (from 0.5), so it does not forget them.

Some of the larger balls (near the camera) are scaled down to the size of a ball at the
far side, where the detector struggles most.

Held-out recordings (`--hold-out`) are not trained on. After training, their labeled
frames are detected with the base weights and with the new ones, and both are scored:
how often the ball is among the candidates, how often the most confident candidate is
on it, how confident the detector is there, and how often a frame without a ball still
gets a confident candidate. Only hand-labeled frames are scored, so label a few
hundred frames of a held-out recording first.

To practise, start with `--dry-run`: it reads the analyses and labels and says what the
set would hold per recording, without a GPU, in about half a minute. Then hold out a
whole recording, never part of one (neighbouring frames are near copies):
- **A whole day** shows whether weights trained on other days work in other light.
- **A whole camera** (train on one camera, hold out a recording of the other) shows
  whether they carry over to a camera they never saw.
If the held-out score is not better than the base weights', the new weights are not
worth using on such footage; adding that day's recordings and training again usually
helps more than training longer.

Training needs the gpu extra and takes hours (`--epochs`, default 30). The pictures are
cut from the videos into the cache while it runs and deleted afterwards
(`--keep-images` keeps them; `openpitch data training --clean-pictures` deletes kept
ones). The weights and a model card (what they were trained on, by fingerprint, the
camera models, the held-out scores, the license) go to the user data directory's
`models/`. Pictures and weights are never uploaded; the weights are AGPL-3.0, derived
from the base weights, and were made from footage that may show minors, so sharing them
is a decision of their owner. See [decisions/0027](../decisions/0027-fine-tuning-the-detector-locally.md)
and [design/models.md](../design/models.md).

## Look at a panorama through a virtual camera
```sh
uv run openpitch view pano.mp4 --at 12:30 -o view.jpg                  # straight ahead
uv run openpitch view pano.mp4 --at 12:30 --yaw -50 --yaw 0 --yaw 50 -o view.jpg
uv run openpitch view pano.mp4 --at 12:30 --panini -o overview.jpg     # the whole width
```
A panorama watched whole bends the near touchline into a V. `openpitch view` writes a
still of it as a normal camera would show it: `--yaw` degrees to the right of straight
ahead (negative: left; 0 is halfway between the two cameras), `--pitch` degrees up
(default −8, as in Studio, which frames the pitch from a mast), `--fov` the width of the view in degrees
(default 80), `--size` the picture size (default 1920x1080). Several `--yaw` write one
still each, named `view_yaw-50.jpg` and so on. `--panini` shows the whole width at
once in a projection that keeps the touchlines and people natural.

It works on the stitched video, on clips and recodes of it, and on a stitch still
(`.jpg` with its `.stitch.json`). A view that would leave the panorama is turned back
inside it; the still's line says the view used. Studio shows the same views while
playing: View > Virtual camera ([studio.md](studio.md), "Watch a panorama").

See [design/panorama.md](../design/panorama.md), "Virtual camera".

## Stitched again: keep the marks
```sh
uv run openpitch carry pano.mp4 pano-strict.mp4    # playing time, clips, team names
```
A panorama stitched again from the same recordings, with another crop, profile or
geometry model (`--geometry` of the first one), is a new file to OpenPitch. `openpitch
carry` copies the first one's events (the playing time with its team names, clips,
moments) and team names onto it, moved to its timeline. The pitch area, the calibration
points and a field go through both panoramas' geometries, and the calibration is fitted
again (the output says how well, before and after). It refuses two panoramas of other
recordings or another sync. A camera's file joined again from the same pieces counts as
the same recording; with a panorama from before stitches recorded the pieces, the
second camera is recognised by the sync, and a note says so. Team marks, camera paths
and the analyses stay behind: run detection on the new one. The new panorama's
annotations are kept unless `--force` (then renamed, never deleted).

## Let the camera follow the action in clips of a panorama
```sh
uv run openpitch follow pano.mp4 --all                 # every clip (not playing time)
uv run openpitch follow pano.mp4 --clip "Goal" --clip 3
```
Gives clips of a panorama a camera path that follows the ball, from the panorama's
tracking (`openpitch detect` then `openpitch track`; `--analysis` picks another tracked
file). Where the ball is lost, the camera follows the players near where it was last
seen, and after 2 s all players on the pitch. It zooms from 50 to 90 degrees with how
spread out those players are, and only moves when the action leaves the middle of the
picture, so it does not wobble. `--clip` takes a clip's title, its number in time order
or the start of its id. `--dead-zone` (default 0.3 of half the picture) and `--smooth`
(default 1 s) change how calm the camera is.

The paths are saved in the panorama's annotations file as suggestions: review them in
Studio ([studio.md](studio.md), "Camera paths on clips"). Running it again replaces only
paths nobody reviewed; a confirmed or hand-made path stays.

To export clips marked in Studio, `openpitch clip pano.mp4 --clip "Goal" --clip 3`
(title, number in time order or the start of the id). A clip with a camera path is
rendered through it as a normal 1920x1080 H.264 video (`--size` for another size,
`--no-render` to copy the whole panorama instead); the others are copied as usual.

## Tidy up the files of a video
```sh
uv run openpitch data status "path/to/session"                  # what there is; writes nothing
uv run openpitch data move-back "path/to/session"               # data directory -> next to the videos
uv run openpitch data clean "path/to/session"                   # delete what is no longer needed
uv run openpitch data compact "path/game.mp4"                    # its annotations and labels
uv run openpitch data compact "path/game.mp4.annotations.jsonl"  # one file
```
`data status` lists, per video, its files next to it, in the data directory and in the
cache, with sizes: which copy is used, copies next to the video that are behind the one
in the data directory or differ from it, how many lines of the annotations and labels
are history, and what can be cleaned (for example the analyses of the parts of a joined
file). Files in the data directory whose video is not in the folder are listed as
"video not found here": the video may be on another disk, so they are never cleaned.

When a video's folder could not be written (a camera card, a disk mounted read-only),
its clips and labels went to the data directory, and they stay there after the folder
can be written. `data move-back` moves them next to their videos, where they travel
with the footage; a file already there is replaced only if it is an older version of
the one moved (`--force` replaces it anyway and keeps it as `.bak`). `--dry-run` lists
what it would move.

`data clean` deletes machine output that can be made again and is no longer needed,
such as the analyses and caches of the parts of a joined recording. It lists the files
with their sizes and asks first. It never deletes clips, labels or videos.

Annotations and labels files keep every change: each move of a clip, each pitch area,
each suggestion a later run replaced. `data compact` rewrites them to what they say now
and keeps the old file as `game.mp4.annotations.jsonl.bak` (`--no-backup`: don't).
Rejected suggestions stay rejected. Studio notices the new file and offers to reload it.

See [design/data.md](../design/data.md).
