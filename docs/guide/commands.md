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

See [design/pipeline.md](../design/pipeline.md), "Camera sway".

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
