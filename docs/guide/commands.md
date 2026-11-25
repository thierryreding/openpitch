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
