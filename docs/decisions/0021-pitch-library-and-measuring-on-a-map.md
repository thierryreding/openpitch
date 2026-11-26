# 0021: Pitch sizes are measured on a map and kept in a per-user library

- Status: proposed
- Date: 2026-11-26

## Context
Calibration (0019) needs the pitch's real size: with a wrong one, every position on the
pitch is off, most of all across it, where a low camera sees the least (calibration.md,
"On a real rig panorama"). Coaches rarely know the size of the pitches they play on.
Youth pitches vary, and club grounds are often not marked to the full-size standard.
Taping a pitch is a lot of work. A satellite map with a scale bar shows the whole pitch,
and anyone can take a screenshot of it.

A team plays on the same few pitches all season, home and away. Each video stores its
own pitch size in its view in the annotations file (0019). So without a shared place
for it, the size is typed in again for every video.

## Decision
- Measure on a picture: `openpitch.core.pitch.measure`.
  - The user clicks the two ends of the map's scale bar and types its length, then the
    four corners of the pitch (where the touchlines meet the goal lines).
  - The length and width are the means of opposite sides. The result reports:
    - an error from the click error (1 px by default) and the scale bar's length;
    - each corner's angle off square;
    - the mismatch between opposite sides.

    Large angles or a large mismatch give a warning: a wrong click, an oblique picture
    or a pitch that is not a rectangle.
  - Other distances (penalty area, goal area, goal width...) are measured the same way.
    Markings not measured are the full-size ones; on a pitch too small for those, they
    are scaled with the pitch, as a first guess.
  - CLI: `openpitch pitch measure --scale X1,Y1:X2,Y2=M -c X,Y (x4) [-m NAME=...]
    [--save NAME]`, with pixels from any image viewer.
  - Studio: Analysis > Measure pitch on a map, a dialog that opens a picture, zooms and
    takes the clicks.
- Keep sizes in a pitch library: one JSONL file per user, `pitches.jsonl` in the user
  data directory (`OPENPITCH_PITCHES` overrides it).
  - Append-only, like every OpenPitch file: a header, then `pitch` records (a name, the
    `PitchDims`, how the size was found (`map` or `given`), the map measurement's
    scale and errors, a note) and `pitch_removed` records.
  - A later record of the same name replaces an earlier one. Names match ignoring case.
  - The library names places, so it stays on the user's computer: never in the
    repository, never next to the footage.
- Use the library:
  - `--pitch NAME` on the commands that take a pitch size (`pitch landmarks`,
    `pitch calibrate`); the size options change it.
  - Studio's calibration panel has a library list. Picking a pitch sets the size, as
    typing it in would.
  - `openpitch pitch library list|add|remove`.
- The library is a source and nothing refers to it. When a size is used, it is copied
  into the video's view, as 0019 has it. So annotations stay self-contained, can go to
  another coach without the library, and do not change when a library entry changes.

## Relation to earlier records
- Builds on [0019](0019-pitch-calibration-from-clicked-landmarks.md): the size still
  lives with the view. This record adds where it comes from.
- Follows [0005](0005-per-video-annotations-file.md): per-video input stays in the
  annotations file. The library holds nothing tied to one video.

## Consequences
- A pitch is measured once, and every video filmed there is calibrated with its size
  by name.
- The accuracy depends on the picture. For example, if the 20 m scale bar spans 80 px,
  a 1 px click is about 2% of the size, which is 1–2 m on a full pitch. Zooming the map
  in so that the pitch fills the screenshot helps. A tape measure, typed in with
  `pitch library add`, beats any map.
- Older imagery can show a pitch since moved or re-marked. The note says what was
  measured, and when.
- Open:
  - share a library between coaches (e.g. through the upload destination, 0010);
  - pick a pitch by the recording's GPS position, where the camera records one;
  - suggest a size from the calibration itself (the fit's error by size, as measured
    for 0019).
