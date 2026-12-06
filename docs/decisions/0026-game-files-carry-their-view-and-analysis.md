# 0026: Files exported from a recording carry its view and analysis along

- Status: proposed
- Date: 2026-12-06

## Context
A recording can hold several games: on a tournament day, one camera films four short
games on one field, with breaks between them. Analysis runs on the whole recording
(detection and tracking over its playing time), and the pitch area, the calibration and
the field are set once for it. Yet a game is what coaches and players want to watch and
share, and per-player tracking (linking tracks into people) is best done per game.

`openpitch clip` already exports a range without re-encoding, snapped to keyframes (0006), and the file
carries its lineage (0010): the recording's fingerprint and the offset of its first
frame. Pixels are the same, since a stream copy keeps the picture. But the game file
starts empty: no pitch area, no calibration, no field, no analysis, no team colours or
marks. Detecting it again would redo hours of GPU work that the recording's analysis
already holds, and setting the view again would redo the clicking.

## Decision
- **An export copies what belongs to its range.** When `openpitch clip` (and Studio's
  export) writes a file from a recording, it also writes, next to it, the recording's
  data for that range, mapped onto the new file through the provenance step it just
  wrote (`source_pts = seconds / source.time_base + pts_offset`; pixels unchanged, or
  scaled for a recode):
  - **The view** (annotations file): the pitch area, the pitch, the calibration and the
    field (0019, 0024), and the team names and colours (0020). The events inside the
    range are copied too: playing time, clips, team marks, with times moved.
  - **The analyses**: of each of the recording's analysis files (detections, tracks), the
    frames inside the range, with pts and frame numbers moved to the new file's
    timeline, under a header for the new file (its fingerprint and time base).
  - **Shirt colours** (the colours file, 0020) of the range, likewise.
  - **Labels** (0013) of the range, likewise, so a game's ball can be scored on its
    own.
  Whatever the recording does not have is skipped. The camera motion file is copied
  as its range too.
- **A cut file says so.** A copied analysis is not a new run: its header keeps the
  recording's models and parameters, and adds `derived_from`: the recording's file it
  was cut from (fingerprint and file name hint) and the range, in the recording's pts.
  Annotations already record the video's lineage (0010); the copied events keep their
  ids, so an event can be followed back.
- **Ranges are whole frames of the new file.** A stream copy starts at a keyframe
  before the range, so the new file may start earlier than what was asked: everything
  the file holds is copied, not only the range asked for. A track that runs across the
  file's start or end is cut there, keeping its id.
- **Copies, not links.** A game file and its data stand alone: they can be moved,
  uploaded or opened where the recording is not. Changes to either afterwards are not
  carried over to the other.
- **Exported before this.** A file whose lineage names a recording whose files are at
  hand (next to it, or in the user data directory) can get them afterwards:
  `openpitch clip --carry FILE` (and Studio, when it opens such a file with no view of
  its own, offers to take it over).
- **Where.** In core (`openpitch.core.video.carry`), used by `openpitch clip`, Studio's
  export and `openpitch join`, whose copying of the pitch area and events (0015) it
  replaces and extends to the rest. `--no-carry` exports the video alone.

## Relation to earlier records
- [0003](0003-jsonl-analysis-file-principles.md): one analysis file per view, tied to
  its video by fingerprint, still holds: a cut file belongs to the exported file. New is
  an analysis file that was cut, not computed; its header says from what.
- [0010](0010-video-files-carry-provenance.md): the lineage it records is what maps the
  data onto the exported file.
- [0015](0015-split-recordings-are-joined-into-one-file.md) (join): its copying of the pitch area and
  events becomes this record's general carrying.
- [0005](0005-per-video-annotations-file.md), [0013](0013-labels-file-for-ground-truth.md),
  [0020](0020-team-assignment-from-shirt-colours.md): their files are carried as
  described.

## Consequences
- A tournament day is analyzed once, as whole recordings, and split into games that
  each have everything: positions, teams, team shape, without detecting again.
- A game file is what is shared, and what per-player work starts from.
- Copies take space: a game's analysis is about a fifth of a recording's of four games.
- Edits made on the recording after an export (a new team mark) do not reach the game
  file; exporting again (`--force`) carries them.
- Open: carrying through a recode that crops (twin mode's crops, 0003), which maps
  pixels by more than a scale.
