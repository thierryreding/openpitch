# 0036: The joined recording is the archive, losslessly, named after its camera folder

- Status: proposed
- Date: 2026-12-13
- Supersedes: the archive part of [0015](0015-split-recordings-are-joined-into-one-file.md)

## Context
0015 joins a recording the camera split into one file, by stream copy, and keeps the
parts as the archive: the joined file is a working copy, deleted when no longer needed.
In practice it is the other way round. The joined file is what every tool works on and
what is kept, and keeping the parts as well doubles the disk space: a two-camera match
is about 90 GB per camera, once as parts and once joined.

But the joined file is not yet a full copy. The MP4 muxer cannot copy DJI's data
tracks (`CAM meta`: per-frame exposure, white balance and camera clock; `CAM dbgi`), so
`join` drops them and keeps only the header as a tag. Exposure of a joined file is read
from its parts next to it. Once the parts are deleted, that data would be lost for good.
QuickTime (`.mov`) carries both tracks by stream copy, with their handler names, and
`dji.read_header`, `dji.camera_clocks` and `openpitch probe` read them from it as from
the camera's own file. The timecode track and the cover image are still dropped; the
timecode follows from the first part's and the creation time.

The joined file is also named after the first part (`DJI_20261212162821_0005_D_joined.MP4`)
and lies in the camera folder next to the parts: long, hard to type, and not one name
per camera.

## Decision
- `openpitch join` writes a `.mov` that keeps every packet of video, audio and the
  camera's data tracks (`CAM meta`, `CAM dbgi`) of every part, on the joined timeline.
  Other data tracks the container cannot carry are listed as left out, as now.
- The joined file goes into the folder above the camera folder (the match folder) and
  is named `<camera folder>-<YYYYMMDD-HHMM>.mov`. The time is when the first part
  started (its creation time, in the computer's local time). `Links/DJI_..._0005_D.MP4`
  and its parts become `Links-20261212-1628.mov`. Its proxy is
  `Links-20261212-1628.lrf` next to it. `-o` still chooses another name.
- The joined file is the archive. Once it is checked, the parts can be deleted:
  `openpitch join --remove-parts` (after joining, or on an existing joined file) deletes
  the parts and their proxies, and only if
  - every part is still the file the joined file's lineage names (same fingerprint),
  - the joined file has, for every part, the same number of packets per track (video,
    audio, `CAM meta`, `CAM dbgi`) at the starts its lineage records, and
  - the joined file plays from its first to its last frame.
  Files of other kinds in the camera folder are left alone, and the folder is removed
  only if it is then empty.
- A recording of a single file is not joined; it keeps its camera name and folder.
- Joined files made before this decision (MP4, without the data tracks) are not
  archive copies: `--remove-parts` refuses them. Join their parts again.

## Consequences
- One file per camera, at the top of the match folder: `Links-<tab>` completes it.
- A match needs the disk space of its recordings once, after the parts are deleted.
- The lineage still names the parts and their fingerprints, but the parts can no longer
  be opened: a time in the joined file maps back to a part name and pts only.
- Analyses, motion files and stitch files of an older joined file belong to its
  fingerprint; joining again gives a new file, so they are made again (or carried by
  pts, which is the same on both).
- Tools that look for the joined file's parts next to it (exposure) read the joined
  file's own `CAM meta` instead.
- `openpitch footage` lists a joined `.mov` in the match folder as the recording of its
  camera folder, and the runbook names it.
