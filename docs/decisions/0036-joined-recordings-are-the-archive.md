# 0036: The joined recording is the archive, named after its camera folder

- Status: proposed
- Date: 2026-12-13
- Supersedes: the archive part of [0015](0015-split-recordings-are-joined-into-one-file.md)

## Context
0015 joins a recording the camera split into one file, by stream copy, and keeps the
parts as the archive: the joined file is a working copy, deleted when no longer needed.
In practice it is the other way round. The joined file is what every tool works on and
what is kept, and keeping the parts as well doubles the disk space: a two-camera match
is about 90 GB per camera, once as parts and once joined.

But the joined file is not yet a full copy. Besides video and audio, a DJI recording
has data tracks: `CAM meta` (per frame: exposure, white balance, the camera clock) and
`CAM dbgi` (the camera's debug data), plus a timecode track and a cover image. `join`
drops them and keeps only the header (camera, serial, FOV, stabilization) as a tag. The
exposure of a joined file is read from its parts next to it. Once the parts are
deleted, that data would be lost for good.

No open container FFmpeg writes keeps those tracks as they are. Its MP4 muxer refuses
tracks of unknown codecs, Matroska takes only audio, video and subtitles, and
QuickTime (Apple's format) keeps them but loses their sample entry types. The camera
data is needed for the archive and for checks such as `openpitch probe`, not for
watching, analysing or sharing a game.

The joined file is also named after the first part (`DJI_20261212162821_0005_D_joined.MP4`)
and lies in the camera folder next to the parts: long, hard to type, and not one name
per camera.

## Decision
- `openpitch join` writes the video and audio of every part, by stream copy, into an
  MP4, as it does now: lineage (0010) and the DJI header in its tags. With the camera
  data in the sidecar, MP4 keeps what it does well: it plays everywhere, like the
  camera's own files and the recodes, and the join, proxy and probe code stay as they
  are.
- The camera's data tracks go into a sidecar next to it, `<video file name>.camdata`:
  a ZIP holding, per track, its handler name, codec tag, time base and every packet
  with its pts on the joined timeline, and the container tags of every part. Like a
  pack (0029) it names its video by fingerprint. It is part of the archive and is not
  uploaded or shared.
- Tools that read `CAM meta` (exposure, camera clock) read it from the sidecar when the
  video itself has no such track.
- The joined file goes into the folder above the camera folder (the match folder) and
  is named `<camera folder>-<YYYYMMDD-HHMM>.mp4`. The time is when the first part
  started (its creation time, in the computer's local time). The parts in `Links/`
  become `Links-20261212-1628.mp4`, `Links-20261212-1628.mp4.camdata` and the proxy
  `Links-20261212-1628.lrf`. `-o` still chooses another name.
- The joined file is the archive. Once it is checked, the parts can be deleted:
  `openpitch join --remove-parts` (after joining, or on an existing joined file) deletes
  the parts and their proxies, and only if
  - every part is still the file the joined file's lineage names (same fingerprint),
  - the joined file and its sidecar have, for every part, the same number of packets
    per track (video, audio and each data track) at the starts its lineage records,
  - the joined file plays from its first to its last frame.
  Files of other kinds in the camera folder are left alone, and the folder is removed
  only if it is then empty.
- A recording of a single file is not joined; it keeps its camera name and folder.
- Joined files made before this decision (without a sidecar) are not archive
  copies: `--remove-parts` refuses them. Join their parts again.

## Consequences
- One video per camera, at the top of the match folder: `Links-<tab>` completes it.
- A match needs the disk space of its recordings once, after the parts are deleted. The
  sidecar is about 2% of the video: on the Osmo Action 6, `CAM meta` is about 25 MB
  and `CAM dbgi` about 630 MB per hour, against about 30 GB of video.
- The camera data is in our own format, read by OpenPitch only. Restoring a file the
  camera would have written is not possible, but every packet is kept.
- The lineage still names the parts and their fingerprints, but the parts can no longer
  be opened: a time in the joined file maps back to a part name and pts only.
- Analyses, motion files and stitch files of an older joined file belong to its
  fingerprint; joining again gives a new file, so they are made again (or carried by
  pts, which is the same on both).
- `openpitch footage` lists a joined file in the match folder as the recording of its
  camera folder, and the runbook names it.
