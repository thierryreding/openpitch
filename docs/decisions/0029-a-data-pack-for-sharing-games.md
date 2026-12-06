# 0029: A game's data is shared as one small pack, beside or inside its video

- Status: proposed
- Date: 2026-12-06

## Context
Game files carry their data as files of their own next to them (0026): the annotations,
the analyses, the shirt colours, the labels, the camera motion. That is the working form,
JSONL (0003), made to be appended to, resumed and read line by line.

It is too large to share. A tracks file of a 15-minute game at 4K is about 80 MB, about
as large as the detections file it was made from. Coaches download games from a shared
drive, often on a phone or a slow line, next to a video of a few hundred MB.

Measured on one game's tracks file (about 80 MB):

| Form | Size |
|---|---|
| JSONL, gzip | 11 MB |
| JSONL, xz or zstd at its highest level | 6.5 MB |
| Integer columns (half-pixel boxes, deltas per track), xz, all detections | 5 MB |
| The same, tracked detections only | 1 MB |

Most detections are never tracked: about 70% of the boxes, low-confidence candidates the
tracker read and did not keep. A coach watching a game does not need them. The colour
samples of the tracked detections add about 0.5 MB, the annotations a few KB.

A coach also adds to what they get: clips, events, team marks for a player the team
assignment got wrong (0020). That needs the data in its working form, and the colour
samples, since correcting a team assigns teams again from them.

One file per game is easier to handle than several: on a drive, in a chat, on a stick.
None at all is easier still: the data inside the video file.

## Decision
- **A data pack** (`.opk`) holds what a game's viewer needs, compressed:
  - the annotations, as they are;
  - the tracked detections of the tracks file (untracked ones are left out), packed as
    integer columns: boxes in half pixels, confidence in thousandths;
  - the colour samples of those detections;
  - a manifest: the pack's format version, the video it belongs to (below), and each
    part's source file header (models, parameters, `derived_from`, 0026).
  It is a ZIP file of LZMA-compressed members, which Python reads without anything
  added. The exact layout is in `docs/design/schema.md` and has its own version.
  The labels, the camera motion and the detections file are not packed: they are for
  analysis, not for watching.
- **A pack is for delivery, not for work.** Studio, when it opens a video with a pack
  beside or inside it and no data of its own, unpacks it into the usual files (next to
  the video, or in the user data directory, 0011). From then on everything works as on
  any video: what a coach adds goes into those files, never into the pack.
  `openpitch pack VIDEO` makes a pack, and `openpitch unpack VIDEO` unpacks one.
- **What a coach can do with an unpacked game:** watch with every overlay, add clips,
  events and team marks, and correct teams. What they cannot do is detect or track
  again: the untracked detections are not there, and the boxes are rounded.
- **A pack beside its video** names its video by fingerprint (0008), like every data
  file.
- **A pack inside its video** names no video: it belongs to the file it is in. The
  fingerprint is taken over the whole file, so a file cannot hold its own fingerprint.
  On unpacking, the files are bound to the fingerprint of the containing file as it is
  then.
  - In Matroska, the pack is an attachment. In MP4, it is a top-level box of its own
    (a `uuid` box), which players skip.
  - Embedding writes a new file by stream copy, and adds a provenance step (0010):
    `op` `embed`, `source` the plain video, `pts_offset` 0, pixels unchanged. Data made
    on the shared file (a coach's annotations) therefore maps onto the plain video
    through the lineage, as any export does (0026).
- **`openpitch upload`** sends a game's pack with it, beside the video by default, or
  inside it with `--embed`; `--no-data` sends the video alone.

## Relation to earlier records
- [0003](0003-jsonl-analysis-file-principles.md): JSONL stays the working form; a pack
  is made from it and unpacked into it.
- [0008](0008-sampled-content-fingerprint.md) is unchanged. A pack inside a video is
  bound to it by being inside it, not by fingerprint.
- [0010](0010-video-files-carry-provenance.md): a step gains the `embed` op.
- [0011](0011-annotations-file-location.md): unpacked files go where data files go.
- [0020](0020-team-assignment-from-shirt-colours.md): the colour samples are packed so
  that teams can be corrected where the game is watched.
- [0026](0026-game-files-carry-their-view-and-analysis.md): a pack is made from a game
  file's carried data; data made on an embedded file is carried back through `embed`.

## Consequences
- A game's data is 1 to 2 MB instead of about 80, and travels as one file or none.
- An unpacked game has less than the game file it was made from: no untracked
  detections, rounded boxes, no labels or motion. It is for watching and annotating,
  not for analysis work.
- Tools that rewrite an MP4 (editors, some uploaders) may drop a box they do not know,
  and with it the pack; the video still plays. Matroska attachments are kept by most
  tools.
- Editing or re-encoding a shared file changes its fingerprint; the files unpacked from
  it are found by fingerprint like any video's, so they no longer match.
- Open: how a coach's annotations come back to the person who analyzed the game, and
  how they are merged with what has changed there since.
