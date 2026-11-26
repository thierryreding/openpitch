# The files of a video, and tidying them up

[0018](../decisions/0018-tidying-up-per-video-data.md); implemented in
`openpitch.core.data` and the `openpitch data` commands.

A video collects files over time. Next to it, as `<video file name><suffix>`, or in the
user data directory by its fingerprint (`<folder>/<scheme>-<digest><suffix>`) when its
folder could not be written ([0011](../decisions/0011-annotations-file-location.md)):

| kind | suffix | data directory | who writes it | in use when both exist |
|---|---|---|---|---|
| annotations | `.annotations.jsonl` | `annotations/` | people (and suggestions) | the data directory copy |
| labels | `.labels.jsonl` | `labels/` | people | the data directory copy |
| whistles | `.whistles.jsonl` | `whistles/` | machine, written whole | the data directory copy |
| motion | `.motion.jsonl` | `motion/` | machine | the copy next to the video |
| analysis | `[.<view or stage>].analysis.jsonl` | `analyses/` | machine | all of them (each a run) |
| colour samples | `.colors.jsonl` | `analyses/` | machine (`teams sample`) | all of them |

and, in the cache (always rebuildable, [0009](../decisions/0009-frame-index-disk-cache.md)),
the frame index (`frame-index/<scheme>-<digest>-v<version>.npz`) and a made proxy
(`proxies/<scheme>-<digest>.mp4`). User files (annotations, labels; the overlay of 0004
when it exists) cannot be rebuilt. Everything else is machine output.

## Status
`openpitch data status PATHS` (`openpitch.core.data.status`) finds the videos among
PATHS (files or folders, recursively, like `openpitch footage`), fingerprints each, and
lists per video its files next to it (named after it; analyses only if their header
names the video), in the data directory and in the cache (by fingerprint), with sizes.
It writes nothing. Per file:

- **in use**: whether OpenPitch reads it for this video (the table above).
- **stale copies**: a copy next to the video shadowed by one in the data directory is
  `same`, `behind` (a strict prefix of the data copy: that one only has more lines) or
  `conflict` (they differ otherwise). A data directory copy whose video's folder is
  writable can be moved back (below).
- **history**: of annotations and labels, the lines `data compact` would drop.
- **can be cleaned**: machine output certain to be no longer needed:
  - the analyses, motion, whistles, frame index and proxy of a video that is a part of a
    joined file ([0015](../decisions/0015-split-recordings-are-joined-into-one-file.md))
    found among PATHS in the same folder (same camera, named in its lineage);
  - copies that are not read: a motion file in the data directory when one next to the
    video wins, an analysis in the data directory identical to the one of the same name
    next to the video;
  - a frame index of an older index version.

  Several analysis runs of one video (other settings, detect and track) are listed and
  never cleaned: whether one supersedes another is the user's call (tracking reads the
  detection run). Backups (`.bak`) and leftovers of interrupted writes (`.partial`) are
  listed, never cleaned.
- Files in the data directory whose video is not among PATHS are listed as "video not
  found here", never as orphans: the video may be on a disk that is not mounted. Cache
  entries of other videos are only counted.

## Moving back
`openpitch data move-back PATHS` (`openpitch.core.data.tidy.move_back`) moves the data
directory files of the videos among PATHS next to them where the folder can be written:
`<scheme>-<digest><rest>` becomes `<video file name><rest>`. Each file is copied to
`.<name>.partial` next to the video, synced, compared with the data directory copy, put
in place with `os.replace`, and only then is the data directory copy deleted. If that
copy changed meanwhile (Studio appended to it), it is kept: it still wins, so nothing is
lost, and moving again finishes the job. It acts by default and prints what it did;
`--dry-run` only lists.

A file already next to the video must be a prefix of the one moved (an older version of
it: the copy in the data directory started as a copy of it, 0011), and writable; else
that file is refused with the reason, unless `--force`, which keeps the file next to the
video as `<name>.bak`. A motion file is not moved when one is next to the video (that
one wins: the data copy is cleanable), nor an analysis identical to the one of its name.

Studio offers the same for the video it opens: a bar in the status bar and File >
Move files next to the video ([studio.md](studio.md), "Clips are annotations").

## Cleaning
`openpitch data clean PATHS` deletes what `data status` marks "can be cleaned", after
listing it with sizes and asking (`--yes`: no question). It never deletes annotations,
labels, backups, leftovers of interrupted writes, videos, files of videos not among
PATHS, or anything it cannot classify: `tidy.clean` refuses such a file even when told
to delete it.

## Compacting
`openpitch data compact FILE|VIDEO` rewrites an annotations or labels file to its
current state; nothing does it automatically. It keeps, byte for byte:

- annotations: the header; for each rejected suggestion its last version followed by the
  `delete` that rejected it (so re-runs leave it out, 0005); the latest version of every
  view; the latest version of every live event, in the order loading gives them;
- labels: the header, the latest version of every live label, the latest `done` of every
  frame (in the order loading gives them).

Dropped: earlier versions, suggestions a later run replaced (`delete` `reason:
replaced`), deletes of events and labels that are gone, and a torn last line. The new
file is written next to the old one (`.<name>.compact.partial`), synced, loaded and
compared with the old file's loaded state (records, their order, the rejected
suggestions); only if they are equal, and the old file has not changed meanwhile, does
it replace the old one with `os.replace`. The old file stays as `<file>.bak` (hard link,
or `<file>.<time>.bak` if that exists) unless `--no-backup`. The tests check the
equality on generated histories (suggestions seeded, replaced, rejected and confirmed;
moved clips; several pitch area versions; labels put, deleted and done).

## Files changed on disk
A writer of a user file (`Annotations`, `Labels`) remembers the file's device, inode,
size and modification time as loaded and after each of its own appends. Before it
appends it compares them with the file on disk and, if they differ, reloads the file in
place first, so no line goes into a file replaced under it and no line another program
appended is lost; a file that was moved away is not written. `changed_on_disk()` tells
another writer's change from its own appends.

Studio watches the open video's files and offers to reload one that changed on disk;
see [studio.md](studio.md), "Clips are annotations".
