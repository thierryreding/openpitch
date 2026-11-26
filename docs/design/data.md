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

and, in the cache (always rebuildable, [0009](../decisions/0009-frame-index-disk-cache.md)),
the frame index (`frame-index/<scheme>-<digest>-v<version>.npz`) and a made proxy
(`proxies/<scheme>-<digest>.mp4`). User files (annotations, labels; the overlay of 0004
when it exists) cannot be rebuilt. Everything else is machine output.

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
