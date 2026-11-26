# 0018: Per-video data can be listed, moved back, compacted and cleaned up

- Status: accepted
- Date: 2026-11-26

## Context
The files people write for a video (annotations 0005, labels 0013, the overlay 0004)
are append-only: every change adds a line, so a crash never loses earlier work. Over
time they keep every version: each edit of the pitch area, each move of a clip, each
suggestion a re-run replaced. When the footage folder cannot be written (a disk mounted
read-only, a folder of someone else's), they go to the user data directory instead
(0011), and that copy keeps winning after the folder is writable again, so the files
next to the footage go stale without anyone noticing. Machine output piles up too:
analyses of recordings that were joined since (0015), runs with other settings, caches.
Users have no tools to see any of this, or to tidy it up.

## Decision
- An `openpitch data` command group (core functions, CLI, and later Studio
  File > Tidy up), with four commands:
  - `data status PATHS`: per video, all its files next to it and in the data directory,
    with sizes, which copy is used, stale copies, how many lines are history, and
    machine output that can be rebuilt or is no longer needed (for example the analyses
    of a joined file's parts). Nothing is written.
  - `data move-back PATHS`: moves copies from the data directory next to their videos
    where that can be written. The copy is written next to the video, read back and
    checked, then the copy in the data directory is deleted. Studio offers it when it
    opens a video whose files are in the data directory although its folder is
    writable.
  - `data compact FILE|VIDEO`: rewrites a user file to its current state: the header,
    the latest version of every record, and the deletes that still matter (rejected
    suggestions, so that a re-run does not suggest them again, 0005). Older versions
    and replaced suggestions are dropped. The new file is written beside the old one
    and replaces it in one step, and the old file is kept as a backup unless
    `--no-backup` is given. Compacting is never automatic.
  - `data clean PATHS`: deletes machine output that can be rebuilt (analyses, motion,
    whistles, caches) where it is no longer needed, after listing it with sizes and
    asking. It never deletes annotations, labels or the overlay of a video that still
    exists.
- Studio watches the files of the video it has open. When one changes on disk (a
  command compacted or moved it, another program appended to it), Studio asks whether
  to reload it, and reloads it before it writes its next change, so a change never goes
  into a file that was replaced under it.
- Everything else stays append-only: compacting is the one step that rewrites a user
  file, and only when a person asks for it.

## Consequences
- After compacting, the history of a file is gone (when the area was moved, the
  earlier positions); the backup keeps it until the user deletes it.
- A compacted file holds only records the schema already has, so older OpenPitch reads
  it.
- The commands do not need to know whether Studio is running: Studio notices the
  change itself.
- Analysis files are machine output and are not compacted; making them smaller (tracks
  as a thin layer over the detections) is a separate question.
