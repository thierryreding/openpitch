# 0011: Where the annotations file lives

- Status: accepted
- Date: 2026-11-22

## Context
0005 left the naming and location of the per-video annotations file open (issue 09).
Studio now writes it as soon as a clip is marked. The file is user data: it cannot be
rebuilt, and coaches send it to each other. Footage is often on media Studio cannot
write: camera cards, USB disks, synced or shared folders (the author's footage drive
mounts read-only on Linux). 0009 keeps the frame index out of the video's folder
because it is derived data and would clutter coaches' folders; annotations are the
opposite case, the file a coach wants to find and pass on next to the video.

## Decision
- The file is `<video file name>.annotations.jsonl` next to the video, e.g.
  `game.mp4.annotations.jsonl`, keeping the extension so `game.mp4` and `game.mov`
  never share a file.
- A camera proxy (DJI `x.LRF` next to `x.MP4`) is the same recording at a lower
  resolution: it has no annotations of its own. Studio opens the original instead and
  previews the proxy, so annotations are always in the original's pts.
- If the folder is not writable, the file goes to the per-user data directory
  (`openpitch.core.datadir.data_dir()`, `OPENPITCH_DATA_DIR` overrides it), as
  `annotations/<scheme>-<digest>.annotations.jsonl` by the video's fingerprint (0008).
  The data directory is separate from the cache: deleting the cache must never lose
  user data.
- A file in the data directory wins over one next to the video: it only exists because
  the one next to the video could not be written. A read-only file next to the video
  (e.g. from another coach) is copied to the data directory before the first edit.
- The header's video fingerprint, not the name, ties the file to the video. Studio
  refuses a file that names another video.

## Consequences
- Annotations travel with the footage when coaches copy a folder.
- Annotations of videos on read-only media stay on the machine. Studio shows a warning
  while it saves to the data directory, so the user knows the clips are not next to the
  video. An explicit export (and import/merge, issue 09) is still needed to pass them
  on; clip export always asks for the output folder.
- The original's annotations and those of a recode are separate files (different
  fingerprints). Mapping one onto the other goes through provenance (0010), later.
