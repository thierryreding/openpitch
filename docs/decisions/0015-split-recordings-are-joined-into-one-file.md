# 0015: Split recordings are joined into one file

- Status: accepted; the archive part superseded by [0036](0036-joined-recordings-are-the-archive.md)
- Date: 2026-11-25

## Context
Action cameras split a long recording into several files: the Osmo Action 6 at 16 GiB,
about 28 minutes at 4K60, so a 30 to 45 minute half arrives as two files. The split is
frame-exact (the next file starts at the next frame), but each file's timestamps restart
at 0 ([video.md](../design/video.md), "Multi-segment recordings"). Everything in
OpenPitch works on one video: the frame index and fingerprint (0008, 0009), Studio, the
annotations (0005, 0011), analyses (0003), clips and the stitch (0012). A half split over
two files was so far analyzed as two unrelated videos, or only in part.

Two ways were considered: every header and tool learns to treat a list of files as one
timeline, or the files are joined into one. The first saves disk space but touches the
decoder, the frame index, the fingerprint, Studio, clip export and every analysis, for a
case that only long recordings have.

## Decision
- A recording split into several files is joined into one file by stream copy
  (`openpitch join`), before anything else works on it. Nothing is re-encoded; the
  joined file plays, seeks and is analyzed like any recording.
- Video and audio are copied, and the camera's data tracks (for the Osmo its motion
  sensor and settings) when the container can hold them. The camera's proxies (DJI
  `.LRF`) are joined the same way, so the joined file has its preview proxy.
- The joined file carries its lineage (0010) with a `join` step: every part, in order,
  with its fingerprint and where it starts on the joined timeline, so a time in the
  joined file maps back to the part and its pts.
- The parts stay as the archive. The joined file is a working copy: it can be deleted
  once a recode or panorama has been made from it, and made again from the parts.
- `openpitch footage` finds the recordings made of several files and says how to join
  them.

## Consequences
- No tool needs to know about split files; a half is one video, one annotations file,
  one analysis.
- Joining needs the disk space of the recording once more, for as long as the joined
  file is kept (about 1 GB per minute at 4K60). It runs at disk speed.
- Annotations and analyses made on a part before joining belong to that part. Moving
  them onto the joined file goes through its lineage.
- Reading split files as one stream without copying (for the stitch) stays possible
  later, if the copy turns out to be a problem.
