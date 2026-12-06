# Sharing footage

Coaches get footage as files in shared cloud storage: recodes of whole games (`openpitch
recode`) and exported clips (`openpitch clip`). The footage shows minors (see issue 07):
sharing must be deliberate, and nothing about it belongs in the repository.

## Uploads
`openpitch upload [--to NAME] [--folder F] FILES...` (`openpitch.core.share`) copies files
to a destination from the user's config file:

```toml
# ~/.config/openpitch/config.toml (Linux); macOS: ~/Library/Application Support/openpitch/,
# Windows: %APPDATA%\openpitch\; or $OPENPITCH_CONFIG
[upload]
default = "club"                 # optional

[upload.club]
backend = "rclone"               # default; the only backend so far
remote = "drive:Club/Videos"     # an rclone path: remote and folder
args = ["--drive-chunk-size", "128M"]   # extra rclone options (optional)
rclone = "rclone"                # the program, if not on PATH (optional)
```

- Destinations live in the per-user config file (`openpitch.core.config`), never in the
  repository: they name clubs, teams and folders. `openpitch upload --list` shows the
  file's location and the destinations.
- Backends are pluggable (`Backend` in `openpitch.core.share`). The first one is rclone
  (rclone.org), which runs on Linux, Windows and macOS and talks to Google Drive,
  OneDrive, Dropbox, Nextcloud, S3 and many more, so it may be all we need. It is an
  external program: `rclone config` sets up a remote once per user, including the
  browser login.
- Uploads only copy: nothing on the destination is ever deleted (`rclone copy`, never
  `sync`). Files already there unchanged are skipped. A different file of the same name
  is an error unless `--replace` (rclone `--immutable`).
- Before uploading, the command lists the files and the exact destination and asks.
  Videos without OpenPitch provenance ([0010](../decisions/0010-video-files-carry-provenance.md))
  are flagged: they were not made by `clip` or `recode`, so they are likely original
  camera recordings. `-y` skips the question, `-n` is a dry run.
- Progress comes from rclone's JSON log (`--use-json-log --stats`); Ctrl+C stops rclone.
  rclone runs once per source directory with an explicit file list, so files from several
  directories upload in one command.
- Google Drive's web uploader keeps pausing on multi-GB files; rclone resumes and chunks
  them.

## Data packs
[0029](../decisions/0029-a-data-pack-for-sharing-games.md), `openpitch.core.pack`:
a game's data, small, for sharing. `openpitch pack VIDEO [--embed]`, `openpitch unpack
VIDEO [PACK]`, and `openpitch upload` sends each video's pack (`with_data`: made in a
temporary folder under the cache directory; `--embed` uploads a copy with the pack
inside under the video's name instead; `--no-data` neither). The layout is in
[schema.md](schema.md), "Data pack".
- **What.** The annotations as they are; the newest tracks file (`stage: track`), its
  tracked detections only, as integer columns; the colour samples of those detections,
  re-indexed. Labels, camera motion and the detections file stay behind. On a
  recording of four 12-minute games: 7.4 MB from 430 MB of data (annotations, tracks,
  colours), packed in 26 s and unpacked in 10 s; a quarter of the detections are
  tracked. Teams assigned from the unpacked tracks and colours match the originals.
- **Deterministic.** Fixed ZIP dates and no time in the manifest: the same data makes
  the same bytes, so an upload of a pack made again is skipped. A copy with the pack
  inside is not (its `embed` step has a creation time).
- **Unpacking** writes the usual files: the annotations (bound to the video: its
  fingerprint, and for an embedded pack its lineage), `<video>.tracks.analysis.jsonl`
  (header as packed, with the video's fingerprint and name, and `detections.file`
  renamed to `<video>.analysis.jsonl`, which need not exist) and the colour samples
  named after that (`<video>.colors.jsonl`, matched by the detection run's digest as
  before). Next to the video, else in the user data directory. Existing files are kept
  unless forced; an annotations file with nothing but its header (Studio makes one on
  opening) counts as none. Studio (`MainWindow._unpack_data`) unpacks as a job when a
  video without data has a pack beside or inside it, then opens it again.
- **Inside a video.** `embed` stream-copies the video's picture and first audio track
  into a new file of the same format with an `embed` provenance step, and the pack as a
  Matroska attachment (`application/x-openpitch-pack`) or a top-level MP4 `uuid` box
  (`PACK_UUID`) appended after the rest. It checks that the copy has the same time base
  and frames as the video, since the pack's times are the video's. The pack inside names
  no video and is bound to its file when unpacked.

## Still open
- `recode --upload NAME`: upload each recode as soon as it is done.
- Consent, access control and retention for footage of minors (issue 07).
