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

## Still open
- `recode --upload NAME`: upload each recode as soon as it is done.
- Consent, access control and retention for footage of minors (issue 07).
