# 0022: Camera profiles are shared without what identifies a camera, and found by mode

- Status: proposed
- Date: 2026-11-27

## Context
A camera profile ([camera.md](../design/camera.md)) describes a camera model's lens in
one recording mode: resolution, FOV setting, stabilization. Profiles of one model and
mode agree closely between units. For example, the rig's two cameras each gave a profile
of their own, and Standard (Dewarp) is within 0.3% of the value OpenPitch has built in.
So one profile per model and mode would spare everyone with that camera the board clip,
and it could ship with OpenPitch.

Two things stand in the way:
- A profile names the camera it came from and when, which is personal data:
  - `camera.serial`: the unit, which the maker can tie to its owner's account;
  - `source.file_name`: a DJI file name holds the recording's date and time to the
    second;
  - `source.content_hash`: the board clip, which only matters to whoever has it;
  - `created_at`: when the profile was made.

  The model, the firmware, the mode, the fits, the coverage and the board (a screen's
  size) say nothing about who made the profile.
- Nothing finds a profile by itself:
  - `pitch calibrate --profile` takes a file;
  - Studio cannot take one at all;
  - stitching and the known lens use one built-in focal length (Osmo Action 6,
    Standard, stabilization off).

  camera.md left "where profiles live and how a recording finds its profile" for a
  decision record.

## Decision
- **Sharing a profile:** `openpitch camera share PROFILE [-o FILE]` writes a copy without
  what identifies the camera. It drops `camera.serial`, `source` and `created_at`, keeps
  everything else, and records that it was shared (`shared: true`). The copy's file
  name says the model and the mode, not when the profile was made, for example
  `dji-osmoaction6-3840x2880-ultra_wide-stab.camera.json`. The schema makes those three
  fields optional (`version` stays 1: older readers ignore what is missing only if it
  was optional, so profiles before this record remain valid).
- **Where profiles live:**
  - Shipped profiles are package data, in `openpitch/core/camera/profiles/`. They are
    shared profiles only, reviewed like code. The repository's checks refuse a shipped
    profile that has a serial or a source.
  - The user's own profiles live in the data directory, in `cameras/`, where
    `camera calibrate` already writes them when the clip's folder is read-only. They
    keep everything and never leave the computer unless shared.
- **How a recording finds its profile:** by the camera's metadata (DJI's: model, FOV
  setting, stabilization) and the picture's size.
  - A profile matches when its model, FOV setting and stabilization are the same, and
    its aspect ratio too. Another size of the same aspect ratio (a proxy, a recode) is
    scaled.
  - The user's own profiles come first, the newest of a mode first; then the shipped
    ones; then the built-in value of today's known lens, as a last resort.
  - `--profile` still overrides.
  - Studio uses the profile found, so pitch calibration in Studio gets the right lens
    without a file to pick.
  - Stitching takes its lens the same way, so a rig in another mode (Wide, say) can be
    stitched once a profile of that mode exists.
- **What a shipped profile must meet:**
  - Its chosen model's RMS is under 1 px.
  - At least 36 of the 48 coverage cells are covered.
  - It was made with stabilization off, or it says in its `note` that it was made with
    stabilization on, which only approximately holds.
  - `openpitch camera share` warns about anything short of that.
- A calibration keeps the lens it was made with (0019), so replacing or adding a profile
  changes no saved positions until a video is calibrated again.

## Relation to earlier records
- [0019](0019-pitch-calibration-from-clicked-landmarks.md): calibrations store their lens
  with its parameters. That still holds; this record only changes which lens a new
  calibration starts from.
- [0011](0011-annotations-file-location.md)'s data directory gets
  `cameras/`.

## Consequences
- With a shipped profile for the camera and mode, a coach calibrates the pitch without
  ever recording a board.
- Profiles contributed by others need review: a wrong profile would mislead everyone
  with that camera. The coverage map and the fits in the profile let a reviewer check
  it without the clip.
- Units of one model differ a little (assembly, focus). A shipped profile is a typical
  lens; someone who wants their own unit's lens still records a board clip, and their
  own profile wins.
- Stabilization on changes the crop over time (camera.md, "Results"), so its profiles
  are approximate, and marked so.
- The built-in Standard value becomes the shipped Standard profile. The constant stays
  only as a fallback, until the stitching code reads profiles.
- Open:
  - cameras without metadata that tells the mode (other brands), which would need a mode
    picked by hand;
  - 16:9 and 8K modes, which need their own board clips;
  - how contributions arrive (pull requests with the shared file).
