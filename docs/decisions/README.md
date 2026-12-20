# Decision records

Hard-to-reverse choices, one file per decision: `NNNN-short-title.md`.

- Status is one of `proposed`, `accepted`, `superseded by NNNN`.
- Records are never rewritten once accepted. To change a decision, add a new record and
  mark the old one `superseded by NNNN` (that status line is the only edit allowed).
- If a task conflicts with an accepted record, stop and ask before changing anything.

Template:

```markdown
# NNNN: Title

- Status: proposed | accepted | superseded by NNNN
- Date: YYYY-MM-DD

## Context
## Decision
## Consequences
```

| # | Decision | Status |
|---|---|---|
| [0001](0001-license-gpl-3.0-or-later.md) | License: GPL-3.0-or-later | accepted |
| [0002](0002-package-dependency-direction.md) | Package dependency direction and lazy heavy imports | accepted |
| [0003](0003-jsonl-analysis-file-principles.md) | JSONL analysis file principles | accepted; teams per detection superseded by 0020 |
| [0004](0004-overlay-file-for-user-corrections.md) | User corrections live in a separate overlay file | superseded by 0019 and 0020 |
| [0005](0005-per-video-annotations-file.md) | Per-video annotations file for coach events and views | accepted |
| [0006](0006-clip-markers-snap-to-keyframes.md) | Clip export by stream copy, markers snap to keyframes | accepted |
| [0007](0007-ultralytics-as-baseline-detector.md) | Ultralytics YOLO as the baseline detector | accepted |
| [0008](0008-sampled-content-fingerprint.md) | Sampled content fingerprint identifies video files | accepted |
| [0009](0009-frame-index-disk-cache.md) | The frame index is cached on disk | accepted |
| [0010](0010-video-files-carry-provenance.md) | Derived video files carry their provenance | proposed |
| [0011](0011-annotations-file-location.md) | Where the annotations file lives | accepted |
| [0012](0012-two-camera-recordings-become-one-panorama.md) | Two-camera recordings become one panorama video | accepted |
| [0013](0013-labels-file-for-ground-truth.md) | Ground truth lives in a per-video labels file | accepted |
| [0014](0014-every-analysis-is-an-openpitch-tool.md) | Every analysis is an OpenPitch tool, with no hosted service needed | accepted |
| [0015](0015-split-recordings-are-joined-into-one-file.md) | Split recordings are joined into one file | accepted; the archive part superseded by 0036 |
| [0016](0016-virtual-camera-paths-for-panoramas.md) | A virtual camera shows panoramas, along paths stored with clips | accepted |
| [0017](0017-per-camera-analysis-as-a-fallback.md) | Each camera can be analyzed on its own, and the results merged | accepted |
| [0018](0018-tidying-up-per-video-data.md) | Per-video data can be listed, moved back, compacted and cleaned up | accepted |
| [0019](0019-pitch-calibration-from-clicked-landmarks.md) | Pitch calibration fits a camera to clicked landmarks, and lives with the view | accepted |
| [0020](0020-team-assignment-from-shirt-colours.md) | Teams come from shirt colours, seeded and corrected by marks in the annotations | accepted; classes amended by 0030 and 0031 |
| [0021](0021-pitch-library-and-measuring-on-a-map.md) | Pitch sizes are measured on a map and kept in a per-user library | accepted |
| [0022](0022-shared-camera-profiles.md) | Camera profiles are shared without what identifies a camera, and found by mode | accepted |
| [0023](0023-smoothed-positions-and-team-shape.md) | Positions are smoothed per track on load, and the first analysis is the team shape | accepted |
| [0024](0024-a-field-on-the-calibrated-pitch.md) | The full-size pitch is calibrated first; a smaller field can be placed on it | accepted |
| [0025](0025-pitch-sizes-measured-in-the-calibration.md) | Pitch sizes can be measured by the calibration | accepted |
| [0026](0026-game-files-carry-their-view-and-analysis.md) | Files exported from a recording carry its view and analysis along | accepted; colours staying the view's superseded by 0030 |
| [0027](0027-fine-tuning-the-detector-locally.md) | The detector is fine-tuned locally, on labels and checked tracker choices | accepted |
| [0028](0028-recodes-cropped-to-the-pitch.md) | Recodes can be cropped to the pitch, in 16:9 | accepted |
| [0029](0029-a-data-pack-for-sharing-games.md) | A game's data is shared as one small pack, beside or inside its video | accepted |
| [0030](0030-substitutes-carried-marks-and-colours-per-game.md) | Substitutes per team, marks that carry across track breaks, colours per game | accepted |
| [0031](0031-goalkeepers-found-by-position.md) | Goalkeepers are found by where they stand | accepted |
| [0032](0032-goalkeepers-stay-in-their-own-half.md) | A goalkeeper by colour stays in their own half | proposed |
| [0033](0033-coach-builds-with-pyinstaller.md) | Coach builds are made with PyInstaller | accepted |
| [0034](0034-calendar-versions.md) | Versions are calendar versions, YYYY.0M.P | accepted |
| [0035](0035-panorama-profiles.md) | Panoramas come in profiles; "strict" sizes are a series of 16-pixel blocks | accepted |
| [0036](0036-joined-recordings-are-the-archive.md) | The joined recording is the archive, named after its camera folder | accepted |
| [0037](0037-stitch-geometry-with-the-lenses-offset.md) | The stitch geometry fits the lenses' offset, with the ground below the rig | proposed |
