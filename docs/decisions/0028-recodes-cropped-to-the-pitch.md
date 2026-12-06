# 0028: Recodes can be cropped to the pitch, in 16:9

- Status: proposed
- Date: 2026-12-06

## Context
Cameras on a mast are often set to 4:3 (the DJI Osmo Action's 3840x2880, for example)
for a taller field of view, so the whole pitch fits when the camera stands close.
Most of that picture is not the pitch: on a small-sided game filmed from the sideline,
the pitch area spans about a fifth of the picture's height, the rest is sky, trees and
the ground in front of the camera. Screens, phones held sideways and video sites are
16:9.

Game files (0026) are what coaches and players watch, usually as a recode at a lower
resolution. Cutting the sky away before scaling down keeps more pixels on the players:
a 16:9 crop tight around a pitch area of 2800 px, recoded to 1080p, keeps 0.69 of each
source pixel's size, against 0.375 for the whole 4:3 picture at 1080p.

The view already knows where the pitch is: its pitch area (drawn, transferred, or made
from the field, 0024) and, when calibrated, where a person standing on the far side
reaches up to.

0026 carries a file's data through a recode that scales, and left one that crops open.

## Decision
- **`openpitch recode` can crop**, before scaling: `--crop 16:9` (or another ratio)
  chooses the rectangle from the view, `--crop X,Y,W,H` gives it in source pixels.
  Nothing else changes about recoding.
- **The rectangle is chosen around the pitch.**
  - It starts from the bounding box of the view's pitch area.
  - It is widened upwards by a person's height (2 m) at the far side, from the
    calibration, so heads at the far touchline are kept; without a calibration, by a
    share of the area's height.
  - It gets a margin around (default 5% of its size), and is grown to the ratio around
    its centre, then moved inside the picture.
  - `--crop-fit tight` (default) keeps it this small; `--crop-fit width` uses the
    picture's whole width and only cuts above and below.
  - When the area does not fit the ratio at the picture's size, the crop takes the
    picture's full width and centres on the area, and the command says how much of the
    area is cut.
- **The crop is part of the lineage.** The recode's provenance step (0010) gains
  `crop: [x, y, w, h]` in its source's pixels. A pixel of the recode maps back as
  `source = crop origin + recode pixel x (crop size / recode size)`. Readers that do
  not know the field fall back to a scale, which is wrong for a cropped file; tools that
  map pixels require this version.
- **Data is carried through a crop like through a scale** (0026):
  - Boxes are moved and scaled; boxes that end up outside the picture are dropped,
    boxes cut by the edge are clipped to it.
  - The pitch area, the calibration's clicked points and the field's clicks are moved
    and scaled the same way; a polygon is clipped to the picture.
  - The calibration's camera is carried exactly, not fitted again: the lens's principal
    point moves with the crop's origin and its focal length scales; the camera's place
    and angles stay. A camera profile's lens (0022) is mapped through the lineage the
    same way, so a cropped file keeps its profile.
- **Studio** offers the crop when exporting a recode, showing the rectangle on the
  picture so it can be checked and moved before the export runs.

## Relation to earlier records
- [0010](0010-video-files-carry-provenance.md): a step gains a crop; times map as before.
- [0026](0026-game-files-carry-their-view-and-analysis.md): its open question
  (carrying through a crop) is settled here for crops by a rectangle. Twin mode's crops
  of one picture into two views (0003) still need views of their own.
- [0019](0019-pitch-calibration-from-clicked-landmarks.md),
  [0022](0022-shared-camera-profiles.md): a camera and a lens carry through a crop
  exactly.
- [0024](0024-a-field-on-the-calibrated-pitch.md): a field's area is a pitch area; the
  crop can be chosen around it.

## Consequences
- Game files show the game, in the shape screens have, with players about twice as
  large at the same resolution.
- What is cut is gone from the game file: a ball kicked high out of the crop, or a
  coach on the near touchline below it. The width fit keeps more of it.
- A crop cannot be undone from the recode; the recording is where everything still is.
- A view whose pitch area changes after the export does not change the export's crop.
