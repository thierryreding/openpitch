# 0035: Panoramas come in profiles; "strict" sizes are a series of 16-pixel blocks

- Status: accepted
- Date: 2026-12-13

## Context
The stitch sizes a panorama by the angles it covers: the azimuth both cameras see, and
the elevations of the top and bottom edges, at the cameras' focal length (0012,
docs/design/panorama.md). A match on a mast at the touchline gave 5606 x 2270 at
`--top 4 --bottom -55`. Recodes for the coaches then end up at sizes like 3556 x 1440:
any even size, a different one for each rig and crop, never a whole number of codec
blocks, and only roughly a fixed scale of the original.

Video codecs code 16 x 16 blocks (H.264) or up to 64 x 64 (HEVC), and pad and crop the
rest. That works, but sizes that are whole blocks, and recodes that are an exact
fraction of the original, are simpler to reason about, scale without fractional pixels,
and keep the virtual camera's mapping between a recode and its panorama an exact
factor.

A panorama pixel's direction comes from the layout (`theta0`, `h0`, `focal`, width and
height). Changing the size changes how much angle the panorama covers, or its scale,
and nothing else: there is no overlap to redo.

## Decision
- **The stitch has profiles.** `openpitch stitch --profile` chooses how the panorama is
  sized; the profile is stored in the panorama spec of its `.stitch.json`.
- **"normal"** is the sizing so far: the requested or automatic crop at the cameras'
  focal length, rounded up to even sizes. Stitch files without a profile are normal.
- **"strict"** sizes the panorama from one series: **352 n x 144 n pixels** (22:9, 22 n
  by 9 n blocks of 16 x 16), for example n = 16: 5632 x 2304, n = 10: 3520 x 1440,
  n = 8: 2816 x 1152, n = 5: 1760 x 720.
  - The requested crop (or the automatic one) is the least the panorama shows. If it is
    wider than 22:9, rows are added at the bottom (the near side); if narrower, columns
    are added at both sides equally.
  - That size is scaled to the nearest member of the series: the focal length changes by
    at most about 3%, and nothing of the crop is lost.
  - A recode to a height of the series (`--height 1440`, 1152, 720) is then exactly a
    member too, at an exact fraction of the panorama.
- **strict is the default** for new stitches; `--profile normal` keeps the sizing so far.

## Relation to earlier records
- [0012](0012-two-camera-recordings-become-one-panorama.md): the cylindrical panorama and its
  layout are unchanged; only how its size is chosen.

## Consequences
- Panoramas and their recodes have a few known sizes: 3520 x 1440 is the coach recode of
  a 5632 x 2304 panorama.
- A strict panorama shows a little more than asked (here about 1 degree of azimuth and
  0.4 degrees at the bottom) or is scaled by a few percent.
- Panoramas from other rigs have the same aspect ratio. A much wider rig (more than
  22:9 at the crop it needs) gets more rows of ground; a narrower one more columns.
