# 0024: The pitch played on can be a field placed on the calibrated pitch

- Status: proposed
- Date: 2026-12-05

## Context
Youth games are often played across or inside a full-size pitch, on small fields
marked with cones or flat markers, often two or more games side by side. One camera
films one such field, and with it half or more of the full-size pitch.

Calibration (0019) fits the camera to landmarks of the pitch the view has: its lines
and their crossings. The small field has no lines, only a few cones, often at the
corners. Its size is rarely known, and a satellite map does not show the cones.
Calibrating on the cones alone gives too few, too badly spread points, and no scale
unless the size is known. The full-size pitch has everything the field lacks: lines
across the picture, and a size measured on a map (0021).

Everything after calibration (positions, the pitch view, heatmaps, thirds, the team
shape of 0023) needs the pitch that is played on: its size, which side is which goal,
what is out.

## Decision
- **Two pitches in a view.** The view's pitch and calibration stay what 0019 made them:
  the pitch whose lines the camera is calibrated on (here the full-size one), now
  called the reference pitch where the difference matters. A view may also have a
  **field**: the pitch played on, a rectangle on the reference pitch.
  - A field is its size and markings (a `PitchDims`, markings scaled to small sizes as
    in 0021, goal width settable), and its place: the centre on the reference pitch in
    meters and the angle of its length.
  - Without a field, the reference pitch is the pitch played on, as today.
- **A field is fitted from points clicked in the video, through the calibration.**
  - The user clicks the field's marks in the video, each named as a landmark of the
    field: its corners, the ends of its halfway line, its goal posts. The calibration
    turns each click into a point on the ground of the reference pitch.
  - The field's centre, angle, length and width are fitted to those points by least
    squares. With 4 corners or more points that span both sides, the size comes out of
    the fit, so the field is measured, not entered. With a size entered (or taken from
    the pitch library), 2 points far apart place it.
  - The fit reports each point's distance from its landmark in meters, like the
    calibration, so a wrong click shows.
  - The clicks are stored, in pixels of the reference picture (like the calibration's
    points, 0019), not their ground points: when the camera is calibrated again, the
    field is fitted again from the same clicks. The fit is stored too.
  - Its axes follow 0019's convention as seen from the camera: x along the field's
    length towards its right end, y across towards its far side. The fit picks the
    length as the longer side unless the user swaps them.
- **Positions are given on the field.** When a view has a field, a position is
  projected to the reference pitch as today and then moved into the field's
  coordinates: positions, the outside flag, smoothing, the pitch view and the team
  shape all use the field's size and lines. The reference pitch stays in use only for
  calibrating.
- **The pitch area can come from the field.** The field's rectangle, widened by a margin
  (default 3 m), projected into the picture is a pitch area (the polygon that detection
  and tracking use, [pipeline.md](../design/pipeline.md), "Pitch area"), offered
  instead of drawing one by hand.
- **Where it is set.** In Studio's calibration panel, after the camera is calibrated: a
  field step, with the field's landmarks on a diagram of the field, clicked in the
  video as the pitch landmarks are. On the command line: `openpitch pitch field VIDEO
  -p NAME=X,Y ... [--size LxW]`. The measured size can be added to the pitch library
  (0021) under a name.
- Stored with the view in the annotations file (0005), as a `field` next to `pitch` and
  `calibration`; a later view record supersedes it like the rest. Old readers ignore it
  and see the reference pitch.

## Relation to earlier records
- [0019](0019-pitch-calibration-from-clicked-landmarks.md): unchanged; its pitch is the
  reference pitch. A field adds a step after the calibration, it does not replace any.
  0019's points in meters (a cone at a known place) stay for cones whose place on the
  reference pitch is known.
- [0021](0021-pitch-library-and-measuring-on-a-map.md): the reference pitch is measured
  on a map as before; a field's measured size can go into the library.
- [0023](0023-smoothed-positions-and-team-shape.md): smoothing and the team shape work
  in the field's coordinates. Nothing in them changes but the pitch they get.

## Consequences
- Small-sided and twin games get positions, heatmaps and team shapes on the pitch that
  is played on, and their fields get measured on the way.
- A field's corners inherit the calibration's error: on the far side of a pitch filmed
  from a few meters up, about a metre. A field placed with points on both its near and
  far sides is better than one fitted from its near corners only.
- The field must lie on the reference pitch's ground (one plane); a field on a separate
  pitch needs a calibration of its own.
- Open: several fields in one view (a camera that films two games side by side), which
  twin mode's views (0003) would give; fields that are not rectangles.
