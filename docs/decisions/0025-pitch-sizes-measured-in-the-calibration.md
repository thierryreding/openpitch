# 0025: Pitch sizes can be measured by the calibration

- Status: accepted
- Date: 2026-12-06

## Context
A calibration (0019) fits the camera to landmarks of a pitch whose sizes are known:
entered, taken from the pitch library, or measured on a satellite map (0021). Each of
those can fail:
- A map's picture can be years old, older than the pitch's markings, or too coarse to
  show them.
- Markings are set by the rules for a full-size pitch (penalty area 16.5 x 40.32 m, goal
  area 5.5 x 18.32 m, penalty spot 11 m, centre circle 9.15 m, goal 7.32 m), but the
  pitch's length and width vary from ground to ground, and youth or club pitches do not
  always keep the standard markings.
- Typing sizes from memory is a guess.

Yet the video shows the pitch. A camera that sees half of it sees one end's boxes, the
halfway line and a touchline: their places in the picture say how far apart they are,
once one length is known. A wrong size today shows only as large residuals, without
saying which size is wrong.

## Decision
- **Every size of the pitch is known or measured.** The sizes are the pitch's length and
  width and its markings (penalty area, goal area, penalty spot, centre circle, goal
  width: the fields of `PitchDims`). Each is either known (entered, from the library or
  a map, or the standard value) or measured: fitted by the calibration. By default all
  are known, as today.
- **The calibration fits the measured sizes with the camera.** They are extra unknowns
  of the same least-squares fit, as a lens's focal length is when the lens is unknown:
  the landmarks' places on the pitch follow from the sizes being fitted. A size can only
  be fitted when clicked landmarks depend on it (the length needs a landmark on the
  halfway line or the far goal line and one at the near end); the fit says so when one
  cannot be.
- **The scale must come from somewhere.** A pitch twice as large seen from twice as high
  looks the same, so at least one length must be known: a size not measured, or **the
  camera's height** above the ground, which can be entered (a mast's height is often
  known). Without one, the calibration refuses to measure.
- **Each measured size is shown with its uncertainty**, from the fit's covariance (for
  example "length 98.4 ± 0.6 m"), so a size the points hardly constrain is visible as
  such. Known sizes that do not fit the picture show, as now, as large residuals;
  measuring a size is then the way to find out which one is off.
- **Stored with the calibration.** The view's pitch (0019) holds the sizes in use,
  measured ones included; the calibration records which were measured, and the camera
  height if it was entered. A measured pitch can be saved to the library (0021), marked
  as measured from a video.
- **Where it is set.** In Studio's calibration panel, each size row gets a "measure"
  checkbox, and the camera height an optional field; measured sizes show their value
  and uncertainty in place of the typed one. On the command line: `openpitch pitch
  calibrate --measure length,width` (or `penalty_area`, `goal_area`, `spot`, `circle`,
  `goal`, `all-but-markings`), and `--camera-height H`.

## Relation to earlier records
- [0019](0019-pitch-calibration-from-clicked-landmarks.md): its pitch model and fit are
  kept; sizes "entered by the user" may now also be measured by the fit.
- [0021](0021-pitch-library-and-measuring-on-a-map.md): the map stays one way to know a
  pitch's size; this is another, and they combine (the map's length and width known,
  the boxes measured, or the other way round). Library entries say where their size
  came from.
- [0024](0024-a-field-on-the-calibrated-pitch.md): a field is placed on the calibrated
  pitch whatever way its sizes were found; only the scale matters for the field's size.

## Consequences
- A pitch with standard boxes is measured from the video alone, with no map.
- A pitch with non-standard boxes is calibrated without guessing them, given its length
  and width or the camera's height.
- More unknowns need more and better spread points: measuring the length and width
  from half a pitch needs the halfway line and a touchline clicked as well as the boxes.
- The measured sizes are only as good as the clicks; the uncertainty says how good.
