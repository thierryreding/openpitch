# 0023: Positions are smoothed per track on load, and the first analysis is the team shape

- Status: accepted
- Date: 2026-11-27

## Context
Positions on the pitch (0019) and teams (0020) exist. They are the input of the first
real analysis for coaches. Two things stand in the way.

Raw positions are too noisy for distances and speeds:
- A position is the bottom centre of the box, projected onto the ground, per frame. The
  box's bottom jitters by a few pixels from frame to frame, more on large boxes.
- How many meters a pixel covers depends on the point. Near the camera it is a few
  centimetres. On the far side of a pitch filmed from a 5 m mast, one pixel down the
  picture is about a metre of depth, and much less across.
- Summed over 60 frames a second, that jitter adds up. A player standing still on the
  far side "runs" several meters a second.
- Tracks have gaps (occlusions, the detection stride, frames outside the playing time),
  and frames are not evenly spaced in time.

Tracks are not people:
- On a real half, tracking gives about 990 tracks. The tracker switches identities on
  crowded boxes, and the team assignment splits tracks where the shirt colours change
  (pipeline.md, "Team assignment").
- So per-player statistics (distance run, top speed, a player's heatmap) need tracks
  linked into people first. That does not exist yet.
- Team-level statistics do not need it. At any moment, the team's players are the
  tracks assigned to the team at that moment, whoever they are.

## Decision
- **Smoothing: a constant-velocity Kalman filter with a Rauch-Tung-Striebel (RTS)
  smoother, per track segment, in pitch meters.**
  - The state is the position and the velocity. The process noise is white
    acceleration, larger for the ball (kicks) than for people.
  - Steps are the time between two detections from their pts, never a frame count. So
    a stride or a missing frame is just a longer step.
  - A segment ends where its track ends, where its class changes (team, role: a
    different person), or at a gap longer than a limit (default 1 s). Gaps are not
    bridged.
  - The measurement noise of each detection is its pixel error (a floor plus a share
    of the box's height) times the calibration's meters per pixel at that point: the
    2x2 Jacobian of the pixel-to-pitch mapping, by finite differences. So a far
    detection counts less along the depth than across, and a near one counts a lot.
  - A detection too far from the prediction for its noise (a gate on the Mahalanobis
    distance) is skipped as a wrong box or an identity switch.
  - Why this filter:
    - It takes uneven time steps and a per-detection, direction-dependent noise as they
      come. A Savitzky-Golay fit assumes even sampling and one noise for all points,
      and fits the ends of a segment poorly.
    - It gives velocity with the position, for speeds later.
    - It is the same motion model the tracker already uses (ByteTrack, pipeline.md),
      in NumPy, with no new dependency.
    - The RTS pass uses the detections after a point too, so there is no lag.
- **Smoothed positions are derived on load and never stored**, like `pitch_xy` (0003,
  0019) and the team assignment (0020). Changing the calibration, the marks or the
  smoothing settings needs no new file.
- **Team shape over a time range.**
  - The range is a period (the playing time marked in Studio), a clip, a selection
    (from and to, in seconds), or the whole analysis.
  - The smoothed segments are sampled on an even time grid (default 0.2 s). Each
    sample of the grid weighs the same, so the result is a share of time, whatever
    the frame rate, stride or gaps.
  - Per team, from its players (role `player`; tracks without a team are left out):
    - a heatmap of positions on a grid of the pitch (default 1 m cells), in
      player-seconds per cell;
    - the centroid (the mean position at each instant, then its mean over the range);
    - the width (across, y) and depth (along, x) of the team shape at each instant,
      then their mean;
    - the share of player-time in each third along the length (left, middle, right as
      seen from the camera).
  - **Goalkeepers are not in the shape.** They are classes of their own (0020), and a
    goalkeeper in goal would set the depth of the team every time. They get their own
    heatmap and thirds. The side a team defends is the side its goalkeeper is on during
    the range, when the goalkeeper is known; thirds are then also named defensive,
    middle and attacking.
  - **Outliers.** Positions flagged outside the pitch (0019) are left out. Width and
    depth leave out the outermost player at each side when at least 8 players are
    present, so one wrongly assigned person (a player of the other team, a substitute
    along the line) cannot set them. They read a little smaller than the full extent,
    by design. An instant with fewer than 4 players of a team has no shape.
- **Where it shows (0014):**
  - `openpitch shape ANALYSIS` writes CSV: the summary per team and class, a time
    series of the shape per instant, and the heatmaps. It also writes a PNG of each
    heatmap over the pitch's lines, with no plotting library.
  - Studio, later: a panel for a time range (a period, a clip, or the timeline's
    selection) with the heatmaps on the pitch diagram, the centroid and the mean width
    and depth, and the thirds. It calls the same core code. This record does not build
    it.

## Relation to earlier records
- Follows [0003](0003-jsonl-analysis-file-principles.md) and
  [0019](0019-pitch-calibration-from-clicked-landmarks.md): positions stay derived on
  load. Smoothing is one more derived step after the projection.
- Uses [0020](0020-team-assignment-from-shirt-colours.md)'s segments as they are: its
  classes, and its splits at identity switches, which also end a smoothed segment.
- Follows [0014](0014-every-analysis-is-an-openpitch-tool.md): the analysis is a
  command first.

## Consequences
- Distances and speeds of a track segment become meaningful. Smoothing cuts the error
  of a segment's distance by a large factor on synthetic tracks
  ([pipeline.md](../design/pipeline.md), "Smoothed positions").
- Coaches get a first team analysis from the analysis file and the annotations, on a
  laptop without a GPU and without the video.
- The settings (pixel error, process noise, gate) are first guesses, checked on
  synthetic tracks only. Positions against ground truth are still not measured.
- A wrong calibration or a wrong pitch size moves every number. The shape is only as
  good as `openpitch pitch check` says the calibration is.
- Open:
  - per-player statistics (distance, speed, heatmap of one player) need tracks linked
    into people across identity switches and gaps: a later record;
  - ball possession, and the team shape in and out of possession, need the ball to be
    found more reliably than today (pipeline.md, "Ball");
  - the ball's height (positions in the air are approximate);
  - which way a team plays when no goalkeeper is known (an option, or the kick-off
    from positions, phase 5).
