# Overview

## Goals
- Make sideline footage (starting with an XbotGo Falcon camera) easy to use for coaches
  of youth and amateur teams.
- Learn computer vision along the way (an explicit secondary goal).
- Build tools that analyze the footage: player positions, homography to a pitch model, etc.
- Possibly later: live capture from the sideline for near-realtime feedback and half-time
  analysis.
- Longer term: a starting point for clubs and coaches who want to build their own setup.
  Commercial sports video systems are often expensive and tie access to your own footage
  to a subscription. OpenPitch aims to show that consumer cameras, a laptop and open
  software can do much of the same, with the footage and everything derived from it
  staying with the people who recorded it. That means local processing without accounts
  or cloud services, open and documented file formats, ordinary hardware, and docs
  (setup, camera settings, the camera rig) that others can follow.

## Scope
- Sports: football (soccer) first, American football second. The design must allow both,
  through a sport-agnostic pitch/field model interface (proposed; see pipeline.md).
- Camera-agnostic: any footage, whatever the camera, resolution, codec or frame rate.
  Planned footage types:
  (a) XbotGo Falcon with auto-tracking, for highlights;
  (b) DJI Osmo Action 6 as a tactical recording of the whole pitch. One camera in Ultra
      Wide FOV (155°) did not cover the pitch well enough, so the plan is two of them side
      by side on a bracket, angled slightly outwards, in Standard FOV. The two recordings
      are synchronized and stitched into one panorama video at ingest, which Studio and
      the pipeline treat like a single fixed camera (proposed,
      [0012](../decisions/0012-two-camera-recordings-become-one-panorama.md),
      [panorama.md](panorama.md)).
- Twin mode: in youth football, players often split into two teams each and play two
  games in parallel, each on roughly half a pitch. Tactical video is analyzed as two views
  of one video (virtual crop, see [0003](../decisions/0003-jsonl-analysis-file-principles.md)).
- Game formats: small-sided games (e.g. 5v5, 7v7, 9v9) on reduced pitches as well as
  11v11 on a full pitch, with match and half lengths that vary by age group. 11v11
  full-pitch recordings are the hardest case and the benchmark for small-player detection
  and for stage 2 (homography) speed on CPU.

## Users and hardware
- Author: dev laptop with an RTX 3080 Mobile (16 GiB VRAM) and a workstation with an
  RTX 4090, running Arch Linux.
- Coaches: Windows or Mac laptops, possibly without a capable GPU. They must be able to do
  analysis from a JSONL file extracted elsewhere.
- Future: a Jetson Orin NX class device on the sideline for live inference.

## Priorities
- MVP: clips first. Coaches get the most value from clips of the footage that they can
  look at and discuss with players. Overlays and analysis come after: they take longer to
  get done and look good.
- Open source on a public repo (free GitHub CI minutes), GPL-3.0-or-later
  ([0001](../decisions/0001-license-gpl-3.0-or-later.md)). Not intended to be monetized.
- The earlier prototype was only a clipping timeline and is being rewritten from scratch.

## Roadmap
Phase 1 was accepted on 2026-11-08. Phases 2-6 are still proposed.

1. Studio clipping MVP (accepted). Little CV needed. Slices:
   - 1a, video index (done): probe metadata, a frame index (pts and keyframes from a packet
     demux, cached on disk), pts <-> frame mapping with tolerance, keyframe snapping,
     content fingerprint, `openpitch probe`.
   - 1b, decoding (done): `decode_keyframe`, `decode_frame` with a small LRU cache, a
     sequential reader for extraction, and correct full-range BT.709 YUV -> RGB.
   - 1c, export (done): `openpitch recode` for sharing, stream-copy clip export
     `openpitch clip` (core + CLI).
   - 1d, Studio timeline (done): preview, playback, timeline with multiple In/Out
     markers shown keyframe-snapped, clips in the annotations file, export as a job;
     preview proxies (DJI LRF, `openpitch proxy`). See [studio.md](studio.md).
   - Then: installers for Windows/macOS (CI matrix), and the two-camera panorama
     (`openpitch stitch`, [panorama.md](panorama.md)) once a test recording from the rig
     exists.
2. Schema and extraction foundation: pydantic models in core, JSONL read/write, CLI
   detect + track on the static tactical camera (also launchable from Studio via the core
   job API, with progress/cancel), Studio loads JSONL and draws boxes on the video.
   Done: analysis schema with resumable writing, `openpitch detect` (tiled),
   `openpitch track` (ByteTrack in NumPy), Studio overlay and both stages as Studio
   jobs, a pitch area drawn in Studio that limits tracking to the pitch, and the ball
   chosen among the detector's candidates (both for static cameras).
   Measured on synthetic matches with ground truth (`openpitch.core.sim`) and on real
   footage against labels made in Studio (`openpitch eval`,
   [0013](../decisions/0013-labels-file-for-ground-truth.md)). The detector can be
   fine-tuned on those labels and the tracker's confident balls, and scored on held-out
   recordings (`openpitch train`, a first version, under
   [0027](../decisions/0027-fine-tuning-the-detector-locally.md), accepted).
3. Pitch model and calibration: manual calibration UI, derived pitch positions,
   top-down pitch diagram view. Built under
   [0019](../decisions/0019-pitch-calibration-from-clicked-landmarks.md) (accepted; the
   calibration lives with the view in the annotations file, not the overlay): a camera
   pose fitted to clicked landmarks for panoramas and single cameras,
   `openpitch pitch`, Analysis > Calibrate pitch and View > Pitch view
   ([calibration.md](calibration.md)). Done ahead of it: compensating the sway of a
   camera on a mast (`openpitch motion`), so that the pitch area holds in every frame
   and calibration will too (pipeline.md, "Camera sway"). Done ahead of it: camera calibration (lens and
   field of view, `openpitch camera`, a full-screen board in Studio; see
   [camera.md](camera.md)), which pitch calibration builds on; fisheye lenses for wide
   FOV settings, fitted from the landmarks or from a camera profile, and shared
   profiles found by camera and mode
   ([0022](../decisions/0022-shared-camera-profiles.md)). Pitch sizes come from a
   per-user library, measured on a map
   ([0021](../decisions/0021-pitch-library-and-measuring-on-a-map.md)). A small-sided game's
   field marked with cones is placed on the calibrated full-size pitch and measured on
   the way ([0024](../decisions/0024-a-field-on-the-calibrated-pitch.md): `openpitch
   pitch field`, the field mode of Calibrate pitch).
   One file per game for tournament days, where a recording holds several short games
   (twin games: four per camera, the same two kits throughout, the sides swapped
   between games), is built under
   [0026](../decisions/0026-game-files-carry-their-view-and-analysis.md) (accepted):
   each playing time is exported without re-encoding (`openpitch clip --period`), taking
   along the view (pitch area, calibration, field, teams named per playing time), the
   events, and the detections and tracks cut from the recording's analysis rather than
   detected again. One file per game is what is shared with coaches and players, and
   what per-player tracking would work on. Recodes can be cropped to the pitch in 16:9
   (`openpitch recode --crop 16:9`), their data carried through the crop, built under
   [0028](../decisions/0028-recodes-cropped-to-the-pitch.md) (accepted).
   A game's data is shared as a small pack (about 2 MB a game instead of about 80),
   beside the video or inside it, which Studio unpacks for coaches to watch and
   annotate (`openpitch pack`, `unpack`, `upload`), built under
   [0029](../decisions/0029-a-data-pack-for-sharing-games.md) (accepted).
   Later: pitch sizes measured by the calibration where no map shows the pitch,
   [0025](../decisions/0025-pitch-sizes-measured-in-the-calibration.md) (accepted, not
   built).
4. Falcon PTZ homography propagation, team assignment (click-to-seed), twin-mode views,
   auto-calibration. Team assignment is built under
   [0020](../decisions/0020-team-assignment-from-shirt-colours.md) (accepted): shirt
   colours of sampled keyframes, clustered per track, seeded and corrected by marks, at
   most one referee and one goalkeeper per team at once (`openpitch teams`;
   [pipeline.md](pipeline.md), "Team assignment").
   The first analysis on top of it is decided in
   [0023](../decisions/0023-smoothed-positions-and-team-shape.md) (accepted):
   positions smoothed per track, and per team over a time range a heatmap, the
   centroid, width and depth of the shape and the time in each third (`openpitch
   shape`, Studio's Team shape panel). Per-player statistics wait for tracks linked
   into people.

   Later analyses (ideas, not decided; each needs a decision record). Most get better
   with panorama and two-camera footage, where the far side is closer and fewer players
   hide each other:
   - **Lines**: each team's players grouped along the pitch into defence, midfield and
     attack, with the height of each line and the gaps between them. Needs the right
     players counted (today a team often has people of the other or none in it), and
     young players often play without lines.
   - **Pressing**: how fast and how many players close down the ball after it is lost.
     Needs the ball and possession.
   - **Possession per team**. First find out how it is counted officially: as far as
     we know, a loose ball is not counted apart, the team stays in possession until the
     other one wins the ball, and some providers count the share of passes instead of
     time. Needs a reliable ball on the ground: "no ball now" stretches, a ball in the
     air told apart (its position on the pitch is wrong then).
   - **Passes and pass completion**: possession passing between players of a team (a
     completed pass) or to the other (a lost one), as suggested events to confirm like
     the whistles. Track ids hold over the second or two of a pass, so this needs no
     full player identity, but it needs touches told apart from dribbles, which a crowd
     of young players hides.
   - **Shots and shots on target**: suggested events, the ball moving fast towards the
     goal and ending near its line. On target needs the ball's height (under the bar),
     which one camera does not measure; a fitted flight curve could estimate it, so the
     coach decides on target or not.
5. Event suggestions (proposed). The pipeline suggests events, people decide:
   - Whistles from the audio track (a steady tone around 2 to 4 kHz): kick-off,
     half-time and full-time suggest the playing time (periods); other whistles mark
     stoppages. Needs no vision, so it can come earlier than the rest. Built:
     `openpitch whistles` and Studio (Analysis > Suggest playing time from whistles)
     suggest the playing time from the referee's whistles (pipeline.md, "Whistles").
   - Kick-offs from positions: both teams in their own halves, the ball still on the
     centre spot (needs pitch calibration). Every kick-off after the first of a half
     follows a goal, conceded by the team that kicks off (needs team assignment), so the
     score can be suggested without seeing the ball cross the line.
   - Set pieces from positions and the ball: corners, goal kicks, throw-ins.
   - Later, models trained on the events coaches mark (like the ball on labels).

   Suggestions are seeded into the annotations file with `source: auto`, `status:
   suggested` and a confidence, so coaches without the analysis see them too, and
   Studio shows them on the timeline as provisional events (drawn apart from the
   coaches' own). Whoever prepares the footage, or a coach, confirms, adjusts (moves or
   re-times, changes the team) or deletes each one
   ([0005](../decisions/0005-per-video-annotations-file.md)); a re-run replaces only
   unreviewed suggestions, so machine output never overwrites what a person decided.
   The playing time from whistles works this way already. The score at
   any moment follows from the accepted goals, which coaches can also mark by hand.
   - A virtual camera for panoramas
     ([0016](../decisions/0016-virtual-camera-paths-for-panoramas.md), accepted): Studio
     shows the panorama as a normal camera view or a Panini overview, and clips carry a
     camera path, set by hand or following the action from the tracking data, so that
     highlights export as normal 1080p videos. Planned order: viewing (pan, tilt, zoom,
     Panini), then paths on clips (keyframes about every 0.5 s, set by hand in Studio
     or suggested by following the ball, else the players near its last position,
     smoothed over about 1 s with a dead zone, zoom 50 to 90° from the players'
     spread), then export rendered from the panorama (from the cameras' originals
     later, if a tight zoom shows it gains detail). Built: all but the originals
     ([panorama.md](panorama.md), "Virtual camera"). Later: whole halves along a
     followed path, as a normal-looking match video for sharing.
6. Live capture on Jetson. A first step that needs no full analysis: checking the
   footage at the pitch before kick-off (exposure, clipped shirts, a ball smeared by a
   slow shutter), since coaches rarely bring a laptop to a game and can only judge a
   playback on the camera ([guide/recording.md](../guide/recording.md)).

CV experiments (detector/tracker comparison, homography) can run alongside phase 1, as
CLI scripts or notebooks for learning.

Project home: the domain openpitch.dev is reserved for a project website (to build
eventually: what OpenPitch does, downloads, documentation), and the GitHub organization
openpitch-dev is created. The repository moves there at some point; nothing in it names
its current location yet, so the move needs no changes in the code or docs.
