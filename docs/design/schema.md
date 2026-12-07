# OpenPitch: JSONL Schema (draft v0)

Status: DRAFT for review. The principles are accepted in
[0003](../decisions/0003-jsonl-analysis-file-principles.md),
[0004](../decisions/0004-overlay-file-for-user-corrections.md) (overlay) and proposed in
[0005](../decisions/0005-per-video-annotations-file.md) (annotations). Field-level details
below may still change. Eventually these definitions live in pydantic models in
`src/openpitch/core` (the models are the source of truth). Once they exist, this doc is
replaced by docs generated from them.

Implemented (`openpitch.core.schema.analysis`, `schema_version` 0): `header`,
`calibration` and `frame` with detections. The header also records `params` (stage,
detector, tiling, stride, frame range): a run resumes only a file with the same header
(ignoring `created_at` and `openpitch_version`), and never overwrites another analysis.
Detections are written with bbox and foot to 0.1 px and conf to 3 decimals. Default file
name: `<video file name>.analysis.jsonl` next to the video
(`<video file name>.<view id>.analysis.jsonl` for other views); Studio loads the first one
next to the video whose fingerprint matches.

## Principles
- One JSONL file per analyzed *view* (video + optional crop + pitch model). Twin mode = two files, same video.
- Append-only: first line is the header, then records are appended as analysis progresses. Studio can tail a growing file (live capture later).
- Every line has a `type` field (discriminated union in pydantic): `header`, `calibration`, `frame`.
- pts (presentation timestamp, in stream time_base units) is the source of truth for time. `frame` index is stored too.
- Image coordinates are in source-video pixels (never crop-relative). The crop is only recorded in the header.
- Pitch coordinates are in meters, in a coordinate system defined by the pitch model (origin and axes documented there).
- Frames that were not analyzed (e.g. stride > 1) are simply absent.

## Line type: `header` (first line, exactly one)
| field | notes |
|---|---|
| `schema_version` | integer, bumped on breaking changes |
| `created_at`, `openpitch_version` | provenance |
| `models` | list of `{role, name, version_or_hash}` (detector, tracker, keypoint model, ...) |
| `video` | `{path_hint, content_hash, width, height, fps_nominal, time_base, duration_pts, codec, pix_fmt, color_range, color_space, frame_count}` |
| `source` | `{camera, view_type: tracking\|tactical, camera_motion: static\|ptz, lens: {profile, distortion}}` |
| `view` | `{id, sport: soccer\|american_football, pitch_model: {name, variant}, crop: {x, y, w, h}\|null}` |
| `teams` | list of `{id, label?, color?}` defining the team ids used in detections. Never filled: [0020](../decisions/0020-team-assignment-from-shirt-colours.md) puts team names with the view in the annotations file and derives teams per track on load. Kept for a detector that outputs teams itself. |
| `derived_from` | optional, set when the file was cut from a recording's analysis, not computed ([0026](../decisions/0026-game-files-carry-their-view-and-analysis.md)): `{content_hash, path_hint?, file?, pts_start, pts_end, time_base}`, the recording, the analysis file it was cut from and the range in its pts. The colour samples and motion files' headers have it too. |

`path_hint` is informational only; the `content_hash` is how Studio matches analysis to footage on another machine. It is the sampled fingerprint `opfp1:...` (see [0008](../decisions/0008-sampled-content-fingerprint.md)).

## Line type: `calibration` (zero or more, keyframes)
| field | notes |
|---|---|
| `id` | referenced by frames |
| `frame`, `pts` | where it applies |
| `method` | `manual` \| `auto` \| `propagated` |
| `points` | list of `{name?, image: [x, y], pitch: [x, y]}` correspondences (empty if propagated) |
| `homography` | 3x3, row-major, image -> pitch |
| `error` | reprojection error (pitch units) when computed |

## Line type: `frame`
| field | notes |
|---|---|
| `frame`, `pts` | |
| `homography` | optional 3x3 image -> pitch. Present for moving cameras (per frame). Absent for static cameras. |
| `homography_quality` | optional score |
| `calibration_id` | optional; which calibration this frame derives from |
| `detections` | list, see below |

Resolution rule: use the frame's own `homography` if present, otherwise the most recent
`calibration` record at or before the frame.

### Detection
| field | notes |
|---|---|
| `track_id` | integer, stable within a file; null if untracked. For `ball`: set only on the chosen ball, one id per segment of its path (all other ball candidates are null) |
| `cls` | `player` \| `goalkeeper` \| `referee` \| `ball` \| ... (sport-dependent) |
| `conf` | detector confidence |
| `bbox` | `[x1, y1, x2, y2]` source pixels |
| `foot` | optional `[x, y]` image point used for ground position |
| `team` | team id from header `teams` for player detections; null if unassigned/unknown. Never written by OpenPitch: teams are derived on load per track segment from the colour samples and the marks ([0020](../decisions/0020-team-assignment-from-shirt-colours.md)), which win over this field. |
| `interpolated` | `true` on a position that was filled in, not detected: the chosen ball across a short gap of its path (tracking, [pipeline.md](pipeline.md), "Ball"). Written only when true. Older files load with it false. OpenPitch versions from before the field ignore it (pydantic drops unknown fields) and take a filled ball for a detected one. |

## Overlay file (user corrections), never built
[0020](../decisions/0020-team-assignment-from-shirt-colours.md) dropped it: team
and role corrections and team seeds are `team_mark` records in the annotations file,
and manual calibration went there with 0019. The draft below is kept for reference.
Manual corrections made in Studio are NOT written into the analysis file. They go into a separate
overlay file next to it, so the machine output stays untouched and re-extraction does not lose edits.
Draft (not finalized): same JSONL style, header referencing the analysis file (view id, video hash), then
records such as:
- team/role override: `{type:"override", track_id, frames:[start,end]|null, team, cls}` (e.g. mark a track as referee)
- team seed: `{type:"team_seed", frame, track_id, team}` (user clicked a player of a team; used as prototype for assignment)
- manual calibration: `{type:"calibration", ...}` same shape as in the analysis file, with `method: manual` (DECIDED: manual calibration lives in the overlay)
Studio/core resolve analysis + overlay on load (overlay wins). Manual calibration can be created before
extraction (the pipeline reads it as an anchor) or after (auto result was bad, re-run the projection stage).
DECIDED: pitch positions (`pitch_xy`) are NOT stored in the analysis file. They are derived data: core
computes them on load (or per displayed frame) from the image-space foot point and the resolved homography
(overlay manual calibration wins over analysis calibration). Can be added back as an optional cache later if needed.

## Annotations file (per video, human-authored), PROPOSED
Implemented so far (`openpitch.core.schema.annotations`, `schema_version` 0): `header`
(with `video: {content_hash, path_hint, time_base}`), `event`, `delete`, and `view` with
`id`, `label` and the pitch area (`area: [[x, y], ...]`, source pixels; `area_from:
{content_hash, path_hint, inliers, error}` when it was taken over from another recording
rather than drawn), the pitch (`pitch: {sport, length, width, penalty_depth,
penalty_width, goal_area_depth, goal_area_width, penalty_spot, circle_radius,
goal_width}`, meters) and the pitch calibration (`calibration`, below); a later `view`
with the same id supersedes it, and changing one of its fields writes the view again
with the others kept. `crop` and `sport` of the view are still to come.

Teams ([0020](../decisions/0020-team-assignment-from-shirt-colours.md);
[pipeline.md](pipeline.md), "Team assignment"): a view may carry `teams: [{id, label?,
color?}]` (id 0 or 1, display colour `#rrggbb`), and the file holds `team_mark`
records: `{type: "team_mark", id, view_id, frame, pts, bbox: [x1, y1, x2, y2], team?,
role: player|goalkeeper|substitute|referee|other, author?, created_at}`. Players,
goalkeepers and substitutes ([0030](../decisions/0030-substitutes-carried-marks-and-colours-per-game.md))
have `team` 0 or 1, referees and others none. A mark says who the person in `bbox`
(source pixels) at `frame` is; it is matched to the detection at the nearest analyzed
frame, never by track id. A later mark with the same id supersedes it, `delete`
removes it, `data compact` keeps the live ones. OpenPitch versions from before marks
refuse a file that has them (an unknown record type). Playing time (an `event` with
`event_type: "period"`) may carry `teams: [{id, label?, color?}]`, the names and colours
of its teams where they differ from the view's (a tournament day's games, [0026](../decisions/0026-game-files-carry-their-view-and-analysis.md), 0030):
within it they replace the view's. Other events never
have it.

Pitch calibration ([0019](../decisions/0019-pitch-calibration-from-clicked-landmarks.md),
proposed; [calibration.md](calibration.md)): `calibration: {points, lens, pose?, fit?,
author?, created_at}`.
- `points`: `[{name?, pitch?, image: [x, y], pts?}]`, a landmark `name` of the pitch
  model or a `pitch` position in meters (one of the two), the pixel in the reference
  picture (the motion file's first reference), and the frame it was clicked on.
- `lens`: `{kind: "pinhole", width, height, fx, fy, cx, cy, distortion: [k1, k2, p1,
  p2, k3], source: profile|known|fitted|given, note?}` or `{kind: "cylinder", width,
  height, layout_width, layout_height, focal, theta0, h0, source: "stitch"}`; pixels are
  continuous (pixel `i` covers `[i, i + 1)`).
- `pose`: `{position: [x, y, z], rotation: [rx, ry, rz]}`, the camera's position in
  pitch meters (z: height) and the rotation vector (radians) from pitch to camera
  directions. Absent while there are fewer than 4 points.
- `fit`: `{points, rms_m, max_m, rms_px, rms_deg, redundancy, residuals: [{key,
  ground_m, image_px}]}`. Studio writes clips as `event_type: "clip"`, and playing time
(kick-off to the half-time whistle, and so on) as spans with `event_type: "period"`. The file is
`<video file name>.annotations.jsonl` next to the video, or in the user data directory
for videos in read-only folders ([0011](../decisions/0011-annotations-file-location.md)).
A torn last line (a crash during a write) is skipped on load and cut off by the next
append; a damaged line anywhere else is an error. A writer remembers the file's device, inode,
size and modification time as loaded and after each of its own appends; before it
appends, it reloads the file if anyone else changed it (another program appended, or
`openpitch data compact` or `move-back` replaced or moved it,
[0018](../decisions/0018-tidying-up-per-video-data.md)). The labels file does the same.

Coach annotations (goals, corners, notes) and clips. Tied to a *video*, not to a view or analysis, so it
works on a laptop that has no analysis JSONL at all. Same conventions: JSONL, `type`-discriminated pydantic
union, append-only. Small files that coaches can send around.
| record `type` | fields |
|---|---|
| `header` | `kind: "annotations"`, `schema_version`, `video` (content hash etc.), `derived_from?` (the lineage steps copied from the video's `org.openpitch.provenance` tag, original first: `op`, `source {content_hash, file_name, width, height, time_base}`, `pts_offset`, a recode's `crop?` `[x, y, w, h]` (0028), see [0010](../decisions/0010-video-files-carry-provenance.md); set when the video is a game segment or a recode) |
| `view` | `id`, `label` (e.g. "Pitch A"), `crop: {x, y, w, h}\|null`, `area: [[x, y], ...]\|null` (pitch area polygon), `sport`, `pitch_model`. Defines the views of a game (twin mode = two views). Analysis file headers copy the view they were run on. |
| `event` | `id`, `event_type` (goal, corner, free_kick, foul, kickoff, ... sport vocabulary, free text allowed; plain `clip` for a coach-made clip with no semantic type), `title?`, `view_id?` (which view/twin game it belongs to; a goal on pitch A is not a goal on pitch B), `pts` or `pts_start`/`pts_end`, `team?` (plain label such as home/away, since team ids belong to views), `point?` (image `[x, y]`), `note?`, `tags?`, `clip_id?`, `source: manual\|auto`, `status?: suggested\|confirmed`, `generator?`, `confidence?`, `camera_path?` (clips of a panorama, below), `author`, `created_at` |
| `delete` | `id` (tombstone), `reason?: replaced` (a newer run took over an unreviewed suggestion; any other delete of a suggestion rejects it) |
- Edits and deletes are appended: a later record with the same `id` supersedes the earlier one; `delete` hides it.
- Machine suggestions (the playing time from whistles; later goals, corners) are seeded into this file as `event` records with `source: auto`, `status: suggested`, `generator {stage, version, params}` (a digest of the settings) and `confidence`, so coaches without the analysis see them. Their `id` comes from the video, stage, type and time (`auto_id`), so files of coaches who ran the same detector merge without duplicates. A person reviews by editing: confirming or adjusting appends the event again with `status: confirmed`, deleting rejects it. A later run (`Annotations.seed`) replaces only unreviewed suggestions of its stage, removing them with `delete` `reason: replaced`, and leaves out moments a person confirmed, adjusted or rejected (overlapping spans, points within a tolerance). Bulk per-frame machine output (detections, tracks, motion, calibration) never goes here.
- Multi-coach: files merge by `id`; `author` says who wrote what.
- Camera paths ([0016](../decisions/0016-virtual-camera-paths-for-panoramas.md), [panorama.md](panorama.md), "Camera paths"): a clip of a panorama may carry `camera_path: {keys: [{pts, yaw, pitch, fov}, ...], layout?, source: manual|auto, status?: suggested|confirmed, generator?}`. Keys are in strictly increasing pts, angles in degrees in the panorama's cylinder frame; `layout` is the short digest of the panorama layout the path was made for (`camerapath.layout_id`). A followed path is a suggestion like an automatic event: a later run of the follower replaces only a path that is still `suggested`, never a confirmed or hand-made one; editing a suggested path confirms it. A clip without a path shows and exports as before.
- Unknown fields: records are read with pydantic's default, which ignores fields it does not know (`extra` is never `forbid` here). So an older OpenPitch reads a clip with a `camera_path` (it shows and exports it unframed), and a path read by an OpenPitch that knows fewer of its fields loses only those. An older OpenPitch that edits such a clip writes it again without the path (0016). New optional fields therefore need no `schema_version` bump.
- Live capture later: a sideline tap appends an `event` line immediately.
- There is no separate `clip` record. A clip is an `event` with `pts_start`/`pts_end`: a virtual clip that is never a separate file unless exported. Studio lists a video's events; selecting one jumps to it on the timeline. Stored pts are exactly what the coach marked; keyframe snapping is applied at export time. Point events (e.g. a goal) can export with a configurable pre/post roll. These are not the ingest-pass game segments (see [workflows.md](workflows.md)).

## Example (abbreviated)
```jsonl
{"type":"header","schema_version":0,"video":{"content_hash":"opfp1:...","width":3840,"height":2160},"source":{"camera":"xbotgo-falcon","view_type":"tracking","camera_motion":"ptz"},"view":{"id":"v1","sport":"soccer","pitch_model":{"name":"soccer-fifa","variant":"full"},"crop":null}}
{"type":"calibration","id":"c1","frame":0,"pts":0,"method":"manual","points":[{"name":"corner_tl","image":[412.0,300.5],"pitch":[0.0,0.0]}],"homography":[1,0,0,0,1,0,0,0,1],"error":0.12}
{"type":"frame","frame":0,"pts":0,"calibration_id":"c1","homography":[1,0,0,0,1,0,0,0,1],"detections":[{"track_id":7,"cls":"player","conf":0.91,"bbox":[100,200,160,330],"team":0}]}
```

## Motion file (per video, machine output)
`openpitch.core.schema.motion`, `schema_version` 0: how a static camera moved (sway, a
knock; [pipeline.md](pipeline.md), "Camera sway"). `<video file name>.motion.jsonl`, next
to the video or in the user data directory like analyses. Append-only; a run with the
same header continues.

| type | fields |
|---|---|
| `header` | `kind: "motion"`, `video` (as in the analysis header), `params` (how it was measured) |
| `reference` | `id`, `frame`, `pts`; from this frame on, homographies map to this frame's picture. The first is the picture the pitch area and calibration were drawn on; a later one (after a knock) has `to_previous` (its picture mapped to the previous reference's, row-major 3x3) if that could be measured. |
| `frame` | `frame`, `pts`, `h` (the frame's picture mapped to the current reference's, row-major 3x3; omitted while within a pixel of it), `error` (median reprojection error of the matched background, px) |

A tracked analysis made with motion records the motion file's name and content digest
in `params.motion`; its detections keep their source pixels.

## Whistles file (per video, machine output)
`openpitch.core.schema.whistles`, `schema_version` 0: the whistle-like sounds in a
video's audio ([pipeline.md](pipeline.md), "Whistles"). `<video file name>.whistles.jsonl`
next to the video, else in the user data directory (`whistles/<scheme>-<digest>.whistles.jsonl`,
[0011](../decisions/0011-annotations-file-location.md)). Written whole by every run of
`openpitch whistles` or Studio's Suggest playing time from whistles, replacing the
previous one: it is regenerated, never edited or resumed.

| type | fields |
|---|---|
| `header` | `kind: "whistles"`, `video: {content_hash, path_hint, time_base, start_pts}`, `duration` (s of audio), `recorded` (wall-clock start, if known), `params: {whistle, referee}` (the detector settings), `referee_pitch` (Hz, from all recordings analyzed together; null: too few clear whistles) |
| `whistle` | `pts` (video pts at its start), `start`, `end` (s of the stream timeline), `pitch`, `sweep`, `jitter` (Hz), `tonality`, `peak` (dB), `kind: short\|long`, `series`, `referee` |

The suggested playing time itself goes into the annotations file as `period`
suggestions; this file is only the evidence, for Studio's whistle ticks.

## Colour samples file (per detection run, machine output)
[0020](../decisions/0020-team-assignment-from-shirt-colours.md); implemented as
`openpitch.core.schema.colors`, `schema_version` 0, written by `openpitch teams sample`.
Named after the detection analysis (`x.analysis.jsonl` -> `x.colors.jsonl`), next to the
analysis it was made from, else in the user data directory with the analyses
(`analyses/<scheme>-<digest>[.<view>].colors.jsonl`). Append-only; a run with the same
header continues, a file of another run is replaced.

| type | fields |
|---|---|
| `header` | `kind: "colors"`, `video` (as in the analysis header), `detections: {file, digest}` (the detection run: its file name and `params_digest` of its parameters; a tracked analysis made from it matches by the digest), `params: {sample, shirt, periods?}` |
| `frame` | `frame`, `pts`, `samples: [{index, bbox, colors: [[L, a, b, weight], ...], shirt}]`: per detection (its index in the analysis frame and its box) the dominant shirt colours in CIELAB (D65), heaviest first, weights summing to 1, and the share of the shirt region left after removing the grass |

## Data pack (per game, for sharing)
[0029](../decisions/0029-a-data-pack-for-sharing-games.md); `openpitch.core.pack`,
format version 1. A ZIP file of LZMA-compressed members, `<video file name>.opk`
beside the video or inside it (see [sharing.md](sharing.md), "Data packs"):

| member | content |
|---|---|
| `manifest.json` | `format: "openpitch-pack"`, `version`, `video: {content_hash, path_hint, time_base}` (null inside a video), `parts: {annotations?: {file}, tracks?: {file, classes, columns: {name: dtype}, frames, detections, all_detections}, colors?: {file, samples}}` |
| `annotations.jsonl` | the annotations file as it is |
| `tracks/header.json` | the tracks file's header line |
| `tracks/<column>.<dtype>` | little-endian integer columns (dtypes in `columns`). Per analyzed frame: `frame`, `pts` (deltas from the previous frame), `count` (its tracked detections). Per tracked detection, in file order: `track`, `cls` (index into `classes`), `conf` (thousandths), `x`, `y`, `w`, `h` (half pixels, each the delta from the same track's previous detection), `flags` (1 interpolated, 2 foot, 4 team). Per detection with a foot: `foot_x`, `foot_y` (half pixels from the box's bottom centre); with a team: `team` |
| `tracks/calibrations.jsonl` | the tracks file's `calibration` lines, if any |
| `tracks/frames.jsonl` | `[frame number in order, {fields}]` for frames with fields other than `frame`, `pts`, `detections` (a homography) |
| `tracks/detections.jsonl` | `[detection number, {fields}]` for fields the columns do not hold |
| `colors/header.json` | the colour samples file's header line |
| `colors/samples.jsonl` | per sampled frame `[frame, pts, [[index, shirt, colors], ...]]`; `index` counts the frame's tracked detections; a sample's box is its detection's |

Unpacked, the members make an annotations file, a tracks analysis and a colour samples
file as above, with boxes on half pixels.

## Pitch library (per user)
[0021](../decisions/0021-pitch-library-and-measuring-on-a-map.md); implemented
as `openpitch.core.pitch.library`, `schema_version` 0. `pitches.jsonl` in the user data
directory (`OPENPITCH_PITCHES` overrides). Append-only; names match ignoring case, a later
record of a name replaces the earlier one.

| type | fields |
|---|---|
| `header` | `kind: "pitches"`, `schema_version`, `created_at` |
| `pitch` | `name`, `dims` (`PitchDims`), `source: map\|given`, `measurement?: {meters_per_pixel, length_error, width_error, worst_angle}`, `note?`, `saved_at` |
| `pitch_removed` | `name`, `saved_at` |

## Labels file (per video, ground truth)
[0013](../decisions/0013-labels-file-for-ground-truth.md); implemented as
`openpitch.core.schema.labels`, `schema_version` 0. `<video file name>.labels.jsonl`,
located like the annotations file. Coordinates only, never images.

| type | fields |
|---|---|
| `header` | `kind: "labels"`, `video: {content_hash, path_hint, time_base}` |
| `label` | `id`, `frame`, `pts`, `cls`, `bbox` (source pixels), `verdict: object\|not` (`not`: a negative, e.g. a rejected ball candidate; class `spare_ball`: a ball that is not the one in play, which leaves the frame not done for `ball`), `source: manual\|verified`, `author`, `created_at`. A later label with the same id supersedes it. |
| `done` | `frame`, `pts`, `classes`: every object of these classes in the frame is labeled (no label means none there). A later `done` for the frame replaces it. |
| `delete` | `id` of a label to hide |

## Training set manifest (per training run, user data)
[0027](../decisions/0027-fine-tuning-the-detector-locally.md); implemented as
`openpitch.core.train.manifest`, `schema_version` 0.
`<data>/training/<name>.manifest.jsonl`, written whole (not appended). Fingerprints only:
no file names, no pictures.

| type | fields |
|---|---|
| `header` | `kind: "training-set"`, `settings` (`conf`, `per_second`, `person_conf`, `tile`, `shrink`, `min_visible`), `videos: [{content_hash, role: train\|hold_out, camera: {model, fov, stabilization, width, height}, detector, counts, far_ball, exposure?: {iso, shutter, wb_kelvin, changing}, notes}]` (`exposure`: DJI cameras, ranges as `[min, max]`, shutter `[fastest, slowest]` as `"1/n"`, `changing` the settings auto exposure changed) |
| `item` | `content_hash`, `frame`, `pts`, `region` (`[x1, y1, x2, y2]` of the source frame, scaled to `tile`), `kind: positive\|negative`, `reason: manual\|verified\|tracker\|no_ball\|rejected`, `split: train\|val`, `shrunk` (only when true), `boxes: [{cls, bbox (source pixels), source: manual\|verified\|tracker\|base}]` |

The model card next to trained weights (`<data>/models/<name>.json`,
`openpitch.core.train.run.ModelCard`) holds the weights' digest, the base weights, the
settings, the manifest's digest and counts, the cameras, the exposure of the recordings
trained on (merged ranges, as in the manifest), the recordings trained on and
held out (fingerprints), the held-out scores and the license.

Tracked as issues (drafts in [docs/issues/](../issues/)): pitch coordinate conventions per
sport, optional pose keypoints, and
`.jsonl` vs `.jsonl.zst` compression. Decided: metric internally, yards only for display;
teams derived per track segment on load (0020; earlier: stored per player detection); the ball is all candidates in the detection run and
the chosen ones marked by `track_id` in the tracked run, gaps interpolated on load
(issue 13).
