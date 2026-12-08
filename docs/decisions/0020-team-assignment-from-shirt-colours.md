# 0020: Teams come from shirt colours, seeded and corrected by marks in the annotations

- Status: accepted; classes amended by [0030](0030-substitutes-carried-marks-and-colours-per-game.md) (substitutes, carried marks) and [0031](0031-goalkeepers-found-by-position.md) (goalkeepers by position)
- Date: 2026-11-26

## Context
With positions on the pitch (0019), the next thing analysis needs is who is who: team
A, team B, their goalkeepers, the referees, and everyone else (coaches, substitutes,
spectators). Kick-offs, set pieces and the score (overview.md, phase 5) all need it,
and so does a coach looking at the pitch view. The roadmap (phase 4) plans "team
assignment (click-to-seed)".

What earlier records say, and what changed:
- 0003: "Team association is stored per player detection. The header defines the team
  ids." The analysis schema has `Detection.team` and `Header.teams`, never filled.
  Analysis files are append-only machine output: adding a team to every detection means
  writing the whole file again (a tracked half is about 300 MB), on every correction.
- 0004 puts team and role corrections (`override` per track, optionally over a frame
  range) and team seeds (`team_seed`, a clicked player) in an overlay file per
  analysis. The overlay was never built; 0019 moved its calibration part to the
  annotations file. The overlay's corrections refer to track ids, which change every
  time tracking is redone with other settings (0004 left that "open").
- 0005 left open how video-level events refer to teams.
- Tracks are not people: the tracker switches identities often on crowded boxes
  (pipeline.md, "Tracking"), so one track id can be a player of each team in turn.
- Coaches' laptops have no capable GPU. Team assignment must run on the CPU from the
  analysis and the video, and decoding 4K video is the cost: a 4K HEVC keyframe takes
  about 0.15 s to decode on the development laptop, a whole half in order many minutes.

## Decision
- **Classes.** A person on the pitch is a player or the goalkeeper of team 0 or team 1,
  a referee (assistants included), or other (coaches, substitutes, spectators, anyone
  unknown). Assignment gives a `team` (0, 1 or none) and a `role` (`player`,
  `goalkeeper`, `referee`, `other`) per track segment, with a confidence.
- **Colour samples are machine output, in a file of their own.** For sampled frames of
  the playing time (keyframes only, at most one per second by default, so the decoder
  never decodes a frame it does not need), every person detection of the detection run
  large and unoccluded enough gets its shirt colours: the upper part of the box (below
  the head, inside the arms), pixels close to the grass around the person removed, and
  a few dominant colours in CIELAB with their weights (stripes give two). They go into
  `<detection analysis name>.colors.jsonl` next to the analysis (or with analyses in the
  user data directory), JSONL, append-only and resumable like the analysis (0003),
  tied to the detection run by its file name and header digest. Samples belong to
  detections (frame and box), not to tracks, so tracking again reuses them without
  decoding the video again.
- **Assignment is derived on load and never stored**, like `pitch_xy` (0003): from the
  samples, the tracked analysis and the marks below. It takes well under a second for a
  half, so Studio redoes it after every click. Per track, the samples' colours become
  a vector (a soft colour histogram), each sample votes for the nearest class, and the
  track takes the weighted majority, so a sample spoiled by an occlusion does not flip
  it. Where the votes change for good along a track (an identity switch), the track is
  split into segments, each with its own class.
- **Clusters are the suggestion, marks decide.** Without marks, the two largest colour
  clusters of the long tracks are the teams, and tracks far from both are other. A
  **mark** is a person's statement "the person in this box at this frame is team 0
  player" (or goalkeeper of team 1, referee, other). Every mark is both a seed (its
  samples are a prototype of its class, so marking one referee finds the others in the
  same colours) and a correction (the segment it lies on gets its class, whatever the
  colours say). Goalkeepers and referees are found only once marked: they are few, and
  their colours differ from everyone else's and from each other.
- **User input lives in the annotations file (0005), not in an overlay.**
  - The view gets `teams`: per team id its label and display colour (absent: "Team A",
    "Team B" and the cluster's colour). Events will refer to these ids.
  - Marks are `team_mark` records: `id`, `view_id`, `frame`, `pts`, the box in source
    pixels, `team`, `role`, `author`, `created_at`; a later record with the same id
    supersedes it, `delete` removes it. They refer to frames and pixels, like labels
    (0013), never to track ids: on load each mark finds the detection it was made on (at
    the nearest analyzed frame, by box overlap), so marks survive tracking again and
    even detecting again; a mark that finds no detection is reported.
- **Every step is a command (0014):** `openpitch teams sample ANALYSIS` (the decoding
  job: progress, cancel, resume), `openpitch teams show ANALYSIS [--csv]` (classes,
  per-track teams with confidence), `openpitch teams mark VIDEO --frame N (--track ID |
  --box X1,Y1,X2,Y2) --team 0|1 [--role ...]`, `openpitch teams unmark VIDEO ID`,
  `openpitch teams name VIDEO --team 0 --label ... --color ...`; `openpitch pitch positions` fills its `team` column and adds
  the role. Studio colours boxes and the pitch view by team and lets the user mark a box.

## Relation to earlier records
- Supersedes the last bullet of [0003](0003-jsonl-analysis-file-principles.md): teams
  are not stored per detection in the analysis file and its header does not define them.
  They are derived on load per track segment, and the team ids and names belong to the
  view in the annotations file. `Detection.team` and `Header.teams` stay in the schema
  for a detector that outputs teams itself; a derived assignment wins over them.
- Supersedes what is left of [0004](0004-overlay-file-for-user-corrections.md) (its
  calibration part went to 0019): the overlay file is not built. Team and role
  corrections and team seeds are marks in the annotations file. 0004 becomes
  "superseded by 0019 and 0020".
- Extends [0005](0005-per-video-annotations-file.md) with a record type (`team_mark`)
  and a view field (`teams`), and answers its open question of how events refer to
  teams: by the view's team ids.
- Follows [0013](0013-labels-file-for-ground-truth.md) in anchoring person input to
  frames and pixels, so it outlives a re-run.
- 0005's rule that bulk machine output stays out of the annotations file holds: colour
  samples are their own file, only marks and team names are user input.

## Consequences
- A coach can mark teams on a laptop without a GPU, from the analysis and the video;
  the samples need the video once (a few minutes for a 4K half), and after that the
  colours file and the analysis are enough, without the video.
- Marks are shared with the annotations, so one person's marks serve every coach.
- Tracking again with other settings keeps the samples and the marks; only detecting
  again needs new samples (the marks still apply).
- Older OpenPitch versions refuse an annotations file with `team_mark` records (an
  unknown record type), unlike unknown fields, which they ignore. OpenPitch is not
  released yet, so no version in use is affected.
- The rule "user corrections go in the overlay file" (.claude/rules/schema.md) becomes
  "user input goes in the annotations or labels file".
- Open: goalkeepers suggested from positions (an outlier who stays in one penalty
  area), team kits that change between halves (marks per period), twin mode (teams per
  view, from the view's crop), and a learned appearance model instead of colours.
