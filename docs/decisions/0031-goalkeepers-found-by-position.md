# 0031: Goalkeepers are found by where they stand

- Status: accepted
- Date: 2026-12-08

## Context
Team assignment (0020) finds a goalkeeper by colour once one is marked. The mark is a
seed: its shirt colours become the goalkeeper's prototype, and every track close to them
votes for that goalkeeper. 0030 added carrying: a goalkeeper mark holds across track
breaks until the next mark.

Colour fails where a goalkeeper's shirt looks like someone else's.
- **Kits.** A goalkeeper may wear a colour close to the other team's kit. Marking them
  again after every track break was what 0030 set out to end.
- **Light.** Fog, low sun or a bright exposure wash colours out. On a recording of a
  foggy morning (fixed ISO 800, 1/100 s), nearly half of all shirt samples were lighter
  than L 85. A green kit came out pale grey-green, and one goalkeeper and the referee
  came out as white as the white team. Every goalkeeper mark taught "white", so that
  goalkeeper's class pulled in white players: 46 tracks sorted as one goalkeeper, and
  973 moments with more goalkeepers or referees than allowed.

Where a goalkeeper stands doesn't depend on the light. A goalkeeper spends most of the
game in front of their own goal, and players rarely stay there for long. Calibration
(0019) and the field (0024) give every track's feet in meters, and 0030 already uses
them to find substitutes off the playing area.

Measured on the other camera of the same day, with its goalkeepers marked (feet on the
calibrated field, 47 x 40 m; segments of 20 s or longer; the zone is the part of the
field within 20% of its length of one goal line, about 9.5 m, and in the middle 60% of
its width):
- marked goalkeeper segments: 8 of 10 in the zone in at least 70% of their frames,
  median 83%;
- player segments: 65 of 730 at 70% or more, median 8%. Some of them are goalkeepers
  nobody marked, sorted into a team by colour;
- referees, substitutes, other: none (one in 125 of other);
- the zone was held by one such segment most of the time it was held. Two at once in
  8 to 15% of that time (a goalkeeper and a defender, or a track and its duplicate),
  three at once rarely.

## Decision
- **The goal zone.** On a calibrated pitch, each end of the playing area (the field
  where the game is on one, 0024, else the pitch) has a goal zone. It reaches from the
  goal line `keeper_depth` (20%) of the length into the field, across the middle
  `keeper_width` (60%) of its width, plus `sub_margin` (1 m) behind the line: a
  goalkeeper steps behind it to fetch the ball.
- **Which team defends an end.** Per playing time (0026; the whole recording if none
  are marked):
  - a goalkeeper mark or carried goalkeeper segment in that playing time tells it: the
    end its feet are at;
  - else the kick-off does: in the first `kickoff_window` (10 s) of the playing time,
    each team's players stand in their own half. The team whose players' median
    position lies nearer an end defends it;
  - if the two medians are less than `kickoff_gap` (5 m) apart along the length, or a
    team has no players there, the playing time finds no goalkeepers by position.
- **Found by position.** A segment of at least `keeper_min` (20 s) whose feet are in
  one end's goal zone in at least `keeper_share` (70%) of its frames is the goalkeeper
  of the team defending that end. This holds whatever its colours voted (a team's
  player, either goalkeeper, other), with source `position`. Not for a referee: a
  referee is limited and found by marks.
  - **One per team at once.** Where several segments qualify for the same end at the
    same time, the one with the higher share in the zone is the goalkeeper. The others
    keep their colour class.
  - **Precedence.** A mark beats a carried class, which beats a position, which beats
    the colour votes. So the limit of one goalkeeper per team (0020) now drops a
    goalkeeper sorted by colour alone where a position-found one holds the place. That
    stops a washed-out goalkeeper colour from pulling white players in.
  - **No seed.** Like a substitute (0030), a goalkeeper found by position teaches no
    colours: only marks do.
- **Without calibration** goalkeepers are found as before, by marks, carrying and
  colour.
- **Commands.** `openpitch teams show` counts the goalkeepers found by position. The CSV
  and `openpitch pitch positions` give their source `position`, as for substitutes.
  Studio draws them like any goalkeeper.

## Relation to earlier records
- [0020](0020-team-assignment-from-shirt-colours.md): goalkeepers are no longer found
  only once marked. On a calibrated pitch, their position finds them too. Marks still
  decide, and they stay the only seeds.
- [0030](0030-substitutes-carried-marks-and-colours-per-game.md): a second rule by
  position next to substitutes. Its order (mark, carried, colour) gains position
  between carried and colour.
- [0024](0024-a-field-on-the-calibrated-pitch.md): the goal zones are the field's
  where there is one.

## Consequences
- Goalkeepers are found without a mark per game, and in light that washes their kit
  out, wherever the pitch is calibrated.
- A goalkeeper who plays far out (a sweeper keeper, a goalkeeper joining the attack in
  the last minutes) leaves the zone. Those segments fall back to colour, marks and
  carrying.
- A defender guarding the box for 20 s while the goalkeeper's track is broken may take
  the place for that time. The limit and the share ranking keep it short, and a mark
  corrects it. In formats without goalkeepers, the deepest defender may be found as
  one: such games need the rule switched off (`keeper_share` 0).
- Kick-offs give the ends with no mark. A playing time recorded without its kick-off
  (the camera started late) needs one goalkeeper mark to find the rest.
