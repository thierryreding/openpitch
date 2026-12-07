# 0030: Substitutes per team, marks that carry across track breaks, colours per game

- Status: proposed
- Date: 2026-12-07

## Context
Team assignment (0020) sorts every track segment into a team's player or goalkeeper, a
referee, or other ("coaches, substitutes, spectators, anyone unknown"). Marking real
recordings of small-sided games showed three gaps.

- **Substitutes stand at the line.** Coaches and substitutes wait on the touchline. In
  the camera's perspective they look even closer to the pitch, and they step onto its
  edge until the referee sends them back. Moving the pitch area in would also cut off
  players taking a throw-in, so they stay inside it and are tracked. A substitute wears
  the team's kit (or a bib over it). Marked as other, the mark is also a seed: "other"
  takes the kit's colours as its prototype and starts pulling the team's real players
  into it. Left unmarked, the substitute counts as a player: two teams of seven on
  the pitch show up as nine and ten in the pitch view and the team shape (0023).
- **A mark holds only for its segment.** A goalkeeper whose shirt is close to the other
  team's kit is sorted into that team again after every track break (a crossing, an
  occlusion in the box), however often they are marked. Goalkeepers and referees are
  where breaks hurt most: they are one person each, and colours alone do not find them
  (0020 finds them only once marked).
- **Kits can change from game to game.** 0026 lets a playing time carry its own team
  names, but "colours stay the view's, since the kits do not change from game to game".
  On a day of twin games that holds (two kits, four teams). On a tournament day the
  other team wears another kit in every game, and a coach wants each drawn in its own
  colour.

## Decision
- **A substitute role per team.** Next to player and goalkeeper, a team has
  substitutes (role `substitute`, team 0 or 1; class keys `0s` and `1s`). Coaches stay
  other.
  - A substitute mark corrects its segment, like every mark, but is **no seed**: its
    samples are the team's kit, so they would only blur the team's prototype.
  - **Found on a calibrated pitch.** With a pitch view (0019, and a field, 0024, where
    the game is on one), a segment sorted into a team's players whose feet stay outside
    the playing area by more than `sub_margin` (1 m) in at least `sub_share` (80%) of
    its frames is that team's substitute. A player taking a throw-in or fetching the
    ball is outside only briefly. Without calibration, substitutes are only the marked
    ones.
  - Substitutes are not limited in number, and they are not players: positions, the
    pitch view and the team shape (0023) count only players and goalkeepers.
- **Goalkeeper and referee marks carry across track breaks.** When a segment of a
  limited class (a goalkeeper, a referee) ends and another segment starts within
  `carry_gap` (2 s) and `carry_reach` of where it ended (3 m on a calibrated pitch, else
  2 box heights), the new segment takes the class, with source `carried`. A chain of
  carried segments starts at a mark and stops at the next mark, at the end of the
  playing time, or where the limit (one goalkeeper per team, the referees) is already
  held by a marked segment. A carried class beats the colour votes but not a mark.
- **Colours per playing time, as an exception.** The view's two team colours stay the
  default for the whole recording: the common case is two kits all day. A playing time
  may carry a colour for a team next to its name (0026); where it does, boxes, the pitch
  view and the timeline's marks use it within that playing time. Studio's Name teams
  dialog sets names and colours for "Playing time only" as well, and "Draw … in this
  player's shirt colour" sets the colour of the playing time under the cursor when it
  has its own. `openpitch teams name VIDEO --period N --color #rrggbb` does the same.
  An exported game takes its playing time's colours along, like its names.
- **Commands.** `openpitch teams mark --role substitute`, `teams show` lists the
  substitutes and the carried segments, and `openpitch pitch positions` gives the role.

## Relation to earlier records
- [0020](0020-team-assignment-from-shirt-colours.md): adds the substitute role per
  team, so "other" no longer includes substitutes; adds carried classes next to marks
  and colour votes. Everything else stands: assignment is derived on load, marks live
  in the annotations and refer to frames and boxes, never to track ids.
- [0026](0026-game-files-carry-their-view-and-analysis.md): supersedes "Colours stay
  the view's": a playing time may carry team colours, as it carries team names.
- [0023](0023-smoothed-positions-and-team-shape.md): the team shape counts players and
  goalkeepers, not substitutes.

## Consequences
- The bench stops inflating the teams in the pitch view and the team shape, without a
  mark per substitute, wherever the pitch is calibrated.
- One goalkeeper mark per game, near the start, can hold the whole game instead of one
  per track break. A wrong carry (the track breaks while the goalkeeper and a striker
  collide) spreads until the next mark; Shift+T and `teams check` still find two
  goalkeepers of one team at once.
- Tournament days get their own colours per game. A recording with two kits all day
  needs nothing new.
- The period event's team entries gain a colour (the `TeamInfo` it already holds);
  older files without one read as before.
