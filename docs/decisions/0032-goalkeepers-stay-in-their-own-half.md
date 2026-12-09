# 0032: A goalkeeper by colour stays in their own half

- Status: proposed
- Date: 2026-12-09

## Context
0031 finds goalkeepers by where they stand: on a calibrated pitch, a segment that stays
in front of a goal is that end's goalkeeper. It also gave the ends: per playing time,
which team defends which goal. Segments sorted as a goalkeeper by colour alone still
exist next to it. The limit of one goalkeeper per team (0020) drops them only where they
overlap a goalkeeper held by a mark, a carried mark or a position.

Where the light washes kits out, a goalkeeper's colour is close to a team's, and its
class pulls in players. Measured on both cameras of a foggy morning, with 0031 built
(feet on the calibrated field; the share of a segment's frames in the half of the end
its team defends):
- marked goalkeeper segments: at least 90% in their own half (11 segments); carried
  ones at least 59% (7); found by position: all 100% (74);
- goalkeepers by colour alone (200 segments): the shares split into two groups, almost
  none between 30 and 70%. 72 segments were in their own half less than 30% of the
  time: 300 s of 1030 s on one camera and 490 s of 1310 s on the other. On the second
  camera, seven of them were 10 s or longer.

A goalkeeper in the other half happens: a corner in the last minute, a goalkeeper
taking a free kick. It is rare and short, and a mark keeps it.

## Decision
- **Own half.** On a calibrated pitch, in a playing time whose ends 0031 found, a
  goalkeeper segment sorted by colour alone (source `auto`) whose feet are in the half
  its team defends in less than `keeper_half` (50%) of its frames is no goalkeeper. It
  gets the class its colours fit best among the classes without a limit (a team's
  player or other), as the limit (0020) gives a dropped goalkeeper.
- **Only colour.** Marks, carried marks and goalkeepers found by position are never
  moved by this.
- **Without ends** (no calibration, or a playing time neither a goalkeeper mark nor the
  kick-off told) goalkeepers are found as before.
- **Order.** The rule runs after the goalkeepers found by position and before the
  limit, so the limit sees only goalkeepers that stand on their side.
- **Commands.** `openpitch teams show` counts the segments moved. They are no conflicts:
  `openpitch teams check` doesn't list them.
- `keeper_half` 0 switches the rule off.

## Relation to earlier records
- [0031](0031-goalkeepers-found-by-position.md): uses its ends. Position finds
  goalkeepers; this removes the goalkeepers colour found on the wrong side.
- [0020](0020-team-assignment-from-shirt-colours.md): a goalkeeper class by colour no
  longer holds a track in the other half.

## Consequences
- In washed-out light, white players are no longer sorted as a goalkeeper while they
  play in the other half. That's most of the goalkeeper time by colour that the
  measurement above found wrong.
- Colour goalkeepers in their own half but out of the goal zone stay; the limit still
  sorts those.
- A goalkeeper who really spends most of a segment in the other half (joining an attack
  late in a game) loses the class unless marked.
- The ends must be right. A wrong kick-off reading now also moves goalkeepers away; a
  goalkeeper mark per playing time fixes both.
