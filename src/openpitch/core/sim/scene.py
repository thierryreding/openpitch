# SPDX-License-Identifier: GPL-3.0-or-later
"""A synthetic match in pitch coordinates (meters): players, a referee, spectators and
the ball, deterministic from a seed.

Not a football simulation, only plausible enough motion to exercise tracking and ball
selection: players drift around formation positions that follow the ball, the nearest
player of each team chases it, the carrier dribbles towards the other goal and passes
along the ground or through the air, and the ball is sometimes dead for a few seconds
(out of play, a foul) and lies still.

Axes: x along the touchline (0 to ``length``), y across (0 at the near touchline, the
camera side, to ``width``), z up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Ball states (``Scene.ball_state``).
CARRIED, GROUND, AIR, DEAD = range(4)

BALL_RADIUS = 0.11
GRAVITY = 9.81
MAX_SPEED = 7.0


@dataclass(frozen=True)
class SceneSpec:
    """What to simulate."""

    length: float = 60.0
    width: float = 40.0
    #: Players per team (goalkeeper included).
    per_team: int = 9
    referee: bool = True
    #: People standing beyond the touchlines (parents, coaches, substitutes).
    spectators: int = 12
    duration: float = 60.0
    fps: float = 30.0
    #: Whether the ball is sometimes dead and lies still for a few seconds.
    dead_balls: bool = True
    #: Body heights (meters) of players: youth players.
    heights: tuple[float, float] = (1.25, 1.75)
    seed: int = 0


@dataclass
class Scene:
    """Positions over time. People: players of team 0, of team 1, the referee, then the
    spectators."""

    spec: SceneSpec
    #: (T,) seconds.
    times: np.ndarray
    #: (T, P, 2) ground positions.
    people: np.ndarray
    #: (P,) body heights.
    heights: np.ndarray
    #: (P,) "player", "referee" or "spectator".
    roles: np.ndarray
    #: (T, 3) ball center.
    ball: np.ndarray
    #: (T,) CARRIED, GROUND, AIR or DEAD.
    ball_state: np.ndarray
    #: (T,) index of the person who has the ball (-1: nobody).
    carrier: np.ndarray

    @property
    def on_pitch(self) -> np.ndarray:
        """(P,) players and the referee: the people tracking should follow."""
        return self.roles != "spectator"


def _formation(n: int, length: float, width: float) -> np.ndarray:
    """Home positions of a team defending x = 0, in its own half: a goalkeeper, then
    lines of outfield players."""
    out = [(0.06 * length, width / 2)]
    rest = n - 1
    lines = [rest - 2 * (rest // 3), rest // 3, rest // 3] if rest >= 3 else [rest]
    for k, count in enumerate(c for c in lines if c > 0):
        x = (0.2 + 0.13 * k) * length
        for j in range(count):
            out.append((x, width * (j + 1) / (count + 1)))
    return np.array(out[:n], np.float64)


def simulate(spec: SceneSpec) -> Scene:
    rng = np.random.default_rng(spec.seed)
    steps = int(round(spec.duration * spec.fps))
    dt = 1.0 / spec.fps
    length, width = spec.length, spec.width
    n = spec.per_team
    home0 = _formation(n, length, width)
    home1 = np.column_stack([length - home0[:, 0], width - home0[:, 1]])
    homes = np.vstack([home0, home1])
    players = 2 * n
    team = np.array([0] * n + [1] * n)
    referee = players if spec.referee else None
    count = players + (1 if spec.referee else 0)

    # Spectators: most behind the near touchline (the camera side), some at the far one.
    near = max(0, spec.spectators - spec.spectators // 4)
    spec_pos = np.column_stack(
        [
            rng.uniform(0.05 * length, 0.95 * length, spec.spectators),
            np.concatenate(
                [
                    rng.uniform(-4.0, -1.5, near),
                    rng.uniform(width + 1.5, width + 4.0, spec.spectators - near),
                ]
            ),
        ]
    )
    total = count + spec.spectators
    heights = np.concatenate(
        [
            rng.uniform(*spec.heights, players),
            [1.8] if spec.referee else [],
            rng.uniform(1.55, 1.95, spec.spectators),
        ]
    )
    roles = np.array(
        ["player"] * players
        + (["referee"] if spec.referee else [])
        + ["spectator"] * spec.spectators
    )

    pos = np.zeros((total, 2))
    pos[:players] = homes + rng.normal(0, 1.0, homes.shape)
    if referee is not None:
        pos[referee] = (length / 2 - 5, width / 2 + 6)
    pos[count:] = spec_pos
    vel = np.zeros((total, 2))
    # Each player also wanders around their position (making space, marking).
    wander_amp = rng.uniform(2.0, 6.0, (players, 2))
    wander_period = rng.uniform(4.0, 12.0, (players, 2))
    wander_phase = rng.uniform(0, 2 * np.pi, (players, 2))

    people = np.zeros((steps, total, 2))
    ball_out = np.zeros((steps, 3))
    state_out = np.zeros(steps, np.int64)
    carrier_out = np.full(steps, -1, np.int64)

    # Ball: starts at the feet of a central player of team 0.
    carrier = int(np.argmin(np.hypot(*(pos[:n] - (length / 2, width / 2)).T)))
    state = CARRIED
    ball = np.array([*pos[carrier], BALL_RADIUS])
    ball_v = np.zeros(3)
    hold = rng.uniform(1.0, 3.0)
    dead_left = 0.0
    kicker, kicked_at = -1, -1.0

    for step in range(steps):
        t = step * dt
        # -- players --------------------------------------------------------------
        shift = np.array([(ball[0] - length / 2) * 0.5, (ball[1] - width / 2) * 0.3])
        wander = wander_amp * np.sin(t / wander_period + wander_phase) * (1.0, 0.6)
        target = homes + shift + wander
        speed = np.minimum(np.hypot(*(target - pos[:players]).T) * 0.8 + 0.5, 4.0)
        slow = 0.3 if state == DEAD else 1.0
        for k in (0, 1):
            members = np.flatnonzero(team == k)
            if state == CARRIED and team[carrier] == k:
                continue
            chaser = members[np.argmin(np.hypot(*(pos[members] - ball[:2]).T))]
            target[chaser] = ball[:2]
            speed[chaser] = 5.5 if state != DEAD else 1.5
        if state == CARRIED:
            goal = length if team[carrier] == 0 else 0.0
            target[carrier] = (goal, width / 2 + 8 * np.sin(t / 3 + carrier))
            speed[carrier] = 3.5
        target[:, 0] = np.clip(target[:, 0], 0.5, length - 0.5)
        target[:, 1] = np.clip(target[:, 1], 0.5, width - 0.5)
        to = target - pos[:players]
        dist = np.maximum(np.hypot(*to.T), 1e-6)
        want = to / dist[:, None] * (speed * slow)[:, None]
        vel[:players] += (want - vel[:players]) * min(1.0, 2.0 * dt)
        vel[:players] += rng.normal(0, 0.8 * np.sqrt(dt), (players, 2))
        if referee is not None:
            ref_target = np.clip(ball[:2] + (-6.0, 8.0), (1, 1), (length - 1, width - 1))
            to = ref_target - pos[referee]
            want = to / max(np.hypot(*to), 1e-6) * min(np.hypot(*to) * 0.5, 3.0)
            vel[referee] += (want - vel[referee]) * min(1.0, 2.0 * dt)
        # Spectators sway a little; one walks slowly along the touchline (a coach).
        vel[count:] = rng.normal(0, 0.15, (spec.spectators, 2))
        if spec.spectators:
            vel[count, 0] = 0.6 * np.sin(t / 8)
        s = np.hypot(*vel.T)
        vel *= np.minimum(1.0, MAX_SPEED / np.maximum(s, 1e-9))[:, None]
        pos += vel * dt
        pos[:count, 0] = np.clip(pos[:count, 0], -1.0, length + 1.0)
        pos[:count, 1] = np.clip(pos[:count, 1], -1.0, width + 1.0)

        # -- ball -----------------------------------------------------------------
        if state == DEAD:
            dead_left -= dt
            if dead_left <= 0:
                nearest = int(np.argmin(np.hypot(*(pos[:players] - ball[:2]).T)))
                carrier, state, hold = nearest, CARRIED, rng.uniform(0.5, 2.0)
        elif state == CARRIED:
            direction = vel[carrier] / max(np.hypot(*vel[carrier]), 1e-6)
            ball = np.array([*(pos[carrier] + 0.5 * direction), BALL_RADIUS])
            hold -= dt
            if hold <= 0:
                if spec.dead_balls and rng.random() < 0.08:
                    state, dead_left = DEAD, rng.uniform(3.0, 6.0)  # a foul
                else:
                    mates = np.flatnonzero(team == team[carrier])
                    mates = mates[mates != carrier]
                    d = np.hypot(*(pos[mates] - pos[carrier]).T)
                    ok = mates[(d > 6) & (d < 30)]
                    aim = pos[rng.choice(ok)] if len(ok) else pos[carrier] + rng.normal(0, 10, 2)
                    to = aim - ball[:2]
                    d = max(np.hypot(*to), 1.0)
                    kicker, kicked_at = carrier, t
                    if rng.random() < 0.25:
                        v = rng.uniform(12.0, 18.0)
                        flight = d / v
                        ball_v = np.array([*(to / d * v), GRAVITY * flight / 2])
                        state = AIR
                    else:
                        v = min(rng.uniform(8.0, 20.0), np.sqrt(2 * 2.0 * d) + 3)
                        ball_v = np.array([*(to / d * v), 0.0])
                        state = GROUND
                    carrier = -1
        else:
            ball = ball + ball_v * dt
            if state == AIR:
                ball_v[2] -= GRAVITY * dt
                if ball[2] <= BALL_RADIUS:
                    ball[2], ball_v[2] = BALL_RADIUS, 0.0
                    ball_v[:2] *= 0.6
                    state = GROUND
            else:
                h = np.hypot(*ball_v[:2])
                if h > 0:
                    ball_v[:2] *= max(0.0, h - 2.0 * dt) / h  # rolling friction
            if not (0 <= ball[0] <= length and 0 <= ball[1] <= width):
                ball[0] = np.clip(ball[0], 0, length)
                ball[1] = np.clip(ball[1], 0, width)
                ball[2], ball_v = BALL_RADIUS, np.zeros(3)
                if spec.dead_balls:
                    state, dead_left = DEAD, rng.uniform(3.0, 6.0)
                else:
                    state, dead_left = DEAD, 0.0
            elif ball[2] < 1.0:
                d = np.hypot(*(pos[:players] - ball[:2]).T)
                if t - kicked_at < 0.3 and kicker >= 0:
                    d[kicker] = np.inf
                k = int(np.argmin(d))
                if d[k] < 1.0:
                    carrier, state, hold = k, CARRIED, rng.uniform(0.8, 3.5)

        people[step] = pos
        ball_out[step] = ball
        state_out[step] = state
        carrier_out[step] = carrier if state == CARRIED else -1

    return Scene(
        spec=spec,
        times=np.arange(steps) * dt,
        people=people,
        heights=heights,
        roles=roles,
        ball=ball_out,
        ball_state=state_out,
        carrier=carrier_out,
    )
