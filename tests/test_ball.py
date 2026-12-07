# SPDX-License-Identifier: GPL-3.0-or-later
"""Ball selection over time: static spots, the pitch area, one path."""

import numpy as np

from openpitch.core.pitch import PitchArea
from openpitch.core.track.ball import (
    BallSpec,
    FixedSpots,
    fill,
    fixed_spots,
    gap_plan,
    gaps,
    haunted_candidates,
    in_area,
    select_ball,
    static_candidates,
)

FPS = 30.0


def _scene(n=300, seed=1, gap=None):
    """A ball moving across the picture (weak scores, missed in some frames), leaves
    detected now and then at fixed spots (strong scores), and one-off false candidates.
    Returns times, candidates and the ball's index per frame (-1: not detected)."""
    rng = np.random.default_rng(seed)
    times = np.arange(n) / FPS
    leaves = [(300.0, 800.0), (900.0, 820.0), (1500.0, 790.0)]
    candidates, truth = [], []
    for i in range(n):
        rows = []
        for x, y in leaves:
            if rng.random() < 0.3:
                rows.append((x + rng.normal(0, 1), y + rng.normal(0, 1), 0.4, 12.0))
        if rng.random() < 0.05:
            rows.append((rng.uniform(0, 1900), rng.uniform(400, 1000), 0.2, 12.0))
        index = -1
        visible = gap is None or not (gap[0] <= i < gap[1])
        if visible and rng.random() < 0.85:
            index = len(rows)
            # 6 px per frame: 180 px/s, 15 ball sizes per second
            rows.append((100 + 6.0 * i, 600 + 100 * np.sin(i / 40), 0.08, 12.0))
        candidates.append(np.array(rows).reshape(-1, 4))
        truth.append(index)
    return times, candidates, np.array(truth)


def test_the_ball_is_chosen_over_stronger_static_candidates():
    times, candidates, truth = _scene()
    chosen, segment = select_ball(times, candidates)
    seen = truth >= 0
    correct = (chosen == truth) & seen
    assert correct.sum() >= 0.9 * seen.sum()
    wrong = (chosen >= 0) & (chosen != truth)
    assert wrong.sum() <= 3  # an occasional one-off near the ball's path at most
    assert set(segment[chosen >= 0]) == {0}


def test_static_spots():
    times, candidates, truth = _scene()
    static = static_candidates(times, candidates, BallSpec())
    for i, flags in enumerate(static):
        for k, flag in enumerate(flags):
            if k == truth[i]:
                assert not flag
            elif candidates[i][k, 2] == 0.4:  # a leaf
                assert flag


def test_a_long_gap_splits_the_path_and_short_segments_are_dropped():
    times, candidates, truth = _scene(gap=(100, 160))  # 2 s without the ball
    chosen, segment = select_ball(times, candidates)
    assert segment.max() == 1
    assert (segment[:100] <= 0).all() and (segment[160:] != 0).all()
    _, segment = select_ball(times[:5], candidates[:5])
    assert (segment == -1).all()  # fewer than min_detections


def test_pitch_area_allows_a_ball_in_the_air_but_not_below_or_beside():
    area = PitchArea([(0, 500), (1000, 500), (1000, 900), (0, 900)])
    c = np.array(
        [
            (500, 700, 0.1, 10),  # on the pitch
            (500, 450, 0.1, 10),  # in the air above the far line
            (500, 300, 0.1, 10),  # far above it (floodlight)
            (500, 950, 0.1, 10),  # in front of the near line (spectators)
            (1100, 700, 0.1, 10),  # beside the pitch
        ],
        float,
    )
    assert in_area(c, area, 10.0).tolist() == [True, True, False, False, False]


def test_no_candidates():
    chosen, segment = select_ball(np.arange(3) / FPS, [np.zeros((0, 4))] * 3)
    assert (chosen == -1).all() and (segment == -1).all()


def test_the_gap_limit_follows_the_frame_interval():
    # Every 3rd frame of 30 fps (0.1 s apart): the ball missed for 5 analyzed frames
    # (0.6 s) is still one segment, as it would be at every frame.
    times = np.arange(120) * 0.1
    candidates = []
    for i in range(120):
        seen = not (50 <= i < 55)
        row = [(100 + 30.0 * i, 500, 0.1, 12.0)] if seen else []
        candidates.append(np.array(row).reshape(-1, 4))
    chosen, segment = select_ball(times, candidates)
    assert (chosen[:50] == 0).all() and (chosen[55:] == 0).all()
    assert set(segment[chosen >= 0]) == {0}
    _, segment = select_ball(times, candidates, BallSpec(max_gap_frames=2))
    assert segment.max() == 1


def test_a_ball_coming_to_rest_is_kept_and_a_still_leaf_is_not():
    # The ball rolls in, lies still for 6 s (a static spot), is kicked away. A leaf lies
    # still next to its path the whole time, scoring higher than the ball.
    times = np.arange(600) / FPS
    candidates, truth = [], []
    for i in range(600):
        if i < 150:
            ball = (100 + 6.0 * i, 600.0)
        elif i < 330:
            ball = (100 + 6.0 * 150, 600.0)
        else:
            ball = (1000 + 8.0 * (i - 330), 600.0 - 0.5 * (i - 330))
        rows = [(*ball, 0.08, 12.0)]
        if i % 3 == 0:
            rows.append((700.0, 640.0, 0.5, 12.0))  # 40 px off the path
        candidates.append(np.array(rows))
        truth.append(0)
    chosen, segment = select_ball(times, candidates)
    resting = chosen[160:320]
    assert (resting == 0).mean() > 0.95  # the ball at rest, not dropped
    assert (chosen != 1).all()  # never the leaf
    assert set(segment[chosen >= 0]) == {0}


def test_gaps_to_fill():
    times = np.arange(40) / FPS
    segment = np.full(40, -1)
    segment[[0, 1, 5, 6, 22, 23]] = 0  # 3 missed, then 15 missed
    segment[[25, 26, 28, 30]] = 1  # another segment after 1 missed: not filled
    period = np.zeros(40, int)
    assert gaps(times, segment, 0.5) == [(1, 5), (6, 22), (26, 28), (28, 30)]
    # 15 missed frames are 0.5 s; 0.4 s fills only the shorter gaps.
    assert gaps(times, segment, 0.4) == [(1, 5), (26, 28), (28, 30)]
    assert gaps(times, segment, 0.0) == []
    period[29:] = 1  # a period boundary within the gap
    assert gaps(times, segment, 0.5, period) == [(1, 5), (6, 22), (26, 28)]


def _gap_path(positions, missed=(), extra=None):
    """Candidates of a path of one segment (x per frame, y 100, size 10), missed in the
    frames of ``missed``; ``extra``: frame -> more candidates (x, y)."""
    n = len(positions)
    candidates, chosen = [], np.full(n, -1)
    for f, x in enumerate(positions):
        rows = [] if f in missed else [(x, 100.0, 0.5, 10.0)]
        if rows:
            chosen[f] = 0
        rows += [(ex, ey, 0.06, 10.0) for ex, ey in (extra or {}).get(f, [])]
        candidates.append(np.array(rows, np.float64).reshape(-1, 4))
    return np.arange(n) / FPS, candidates, chosen, np.zeros(n, int)


def test_a_gap_is_filled_where_the_ball_moved_steadily():
    spec = BallSpec()
    # Moving 4 px a frame, missed for 3 frames: on the line.
    t, c, chosen, seg = _gap_path([4.0 * f for f in range(10)], missed={4, 5, 6})
    assert gap_plan(t, c, None, chosen, seg, 3, 7, spec) == [(4, None), (5, None), (6, None)]
    # At rest: filled too.
    t, c, chosen, seg = _gap_path([50.0] * 10, missed={4, 5, 6})
    assert len(gap_plan(t, c, None, chosen, seg, 3, 7, spec)) == 3


def test_a_kick_in_the_gap_is_not_filled_on_the_line():
    spec = BallSpec()
    # At rest at 50, then 300 px further after the gap, moving on from there: kicked.
    xs = [50.0] * 4 + [0.0] * 3 + [350.0 + 30 * i for i in range(3)]
    t, c, chosen, seg = _gap_path(xs, missed={4, 5, 6})
    assert gap_plan(t, c, None, chosen, seg, 3, 7, spec) == []
    # A weak candidate the path left out near the line is the ball there.
    t, c, chosen, seg = _gap_path(xs, missed={4, 5, 6}, extra={5: [(210.0, 105.0), (900, 100)]})
    assert gap_plan(t, c, None, chosen, seg, 3, 7, spec) == [(5, 0)]
    # Not at a fixed spot (a cone).
    fixed = [np.zeros(len(rows), bool) for rows in c]
    fixed[5][0] = True
    assert gap_plan(t, c, fixed, chosen, seg, 3, 7, spec) == []


def test_fill_is_linear_in_time():
    assert np.allclose(fill(0.5, 0.0, 2.0, [0, 0], [8, 4]), [2, 1])
    assert np.allclose(fill(1.0, 1.0, 1.0, [3, 3], [5, 5]), [3, 3])


def test_a_spot_above_the_area_that_keeps_showing_up_is_not_the_ball():
    # A lens flare above the far line, seen for a third of a second every 5 s for a
    # minute (too seldom to be a static spot), and the ball out of the picture for 10 s
    # in between. A high ball flies over the far line once; it stays in the air
    # allowance.
    area = PitchArea([(0, 500), (2000, 500), (2000, 1000), (0, 1000)])
    times = np.arange(1800) / FPS
    rng = np.random.default_rng(3)
    candidates, flight = [], []
    for i in range(1800):
        rows = []
        if i % 150 < 10:
            rows.append((1500 + rng.normal(0, 1), 440 + rng.normal(0, 1), 0.4, 10.0))
        t = times[i]
        if t < 20 or t >= 30:
            # Across the pitch, rising above the far line (y 500) between 40 and 45 s.
            x = 100 + 30.0 * (i % 600) / 10
            y = 700 - (260 * np.sin(np.pi * (t - 40) / 5) if 40 <= t < 45 else 0)
            if 40 <= t < 45 and y < 500:
                flight.append((i, len(rows)))
            rows.append((x, y, 0.1, 10.0))
        candidates.append(np.array(rows).reshape(-1, 4))
    flare = [(i, k) for i, c in enumerate(candidates) for k, r in enumerate(c) if r[2] == 0.4]
    assert all(haunted_candidates(times, candidates, BallSpec())[i][k] for i, k in flare)

    before, _ = select_ball(times, candidates, BallSpec(air_hits=0), area)
    assert sum(before[i] == k for i, k in flare) > 10  # taken while the ball was gone
    chosen, _ = select_ball(times, candidates, BallSpec(), area)
    assert not any(chosen[i] == k for i, k in flare)
    assert len(flight) > 50
    assert np.mean([chosen[i] == k for i, k in flight]) > 0.95  # the high ball is kept


CONE = (800.0, 460.0)


def _day(fps=2.0, minutes=10):
    """A ball that crosses the picture on another line every minute (y = 300 + 40 per
    minute), so in minute 4 it rolls over a white cone that is detected most of the
    time, more strongly than the ball. In minute 9 it rolls along the cone's line again
    and lies still on the cone for 10 s; in minute 7 it lies still elsewhere for 20 s."""
    n = int(minutes * 60 * fps)
    times = np.arange(n) / fps
    rng = np.random.default_rng(3)
    candidates = []
    for t in times:
        minute, s = divmod(t, 60.0)
        y = CONE[1] if minute == 9 else 300.0 + 40.0 * minute
        x = 200.0 + 20.0 * s  # 20 px/s, ~2 ball sizes per second
        if minute == 9 and 30.0 <= s < 40.0:
            x = CONE[0]  # resting on the cone
        elif minute == 9 and s >= 40.0:
            x = CONE[0] + 20.0 * (s - 40.0)
        if minute == 7 and 20.0 <= s < 40.0:
            x = 600.0
        elif minute == 7 and s >= 40.0:
            x = 600.0 + 20.0 * (s - 40.0)
        rows = [(x, y, 0.1, 12.0)]
        if rng.random() < 0.7:
            rows.append((CONE[0] + rng.normal(0, 1), CONE[1] + rng.normal(0, 1), 0.5, 12.0))
        candidates.append(np.array(rows))
    return times, candidates


def test_a_spot_seen_all_day_is_fixed_and_never_the_ball():
    times, candidates = _day()
    fixed, spots = fixed_spots(times, candidates, BallSpec())
    assert isinstance(spots, FixedSpots) and spots.slices == 10
    assert len(spots.spots) == 1
    x, y, share = spots.spots[0]
    assert abs(x - CONE[0]) < 2 and abs(y - CONE[1]) < 2 and share == 1.0
    for c, f in zip(candidates, fixed, strict=True):
        assert (f == (np.hypot(c[:, 0] - CONE[0], c[:, 1] - CONE[1]) <= spots.radius)).all()

    chosen, segment = select_ball(times, candidates)
    at_cone = [
        np.hypot(*(c[k, :2] - CONE)) <= spots.radius
        for c, k in zip(candidates, chosen, strict=True)
        if k >= 0
    ]
    assert not any(at_cone)  # not the cone, nor the ball lying on it
    # The ball rolling over the cone is followed across it: dropped there, one path.
    minute4 = (times >= 240) & (times < 300)
    assert (chosen[minute4] == 0).mean() > 0.9
    assert len(set(segment[minute4][chosen[minute4] >= 0])) == 1
    # Lying still elsewhere for 20 s is still the ball.
    rest = (times >= 7 * 60 + 21) & (times < 7 * 60 + 39)
    assert (chosen[rest] == 0).all()


def test_fixed_spots_need_a_long_enough_playing_time_or_marks():
    times, candidates = _day(minutes=3)
    fixed, spots = fixed_spots(times, candidates, BallSpec())
    assert spots is None and not any(f.any() for f in fixed)
    fixed, spots = fixed_spots(times, candidates, BallSpec(), points=[CONE])
    assert spots is not None and spots.points == [CONE] and spots.spots == []
    assert sum(f.sum() for f in fixed) > 0
    _, spots = fixed_spots(*_day(), BallSpec(fixed_share=0))
    assert spots is None
