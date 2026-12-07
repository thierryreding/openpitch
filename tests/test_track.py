# SPDX-License-Identifier: GPL-3.0-or-later
"""Tracking (ByteTrack after Zhang et al.) and the tracking job, on synthetic motion."""

import numpy as np
import pytest
from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.schema.analysis import (
    Analysis,
    AnalysisError,
    AnalysisVideo,
    AnalysisWriter,
    Detection,
    Frame,
    Header,
)
from openpitch.core.track import ByteTracker, TrackerSpec
from openpitch.core.track.bytetrack import buffered, greedy_match, iou_matrix, optimal_match
from openpitch.core.track.run import track_analysis, tracked_path


def box(cx, cy, w=20, h=50):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def test_iou_and_greedy_match():
    a = np.array([box(0, 0), box(100, 0)])
    b = np.array([box(101, 0), box(1, 0), box(500, 0)])
    iou = iou_matrix(a, b)
    assert iou.shape == (2, 3) and iou[0, 2] == 0
    assert sorted(greedy_match(iou, 0.3)) == [(0, 1), (1, 0)]


def test_optimal_match_beats_greedy():
    # Greedy takes the best pair (0.9) and leaves 0.1 + nothing; optimal gives 0.8 + 0.8.
    iou = np.array([[0.9, 0.8], [0.8, 0.0]])
    assert greedy_match(iou, 0.05) == [(0, 0)]
    assert optimal_match(iou, 0.05) == [(0, 1), (1, 0)]
    assert optimal_match(iou, 0.85) == [(0, 0)]  # pairs below the threshold do not count
    assert optimal_match(np.zeros((0, 3)), 0.1) == []


def test_optimal_match_against_brute_force():
    import itertools

    rng = np.random.default_rng(3)
    for _ in range(100):
        n, m = rng.integers(1, 6, 2)
        iou = rng.random((n, m)) * (rng.random((n, m)) < 0.6)
        got = sum(iou[r, c] for r, c in optimal_match(iou, 0.2))
        best = max(
            sum(iou[r, p[r]] for r in range(n) if p[r] < m and iou[r, p[r]] >= 0.2)
            for p in itertools.permutations(range(max(n, m)))
        )
        assert got == pytest.approx(best)


def test_buffered_boxes():
    assert buffered(np.array([[10, 20, 30, 60]]), 0.5).tolist() == [[0, 0, 40, 80]]
    # Small, jittered boxes of one person still overlap once buffered.
    a, b = np.array([[0, 0, 10, 20]]), np.array([[11, 2, 21, 22]])
    assert iou_matrix(a, b)[0, 0] == 0 and iou_matrix(buffered(a, 0.3), buffered(b, 0.3))[0, 0] > 0


def _run(tracker, frames, dt=1.0):
    out = []
    for dets in frames:
        boxes = np.array([d[0] for d in dets]).reshape(-1, 4)
        scores = np.array([d[1] for d in dets])
        classes = np.array(["person"] * len(dets), dtype=object)
        out.append(tracker.update(boxes, scores, classes, dt).tolist())
    return out


def test_two_players_crossing_keep_their_ids():
    # A runs right, B runs left; they pass each other at slightly different heights.
    frames = []
    for t in range(60):
        a = box(100 + 4 * t, 200)
        b = box(340 - 4 * t, 215)
        frames.append([(a, 0.9), (b, 0.9)])
    ids = _run(ByteTracker(), frames)
    assert ids[0] == [1, 2]
    assert all(row == [1, 2] for row in ids)


def test_low_score_detections_keep_a_track_alive():
    frames = [[(box(100 + 3 * t, 200), 0.9)] for t in range(10)]
    frames += [[(box(100 + 3 * t, 200), 0.3)] for t in range(10, 20)]  # occluded: weak
    frames += [[(box(100 + 3 * t, 200), 0.9)] for t in range(20, 30)]
    ids = _run(ByteTracker(), frames)
    assert {i for row in ids for i in row} == {1}


def test_lost_track_is_picked_up_within_the_buffer():
    frames = [[(box(100 + 2 * t, 200), 0.9)] for t in range(10)]
    frames += [[] for _ in range(10)]  # not detected at all
    frames += [[(box(100 + 2 * t, 200), 0.9)] for t in range(20, 30)]
    ids = _run(ByteTracker(TrackerSpec(lost_for=1.0), fps=30), frames)
    assert {i for row in ids for i in row} == {1}
    ids = _run(ByteTracker(TrackerSpec(lost_for=5 / 30), fps=30), frames)
    assert ids[-1] == [0] or ids[-1][0] > 1  # dropped: a new track


def test_a_lost_track_is_picked_up_by_weak_detections():
    # A distant player: one frame not detected, then only weak detections (as is common
    # far from the camera). The track must not need a confident detection to come back.
    frames = [[(box(100 + 2 * t, 200), 0.9)] for t in range(5)]
    frames += [[]]
    frames += [[(box(100 + 2 * t, 200), 0.3)] for t in range(6, 16)]
    ids = _run(ByteTracker(), frames)
    assert all(row == [1] for row in ids[6:])


def test_a_lost_track_is_found_where_it_was_last_seen():
    # A player runs, stops behind someone (not detected for 15 frames) and reappears
    # where they stopped. The prediction has run on with the old velocity; the last
    # observed box has not.
    frames = [[(box(100 + 10 * t, 200), 0.9)] for t in range(10)]
    frames += [[] for _ in range(15)]
    frames += [[(box(190, 200), 0.9)] for _ in range(5)]
    ids = _run(ByteTracker(), frames)
    assert all(row == [1] for row in ids[25:])


def test_new_tracks_need_confirmation_after_the_first_frame():
    frames = [[(box(100, 200), 0.9)], [(box(100, 200), 0.9), (box(400, 200), 0.9)]]
    frames += [[(box(100, 200), 0.9), (box(400, 200), 0.9)]]
    ids = _run(ByteTracker(), frames)
    assert ids == [[1], [1, 0], [1, 2]]


def test_strided_frames_use_the_gap():
    frames = [[(box(100 + 12 * t, 200), 0.9)] for t in range(15)]  # 4 px/frame, stride 3
    ids = _run(ByteTracker(), frames, dt=3.0)
    assert {i for row in ids for i in row} == {1}


VIDEO = AnalysisVideo(
    content_hash="opfp1:" + "ab" * 32, width=640, height=360, time_base="1/30", frame_count=40
)


def _detections_file(path):
    header = Header(video=VIDEO, params={"stage": "detect", "stride": 2})
    with AnalysisWriter.open(path, header) as w:
        for f in range(0, 40, 2):
            dets = [
                Detection(cls="person", conf=0.9, bbox=box(100 + 3 * f, 100)),
                Detection(cls="person", conf=0.8, bbox=box(500 - 3 * f, 250)),
                Detection(cls="ball", conf=0.5, bbox=box(300, 300, 8, 8)),
            ]
            w.write(Frame(frame=f, pts=f, detections=dets))
    return path


def test_track_analysis_and_resume(tmp_path):
    src = _detections_file(tmp_path / "g.mp4.analysis.jsonl")
    out = tracked_path(src)
    assert out.name == "g.mp4.tracks.analysis.jsonl"
    result = track_analysis(src)
    assert result.frames == 20 and result.tracks == 2
    analysis = Analysis.load(out)
    assert analysis.header.params["stage"] == "track"
    assert analysis.header.params["detections"]["params"]["stride"] == 2
    assert [m.role for m in analysis.header.models] == ["tracker"]
    for frame in analysis.frames.values():
        assert [d.track_id for d in frame.detections] == [1, 2, None]

    # Interrupted after 5 frames: the run continues, with the same ids.
    lines = out.read_text().splitlines()
    out.write_text("\n".join(lines[:6]) + "\n")
    assert track_analysis(src).tracks == 2  # also counts the tracks of replayed frames
    again = Analysis.load(out)
    assert sorted(again.frames) == sorted(analysis.frames)
    assert again.frames[38] == analysis.frames[38]

    with pytest.raises(AnalysisError, match="not a detection run"):
        track_analysis(out, tmp_path / "x.jsonl")


def test_track_cli(tmp_path):
    src = _detections_file(tmp_path / "g.mp4.analysis.jsonl")
    result = CliRunner().invoke(main, ["track", str(src)])
    assert result.exit_code == 0, result.output
    assert "20 frames, 2 tracks" in result.output


def test_people_off_the_pitch_are_not_tracked(tmp_path):
    src = _detections_file(tmp_path / "g.mp4.analysis.jsonl")
    # The top half of the frame: the second person (y = 250) is outside.
    top = [(0, 0), (640, 0), (640, 180), (0, 180)]
    result = track_analysis(src, area=top)
    assert result.tracks == 1
    analysis = Analysis.load(result.output)
    assert analysis.header.params["area"] == [list(p) for p in top]
    for frame in analysis.frames.values():
        assert [d.track_id for d in frame.detections] == [1, None, None]
        assert len(frame.detections) == 3  # kept, just not tracked

    # Other settings replace the tracked file: it is derived from the detections.
    assert track_analysis(src).tracks == 2
    assert "area" not in Analysis.load(result.output).header.params


def test_track_cli_area(tmp_path):
    from openpitch.core.schema.annotations import (
        Annotations,
        VideoRef,
        View,
        annotations_path,
    )

    src = _detections_file(tmp_path / "g.mp4.analysis.jsonl")
    runner = CliRunner()
    result = runner.invoke(main, ["track", str(src), "--area", "0,0 640,0 640,180 0,180"])
    assert result.exit_code == 0, result.output
    assert "1 tracks" in result.output
    result = runner.invoke(main, ["track", str(src), "--area", "0,0 640,0"])
    assert result.exit_code != 0 and "three points" in result.output

    # auto: the area saved for the video (the header names it g.mp4 next to the file).
    header = Analysis.load(src).header
    ref = VideoRef(content_hash=header.video.content_hash, path_hint="g.mp4", time_base="1/30")
    ann = Annotations.open(annotations_path(tmp_path / "g.mp4"), ref)
    ann.put_view(View(area=[(0, 0), (640, 0), (640, 180), (0, 180)]))
    result = runner.invoke(main, ["track", str(src)])
    assert result.exit_code == 0, result.output
    assert "pitch area: 4 points" in result.output and "1 tracks" in result.output
    result = runner.invoke(main, ["track", str(src), "--area", "none"])
    assert "2 tracks" in result.output


def test_the_ball_gets_its_own_track_ids(tmp_path):
    # A ball moving along the frame (weak), a leaf flickering at one spot (strong).
    header = Header(video=VIDEO, params={"stage": "detect"})
    src = tmp_path / "b.mp4.analysis.jsonl"
    with AnalysisWriter.open(src, header) as w:
        for f in range(150):  # 5 s: longer than a ball stays at one spot
            dets = [
                Detection(cls="person", conf=0.9, bbox=box(100 + f, 100)),
                Detection(cls="ball", conf=0.08, bbox=box(20 + 4 * f, 300, 8, 8)),
            ]
            if f % 3 == 0:
                dets.append(Detection(cls="ball", conf=0.5, bbox=box(600, 320, 8, 8)))
            w.write(Frame(frame=f, pts=f, detections=dets))
    result = track_analysis(src)
    assert (result.ball_frames, result.ball_segments, result.tracks) == (150, 1, 1)
    analysis = Analysis.load(result.output)
    assert analysis.header.params["ball"]["max_gap"] == 0.27
    for frame in analysis.frames.values():
        ids = [d.track_id for d in frame.detections]
        assert ids[:2] == [2, 1]  # the ball segment is 1, the player follows
        assert ids[2:] in ([], [None])  # the leaf is not chosen

    result = track_analysis(src, select_ball_path=False)
    assert result.ball_frames == 0
    frame = Analysis.load(result.output).frames[3]
    assert [d.track_id for d in frame.detections] == [1, None, None]

    out = CliRunner().invoke(main, ["track", str(src)])
    assert "ball: in 150 frames (0 interpolated), 1 segments" in out.output


def test_a_grown_detection_file_is_tracked_again(tmp_path):
    # A detection run still writing: tracking a part, then the whole, must not resume
    # the part (its ball path was chosen without the later frames).
    header = Header(video=VIDEO, params={"stage": "detect"})
    src = tmp_path / "b.mp4.analysis.jsonl"

    def frame(f):
        return Frame(
            frame=f,
            pts=f,
            detections=[Detection(cls="ball", conf=0.08, bbox=box(20 + 4 * f, 300, 8, 8))],
        )

    with AnalysisWriter.open(src, header) as w:
        for f in range(60):
            w.write(frame(f))
    first = track_analysis(src)
    assert first.frames == 60
    assert Analysis.load(first.output).header.params["detections"]["frames"] == 60
    with AnalysisWriter.open(src, header) as w:  # resumes: appends
        for f in range(60, 150):
            w.write(frame(f))
    second = track_analysis(src)
    assert second.frames == 150 and second.ball_frames == 150
    tracked = Analysis.load(second.output)
    assert tracked.header.params["detections"]["frames"] == 150
    assert len(tracked.frames) == 150


def test_the_lost_track_limit_is_in_seconds():
    # Hidden for 40 frames: 0.67 s at 60 fps (kept with 1 s), 1.33 s at 30 fps (dropped).
    frames = [[(box(100, 200), 0.9)] for _ in range(10)]
    frames += [[] for _ in range(40)]
    frames += [[(box(100, 200), 0.9)] for _ in range(5)]
    spec = TrackerSpec(lost_for=1.0)
    assert _run(ByteTracker(spec, fps=60), frames)[-1] == [1]
    assert _run(ByteTracker(spec, fps=30), frames)[-1] != [1]


def test_tracking_uses_the_frame_rate_of_the_video(tmp_path):
    from openpitch.core.track.run import _fps

    src = _detections_file(tmp_path / "g.mp4.analysis.jsonl")  # pts = frame, 1/30
    assert _fps(src, Analysis.load(src).header) == 30.0


def test_tracking_only_the_playing_time(tmp_path):
    src = _detections_file(tmp_path / "g.mp4.analysis.jsonl")  # frames 0, 2, .., 38
    result = track_analysis(src, periods=[(10, 30)])
    analysis = Analysis.load(result.output)
    assert analysis.header.params["periods"] == [[10, 30]]
    assert sorted(analysis.frames) == list(range(0, 40, 2))  # every frame is kept
    for f, frame in analysis.frames.items():
        tracked = any(d.track_id for d in frame.detections)
        assert tracked == (10 <= f < 30), f
    # Other periods: tracked again.
    again = track_analysis(src, periods=[(0, 40)])
    frames = Analysis.load(again.output).frames.values()
    assert all(any(d.track_id for d in fr.detections) for fr in frames)


def test_track_cli_finds_the_playing_time(tmp_path):
    from openpitch.core.schema.annotations import (
        PERIOD,
        Annotations,
        Event,
        VideoRef,
        annotations_path,
    )

    src = _detections_file(tmp_path / "g.mp4.analysis.jsonl")
    header = Analysis.load(src).header
    ref = VideoRef(content_hash=header.video.content_hash, path_hint="g.mp4", time_base="1/30")
    ann = Annotations.open(annotations_path(tmp_path / "g.mp4"), ref)
    ann.put(Event(event_type=PERIOD, pts_start=10, pts_end=30))
    result = CliRunner().invoke(main, ["track", str(src)])
    assert result.exit_code == 0, result.output
    assert "playing time: 1 periods" in result.output
    out = Analysis.load(tracked_path(src))
    assert out.header.params["periods"] == [[10, 30]]
    result = CliRunner().invoke(main, ["track", str(src), "--periods", "none"])
    assert "periods" not in Analysis.load(tracked_path(src)).header.params


def _ball_file(path, missed, fps=30, n=90, step=1, periods_cut=None, weights=None):
    """A ball moving 4 px a frame, missed in the frames of ``missed``, with a score
    that rises over time."""
    video = VIDEO.model_copy(update={"frame_count": n, "fps_nominal": float(fps)})
    params = {"stage": "detect"}
    if weights is not None:
        params["detector"] = {"weights": weights}
    header = Header(video=video, params=params)
    with AnalysisWriter.open(path, header) as w:
        for f in range(0, n, step):
            dets = [Detection(cls="person", conf=0.9, bbox=box(100, 100))]
            if f not in missed:
                conf = 0.1 + f / 1000
                dets.append(Detection(cls="ball", conf=conf, bbox=box(20 + 4 * f, 300, 8, 8)))
            w.write(Frame(frame=f, pts=f, detections=dets))
    return path


def _balls(analysis):
    """frame -> the chosen ball."""
    out = {}
    for f, frame in analysis.frames.items():
        chosen = [d for d in frame.detections if d.cls == "ball" and d.track_id]
        assert len(chosen) <= 1
        if chosen:
            out[f] = chosen[0]
    return out


def test_short_ball_gaps_are_filled(tmp_path):
    src = _ball_file(tmp_path / "b.mp4.analysis.jsonl", {30, 31, 32, 60, 61})
    result = track_analysis(src)
    assert (result.ball_frames, result.ball_interpolated, result.ball_segments) == (90, 5, 1)
    analysis = Analysis.load(result.output)
    assert analysis.header.params["ball"]["fill_gap"] == 0.5
    balls = _balls(analysis)
    assert sorted(balls) == list(range(90))
    for f in (30, 31, 32, 60, 61):
        ball = balls[f]
        assert ball.interpolated and ball.track_id == 1
        assert np.allclose(ball.bbox, box(20 + 4 * f, 300, 8, 8), atol=0.06)
    # The lower score of the two detections the gap lies between.
    assert balls[31].conf == pytest.approx(0.1 + 29 / 1000, abs=1e-3)
    assert not any(b.interpolated for f, b in balls.items() if f not in (30, 31, 32, 60, 61))

    out = CliRunner().invoke(main, ["track", str(src), "--fill-gap", "0"])
    assert "ball: in 85 frames (0 interpolated), 1 segments" in out.output
    assert all(not b.interpolated for b in _balls(Analysis.load(tracked_path(src))).values())
    out = CliRunner().invoke(main, ["track", str(src)])
    assert "ball: in 90 frames (5 interpolated), 1 segments" in out.output
    assert Analysis.load(tracked_path(src)).header.params["ball"]["air_hits"] == 3
    out = CliRunner().invoke(main, ["track", str(src), "--air-hits", "0"])
    assert out.exit_code == 0
    assert Analysis.load(tracked_path(src)).header.params["ball"]["air_hits"] == 0


def test_trained_weights_take_a_looser_static_rule(tmp_path):
    from openpitch.core.track.ball import BallSpec, static_share_for, trained_weights_name

    assert not trained_weights_name("yolo26m.pt")
    assert not trained_weights_name("/models/YOLO11x.pt")
    assert not trained_weights_name("rtdetr-l.pt")
    assert trained_weights_name("ball-osmo-1")
    assert trained_weights_name("/somewhere/best.pt")
    assert static_share_for({"stage": "detect"}) == 0.1
    assert static_share_for({"detector": {"weights": "yolo26m.pt"}}) == 0.1
    assert static_share_for({"detector": {"weights": "ball-osmo-1"}}) == 0.5

    def share(src, ball=None):
        track_analysis(src, ball=ball)
        return Analysis.load(tracked_path(src)).header.params["ball"]["static_share"]

    stock = _ball_file(tmp_path / "s.mp4.analysis.jsonl", set(), weights="yolo26m.pt")
    trained = _ball_file(tmp_path / "t.mp4.analysis.jsonl", set(), weights="ball-osmo-1")
    assert share(stock) == 0.1
    assert share(trained) == 0.5
    # Given explicitly, it holds for any weights.
    assert share(trained, BallSpec(static_share=0.2)) == 0.2
    out = CliRunner().invoke(main, ["track", str(stock), "--static-share", "0.3"])
    assert out.exit_code == 0, out.output
    assert Analysis.load(tracked_path(stock)).header.params["ball"]["static_share"] == 0.3


def test_long_ball_gaps_and_segment_changes_are_not_filled(tmp_path):
    # 6 missed frames: 0.2 s, more than a fill gap of 0.1 s.
    src = _ball_file(tmp_path / "b.mp4.analysis.jsonl", set(range(30, 36)))
    from openpitch.core.track.ball import BallSpec

    result = track_analysis(src, ball=BallSpec(fill_gap=0.1))
    assert result.ball_interpolated == 0
    # 12 missed frames (0.4 s): the path splits into two segments; not filled across.
    src = _ball_file(tmp_path / "c.mp4.analysis.jsonl", set(range(30, 42)))
    result = track_analysis(src)
    assert (result.ball_interpolated, result.ball_segments) == (0, 2)


def test_ball_gaps_are_not_filled_across_a_period_boundary(tmp_path):
    src = _ball_file(tmp_path / "b.mp4.analysis.jsonl", {44, 45, 46, 47})
    # Back to back periods: the path continues over the boundary (0.17 s), the filling
    # does not.
    result = track_analysis(src, periods=[(0, 46), (46, 90)])
    assert result.ball_segments == 1 and result.ball_interpolated == 0
    result = track_analysis(src, periods=[(0, 90)])
    assert result.ball_interpolated == 4


def test_ball_gaps_are_filled_in_the_reference_picture(tmp_path):
    from openpitch.core.motion import apply, write_motion

    # The camera jumps 30 px right in frame 31 and back in frame 33: in the picture the
    # ball jumps, in the reference picture it moves on steadily.
    n = 90
    shift = {31: 30.0, 32: 30.0}

    def to_ref(f):  # frame picture -> reference picture
        return np.array([[1, 0, shift.get(f, 0.0)], [0, 1, 0], [0, 0, 1]], float)

    video = VIDEO.model_copy(update={"frame_count": n, "fps_nominal": 30.0})
    src = tmp_path / "b.mp4.analysis.jsonl"
    with AnalysisWriter.open(src, Header(video=video, params={"stage": "detect"})) as w:
        for f in range(n):
            dets = []
            if f not in (30, 31, 32):
                ((x, y),) = apply(np.linalg.inv(to_ref(f)), np.array([[20 + 4 * f, 300]]))
                dets.append(Detection(cls="ball", conf=0.2, bbox=box(x, y, 8, 8)))
            w.write(Frame(frame=f, pts=f, detections=dets))
    motion = tmp_path / "b.mp4.motion.jsonl"
    frames = list(range(n))
    write_motion(motion, video, frames, frames, [to_ref(f) for f in frames])
    result = track_analysis(src, motion=motion)
    assert result.ball_interpolated == 3
    balls = _balls(Analysis.load(result.output))
    for f in (30, 31, 32):
        x = 20 + 4 * f - shift.get(f, 0.0)  # back in the frame's own picture
        assert np.allclose(balls[f].bbox, box(x, 300, 8, 8), atol=0.06), f


def test_fixed_spots_are_kept_in_the_header_and_never_the_ball(tmp_path):
    # 6 minutes at 2 analyzed frames a second; a cone at (300, 200) all along, the ball
    # on another line every minute.
    n = 6 * 60 * 30
    video = VIDEO.model_copy(update={"frame_count": n, "fps_nominal": 30.0})
    path = tmp_path / "c.mp4.analysis.jsonl"
    with AnalysisWriter.open(path, Header(video=video, params={"stage": "detect"})) as w:
        for f in range(0, n, 15):
            minute, s = divmod(f / 30, 60)
            dets = [
                Detection(cls="person", conf=0.9, bbox=box(100, 100)),
                Detection(cls="ball", conf=0.1, bbox=box(20 + 9 * s, 60 + 25 * minute, 8, 8)),
            ]
            if f % 30 == 0:
                dets.append(Detection(cls="ball", conf=0.6, bbox=box(300, 200, 8, 8)))
            w.write(Frame(frame=f, pts=f, detections=dets))
    result = track_analysis(path)
    assert result.ball_spots is not None and len(result.ball_spots.spots) == 1
    params = Analysis.load(result.output).header.params
    assert params["ball"]["fixed_share"] == 0.9
    x, y, share = params["ball_spots"]["spots"][0]
    assert (round(x), round(y), share) == (300, 200, 1.0)
    balls = _balls(Analysis.load(result.output)).values()
    centres = [((b.bbox[0] + b.bbox[2]) / 2, (b.bbox[1] + b.bbox[3]) / 2) for b in balls]
    assert len(centres) > 500
    assert all(np.hypot(x - 300, y - 200) > 5 for x, y in centres)

    out = CliRunner().invoke(main, ["track", str(path), "--fixed-share", "0"])
    assert out.exit_code == 0, out.output
    params = Analysis.load(tracked_path(path)).header.params
    assert params["ball"]["fixed_share"] == 0 and "ball_spots" not in params
