# SPDX-License-Identifier: GPL-3.0-or-later
"""Camera motion: the motion file, mapping boxes, tracking a swaying camera."""

import json

import numpy as np
import pytest
from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.motion import (
    apply,
    displacement,
    map_boxes,
    rotation_homography,
    write_motion,
)
from openpitch.core.schema.analysis import Analysis, AnalysisVideo
from openpitch.core.schema.motion import (
    Header,
    Motion,
    MotionError,
    MotionTrack,
    MotionWriter,
    Reference,
    dump_record,
    find_motion,
    motion_for_analysis,
    motion_path,
    parse_record,
)
from openpitch.core.sim import Camera, NoiseSpec, SceneSpec, SwaySpec, simulate, synthesize
from openpitch.core.track.run import track_analysis

VIDEO = AnalysisVideo(
    content_hash="opfp1:" + "ab" * 32, width=640, height=360, time_base="1/30", frame_count=90
)
H = rotation_homography(0.4, 0.2, 0.1, 500, (320, 180))


@pytest.mark.parametrize(
    "record",
    [
        Header(video=VIDEO, params={"method": "orb", "stride": 2}),
        Reference(id=0, frame=0, pts=0),
        Reference(id=1, frame=40, pts=40, to_previous=list(H.ravel())),
        Motion(frame=3, pts=3, h=list(H.ravel()), error=0.4123),
        Motion(frame=4, pts=4),
    ],
)
def test_record_round_trip(record):
    line = dump_record(record)
    assert json.loads(line)["type"] == record.type
    back = parse_record(line)
    if isinstance(record, Motion | Reference):
        for name in ("h", "to_previous"):
            a, b = getattr(record, name, None), getattr(back, name, None)
            assert (a is None) == (b is None)
            if a is not None:
                assert np.allclose(a, b, atol=1e-6)
    else:
        assert back == record


def test_geometry():
    assert displacement(np.eye(3), 640, 360) == 0
    assert 3 < displacement(H, 640, 360) < 20
    p = np.array([[10.0, 20.0], [600.0, 300.0]])
    assert np.allclose(apply(np.linalg.inv(H), apply(H, p)), p)
    box = np.array([[100.0, 100.0, 120.0, 150.0]])
    assert np.array_equal(map_boxes(box, None), box)
    moved = map_boxes(box, H)
    assert moved.shape == (1, 4) and not np.allclose(moved, box)


def test_track_composes_references_and_interpolates(tmp_path):
    path = tmp_path / "v.mp4.motion.jsonl"
    with MotionWriter.open(path, Header(video=VIDEO)) as w:
        w.write(Reference(id=0, frame=0, pts=0))
        w.write(Motion(frame=0, pts=0))
        w.write(Motion(frame=2, pts=2, h=list(H.ravel())))
        # After a knock: a new reference, related to the first.
        w.write(Reference(id=1, frame=4, pts=4, to_previous=list(H.ravel())))
        w.write(Motion(frame=4, pts=4))
        w.write(Motion(frame=6, pts=6, h=list(H.ravel())))
        # A new reference that could not be related.
        w.write(Reference(id=2, frame=8, pts=8))
        w.write(Motion(frame=8, pts=8))
    track = MotionTrack.load(path)
    assert np.allclose(track.at(0), np.eye(3)) and np.allclose(track.at(2), H)
    mid = track.at(1)  # halfway between identity and H
    assert np.allclose(mid, (np.eye(3) + H / H[2, 2]) / 2 / ((1 + 1) / 2), atol=1e-6)
    assert np.allclose(track.at(4), H) and np.allclose(track.at(6), H @ H / (H @ H)[2, 2])
    assert track.linked(6) and not track.linked(8)
    assert np.allclose(track.at(8), np.eye(3))
    assert track.at(100) is None
    # Resume: a writer on the same run continues after the last frame.
    with MotionWriter.open(path, Header(video=VIDEO)) as w:
        assert w.last_frame == 8 and w.references == 3
    with pytest.raises(MotionError, match="another"):
        MotionWriter.open(path, Header(video=VIDEO, params={"method": "x"}))


def _swayed_match(tmp_path, sway, duration=10.0):
    spec = SceneSpec(per_team=6, spectators=6, duration=duration, length=50, width=30)
    scene = simulate(spec)
    camera = Camera.for_pitch(spec.length, spec.width)
    det = tmp_path / "synthetic.mp4.analysis.jsonl"
    truth = synthesize(scene, camera, det, noise=NoiseSpec.perfect(), sway=sway)
    return det, truth


def test_motion_maps_a_swaying_camera_back(tmp_path):
    from openpitch.core.sim import tracking_metrics

    det, truth = _swayed_match(tmp_path, SwaySpec(yaw=1.0, pitch=0.8, roll=0.3))
    raw = track_analysis(det, tmp_path / "raw.jsonl", area=truth.area, select_ball_path=False)
    a = Analysis.load(det)
    motion = tmp_path / "synthetic.mp4.motion.jsonl"
    pts = [a.frames[int(f)].pts for f in truth.frames]
    write_motion(motion, a.header.video, truth.frames, pts, truth.motion)
    fixed = track_analysis(
        det, tmp_path / "fixed.jsonl", area=truth.area, select_ball_path=False, motion=motion
    )
    analysis = Analysis.load(fixed.output)
    assert analysis.header.params["motion"]["file"] == motion.name
    raw_m = tracking_metrics(Analysis.load(raw.output), truth)
    fixed_m = tracking_metrics(analysis, truth)
    # Swaying, the drawn area cuts off players near its edge, and the tracker sees the
    # camera's motion on top of the players'.
    assert raw_m.missed > 0 and fixed_m.missed == 0
    assert fixed_m.idf1 > raw_m.idf1 and fixed_m.id_switches < raw_m.id_switches
    # The written boxes keep their source pixels.
    first = next(iter(analysis.frames))
    assert [d.bbox for d in analysis.frames[first].detections] == [
        d.bbox for d in a.frames[first].detections
    ]


def test_cli_uses_the_motion_file_of_the_video(tmp_path):
    det, truth = _swayed_match(tmp_path, SwaySpec(), duration=3.0)
    runner = CliRunner()
    result = runner.invoke(main, ["track", str(det), "--area", "none", "--no-ball"])
    assert result.exit_code == 0 and "camera motion" not in result.output
    a = Analysis.load(det)
    motion = motion_path(tmp_path / "synthetic.mp4")
    pts = [a.frames[int(f)].pts for f in truth.frames]
    write_motion(motion, a.header.video, truth.frames, pts, truth.motion)
    assert find_motion(a.header.video.content_hash, tmp_path / "synthetic.mp4") == motion
    assert motion_for_analysis(det) == motion
    result = runner.invoke(main, ["track", str(det), "--area", "none", "--no-ball"])
    assert result.exit_code == 0, result.output
    assert "camera motion: synthetic.mp4.motion.jsonl" in result.output
    result = runner.invoke(main, ["track", str(det), "--motion", "none", "--no-ball"])
    assert "camera motion" not in result.output
