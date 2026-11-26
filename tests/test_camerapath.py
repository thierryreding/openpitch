# SPDX-License-Identifier: GPL-3.0-or-later
"""Camera paths on clips (docs/decisions/0016): the record, interpolation, the layout
they were made for, editing, and suggestions that never replace a reviewed path."""

import json

import pytest
from pydantic import ValidationError

from openpitch.core.schema.annotations import (
    Annotations,
    CameraKey,
    CameraPath,
    Event,
    Generator,
    VideoRef,
    dump_record,
    parse_record,
)
from openpitch.core.stitch.camerapath import (
    PathCurve,
    evaluate,
    fits,
    key_near,
    layout_id,
    with_key,
    without_key,
)
from stitchscene import level_layout

VIDEO = VideoRef(content_hash="opfp1:" + "ab" * 32, path_hint="pano.mp4", time_base="1/1000")
LAYOUT = level_layout(300.0)


def _path(*keys, **kw) -> CameraPath:
    return CameraPath(keys=[CameraKey(pts=p, yaw=y, pitch=t, fov=f) for p, y, t, f in keys], **kw)


AUTO = dict(
    source="auto",
    status="suggested",
    generator=Generator(stage="follow", params="0123456789abcdef"),
)


def test_round_trip():
    path = _path((0, -20.0, -8.0, 80.0), (500, 10.0, -6.0, 60.0), layout="abc", **AUTO)
    event = Event(pts_start=0, pts_end=1000, camera_path=path)
    line = dump_record(event)
    assert parse_record(line) == event
    assert json.loads(line)["camera_path"]["keys"][1] == {
        "pts": 500,
        "yaw": 10.0,
        "pitch": -6.0,
        "fov": 60.0,
    }


def test_event_without_path_is_unchanged():
    line = dump_record(Event(pts_start=0, pts_end=1000))
    assert "camera_path" not in line


def test_older_readers_ignore_unknown_fields():
    """Unknown fields of a record are ignored (pydantic's default), which is what lets
    an older OpenPitch read a clip with a path, or a path with fields of a later one."""
    line = json.loads(
        dump_record(Event(pts_start=0, pts_end=1000, camera_path=_path((0, 0, 0, 80))))
    )
    line["camera_path"]["roll"] = 3.0
    line["something_new"] = {"a": 1}
    event = parse_record(json.dumps(line))
    assert event.camera_path is not None and event.pts_end == 1000


def test_keys_must_increase():
    with pytest.raises(ValidationError):
        _path((100, 0, 0, 80), (100, 1, 0, 80))
    with pytest.raises(ValidationError):
        CameraPath(keys=[])


def test_passes_through_keys_and_holds_outside():
    path = _path((1000, -30.0, -8.0, 80.0), (1500, 0.0, -5.0, 60.0), (2500, 20.0, -10.0, 90.0))
    curve = PathCurve(path)
    for key in path.keys:
        yaw, pitch, fov = curve.at(key.pts)
        assert (yaw, pitch, fov) == pytest.approx((key.yaw, key.pitch, key.fov))
    assert curve.at(0) == pytest.approx((-30.0, -8.0, 80.0))
    assert curve.at(10_000) == pytest.approx((20.0, -10.0, 90.0))
    assert evaluate(path, 1250)[0] == pytest.approx(curve.at(1250)[0])


def test_single_key_is_constant():
    curve = PathCurve(_path((500, 12.0, -3.0, 70.0)))
    assert curve.at(0) == curve.at(500) == curve.at(9000) == pytest.approx((12.0, -3.0, 70.0))


def test_no_overshoot():
    """A camera that stops at a keyframe does not swing past it: between two keyframes
    every value lies between theirs, and a monotone run stays monotone."""
    keys = [(0, 0.0, 0, 80), (500, 30.0, -10, 50), (1000, 31.0, -10, 50), (1500, 0.0, 0, 90)]
    keys += [(1600, 0.0, 0, 90), (3000, 40.0, 5, 30)]
    path = _path(*keys)
    curve = PathCurve(path)
    for a, b in zip(path.keys, path.keys[1:], strict=False):
        last = None
        for i in range(101):
            t = a.pts + (b.pts - a.pts) * i / 100
            yaw, pitch, fov = curve.at(t)
            for value, lo, hi in (
                (yaw, a.yaw, b.yaw),
                (pitch, a.pitch, b.pitch),
                (fov, a.fov, b.fov),
            ):
                assert min(lo, hi) - 1e-9 <= value <= max(lo, hi) + 1e-9
            if last is not None:
                assert (yaw - last) * (b.yaw - a.yaw) >= -1e-9
            last = yaw


def test_smooth():
    """No kink at a keyframe in the middle of a steady pan."""
    curve = PathCurve(_path((0, 0.0, 0, 80), (500, 10.0, 0, 80), (1000, 20.0, 0, 80)))
    before = curve.at(500)[0] - curve.at(499)[0]
    after = curve.at(501)[0] - curve.at(500)[0]
    assert before == pytest.approx(after, rel=1e-3)


def test_fov_zooms_steadily():
    """In log-tan space the middle of a zoom from 90 to 30 degrees is not 60."""
    curve = PathCurve(_path((0, 0, 0, 90), (1000, 0, 0, 30)))
    fov = curve.at(500)[2]
    assert 30 < fov < 60


def test_layout_id_and_fits():
    lid = layout_id(LAYOUT)
    assert lid == layout_id(LAYOUT.model_validate_json(LAYOUT.model_dump_json()))
    restitched = level_layout(300.0, left=-90.0)
    assert layout_id(restitched) != lid
    path = _path((0, 0, 0, 80), layout=lid)
    assert fits(path, LAYOUT) is True
    assert fits(path, restitched) is False
    assert fits(path, None) is None
    assert fits(_path((0, 0, 0, 80)), LAYOUT) is None


def test_set_and_delete_keys():
    key = CameraKey(pts=1000, yaw=5.0, pitch=-8.0, fov=80.0)
    path = with_key(None, key, tolerance=16, layout="abc")
    assert path.source == "manual" and path.layout == "abc" and len(path.keys) == 1
    path = with_key(path, CameraKey(pts=2000, yaw=9.0, pitch=-8.0, fov=70.0), tolerance=16)
    path = with_key(path, CameraKey(pts=500, yaw=1.0, pitch=-8.0, fov=70.0), tolerance=16)
    assert [k.pts for k in path.keys] == [500, 1000, 2000]
    # Within a frame of a keyframe: it moves, at the keyframe's own time.
    path = with_key(path, CameraKey(pts=1010, yaw=7.0, pitch=-6.0, fov=60.0), tolerance=16)
    assert [k.pts for k in path.keys] == [500, 1000, 2000] and path.keys[1].yaw == 7.0
    assert key_near(path, 1990, 16) == 2 and key_near(path, 1500, 16) is None
    path = without_key(path, 1990, tolerance=16)
    assert [k.pts for k in path.keys] == [500, 1000]
    assert without_key(path, 1500, tolerance=16) is path
    path = without_key(without_key(path, 500, 16), 1000, 16)
    assert path is None


def test_editing_a_suggestion_confirms_it():
    path = _path((0, 0, 0, 80), (500, 10, 0, 80), **AUTO)
    edited = with_key(path, CameraKey(pts=250, yaw=3, pitch=0, fov=80), tolerance=16)
    assert edited.source == "auto" and edited.status == "confirmed"
    assert edited.generator == path.generator
    assert without_key(path, 500, 16).status == "confirmed"


def _annotations(tmp_path) -> tuple[Annotations, Event]:
    annotations = Annotations.open(tmp_path / "pano.mp4.annotations.jsonl", VIDEO)
    clip = annotations.put(Event(pts_start=0, pts_end=4000))
    return annotations, clip


def test_suggestions_replace_only_suggested(tmp_path):
    annotations, clip = _annotations(tmp_path)
    first = _path((0, 0, 0, 80), **AUTO)
    assert annotations.suggest_path(clip.id, first)
    assert not annotations.suggest_path(clip.id, first)  # the same again: nothing to do
    second = _path((0, 5, 0, 80), **AUTO)
    assert annotations.suggest_path(clip.id, second)
    assert annotations.get(clip.id).camera_path == second

    annotations.confirm_path(clip.id)
    assert annotations.get(clip.id).camera_path.status == "confirmed"
    assert not annotations.suggest_path(clip.id, first)
    assert annotations.get(clip.id).camera_path.keys == second.keys

    other = annotations.put(Event(pts_start=5000, pts_end=8000))
    annotations.put_path(other.id, _path((5000, -10, -8, 70)))  # by hand
    assert not annotations.suggest_path(other.id, first)
    assert annotations.get(other.id).camera_path.source == "manual"

    with pytest.raises(ValueError):
        annotations.suggest_path(clip.id, _path((0, 0, 0, 80)))

    reloaded = Annotations.load(annotations.path)
    assert reloaded.get(clip.id).camera_path.status == "confirmed"
    assert reloaded.get(other.id).camera_path.keys[0].yaw == -10
    annotations.put_path(other.id, None)
    assert Annotations.load(annotations.path).get(other.id).camera_path is None
