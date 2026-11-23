# SPDX-License-Identifier: GPL-3.0-or-later
"""Tiled detection and the detection job, with fake backends (no GPU)."""

import numpy as np
import pytest
from click.testing import CliRunner

import detect_fake
from openpitch.cli import main
from openpitch.core.detect import Detections, DetectorSpec, TileSpec, make_detector, tile_grid
from openpitch.core.detect.base import available_backends
from openpitch.core.detect.run import detect_frame, detect_video
from openpitch.core.detect.tiling import nms
from openpitch.core.jobs import Cancelled, CancelToken
from openpitch.core.schema.analysis import Analysis, Crop, View
from openpitch.core.video import load_frame_index

RED = DetectorSpec(backend="detect_fake:red")
WHOLE = DetectorSpec(backend="detect_fake:whole")


@pytest.mark.parametrize("size", [(3840, 2160), (1000, 600), (1280, 1280), (500, 300)])
def test_tile_grid_covers_with_overlap(size):
    spec = TileSpec(size=400, overlap=100)
    width, height = size
    tiles = tile_grid(width, height, spec)
    covered = np.zeros((height, width), bool)
    for x1, y1, x2, y2 in tiles:
        assert x2 - x1 <= 400 and y2 - y1 <= 400
        covered[y1:y2, x1:x2] = True
    assert covered.all()
    xs = sorted({t[0] for t in tiles})
    ends = sorted({t[2] for t in tiles})
    assert all(end - start >= 100 for start, end in zip(xs[1:], ends[:-1], strict=False))


def test_nms_by_iou_and_by_containment():
    det = Detections(
        np.array(
            [[0, 0, 10, 10], [1, 1, 11, 11], [2, 2, 6, 6], [50, 50, 60, 60], [0, 0, 10, 10]],
            np.float32,
        ),
        np.array([0.9, 0.8, 0.7, 0.6, 0.5], np.float32),
        np.array(["person", "person", "person", "person", "ball"], dtype=object),
    )
    kept = nms(det)
    # The overlapping box and the fragment inside go; another class is kept.
    assert kept.boxes.tolist() == [[0, 0, 10, 10], [50, 50, 60, 60], [0, 0, 10, 10]]
    assert kept.classes.tolist() == ["person", "person", "ball"]


def _scene(width=1000, height=600, boxes=()):
    image = np.full((height, width, 3), 40, np.uint8)
    for x1, y1, x2, y2 in boxes:
        image[y1:y2, x1:x2] = (255, 0, 0)
    return image


def test_tiles_find_cut_objects_once():
    truth = [(390, 100, 420, 180), (10, 10, 40, 60), (580, 280, 640, 330), (100, 400, 900, 450)]
    image = _scene(boxes=truth)
    spec = TileSpec(size=400, overlap=120)
    detector = make_detector(RED)
    detect_fake.CALLS.clear()
    det = detect_frame(image, detector, spec)
    got = sorted(tuple(int(v) for v in b) for b in det.boxes)
    assert got == sorted(truth)  # the wide box comes from the full-frame pass
    (sizes,) = detect_fake.CALLS
    assert len(sizes) == len(tile_grid(1000, 600, spec)) + 1 and sizes[-1] == (1000, 600)


def test_without_full_frame_a_box_wider_than_the_overlap_is_lost():
    image = _scene(boxes=[(100, 400, 900, 450)])
    det = detect_frame(image, make_detector(RED), TileSpec(size=400, overlap=120, full_frame=False))
    assert len(det) == 0


def test_detect_video_with_stride_crop_and_resume(videos, tmp_path):
    src = videos["regular"]  # 90 frames, 64x48
    out = tmp_path / "a.analysis.jsonl"
    view = View(id="left", crop=Crop(x=8, y=4, w=32, h=40))

    token = CancelToken()
    seen = []

    def stop_after_some(fraction):
        seen.append(fraction)
        if len(seen) == 5:
            token.cancel()

    with pytest.raises(Cancelled):
        detect_video(
            src, out, detector=WHOLE, stride=3, view=view, progress=stop_after_some, cancel=token
        )
    partial = Analysis.load(out)
    assert 0 < len(partial.frames) < 30

    result = detect_video(src, out, detector=WHOLE, stride=3, view=view)
    assert result.resumed and result.frames == 30 - len(partial.frames)
    analysis = Analysis.load(out)
    index = load_frame_index(src)
    assert sorted(analysis.frames) == list(range(0, 90, 3))
    frame = analysis.frames[42]
    assert frame.pts == index.pts_of(42)
    (det,) = frame.detections
    assert det.bbox == (8.0, 4.0, 40.0, 44.0)  # source pixels, not crop pixels
    header = analysis.header
    assert header.view == view and header.video.content_hash == index.content_hash
    assert header.params["stride"] == 3 and header.models[0].name == "fake-whole"

    with pytest.raises(ValueError, match="another analysis"):
        detect_video(src, out, detector=WHOLE, stride=2, view=view)


def test_detect_cli(videos, tmp_path):
    out = tmp_path / "x.jsonl"
    args = ["detect", str(videos["regular"]), "-o", str(out), "--backend", "detect_fake:whole"]
    result = CliRunner().invoke(main, [*args, "--tile", "0", "--start", "1", "--duration", "1"])
    assert result.exit_code == 0, result.output
    assert sorted(Analysis.load(out).frames) == list(range(30, 60))
    again = CliRunner().invoke(main, [*args, "--tile", "0", "--start", "1", "--duration", "1"])
    assert "0 frames (continued)" in again.output


def test_available_backends_reports_reasons():
    backends = available_backends()
    assert set(backends) == {"ultralytics"}
    reason = backends["ultralytics"]
    assert reason is None or "not installed" in reason


@pytest.mark.gpu
def test_ultralytics_backend_runs():
    detector = make_detector(DetectorSpec(weights="yolo26n.pt", imgsz=640))
    (det,) = detector.detect([np.zeros((480, 640, 3), np.uint8)])
    assert len(det) == 0
    assert detector.model_ref().version.startswith("sha256:")


def test_frames_are_decoded_in_the_detectors_channel_order(tmp_path):
    from videogen import VideoSpec, make_video

    # Patches content: a red patch must be found by an RGB and a BGR detector alike.
    src = make_video(tmp_path / "p.mp4", VideoSpec(frames=3, content="patches", lossless=True))
    a = detect_video(src, tmp_path / "a.jsonl", detector=RED)
    b = detect_video(
        src, tmp_path / "b.jsonl", detector=DetectorSpec(backend="detect_fake:red_bgr")
    )
    boxes_a = [d.bbox for d in Analysis.load(a.output).frames[0].detections]
    boxes_b = [d.bbox for d in Analysis.load(b.output).frames[0].detections]
    assert boxes_a and boxes_a == boxes_b


def test_class_confidence():
    spec = DetectorSpec(conf=0.25, class_conf={"ball": 0.05})
    assert spec.min_conf == 0.05
    det = Detections(
        np.zeros((4, 4), np.float32),
        np.array([0.3, 0.1, 0.1, 0.03], np.float32),
        np.array(["person", "person", "ball", "ball"], dtype=object),
    )
    kept = spec.keep(det)
    assert kept.classes.tolist() == ["person", "ball"]
    assert kept.scores.tolist() == pytest.approx([0.3, 0.1])
    assert DetectorSpec(class_conf={}).min_conf == 0.25


def test_output_for_keeps_runs_with_other_settings_apart(videos, tmp_path):
    from openpitch.core.detect.run import output_for

    src = tmp_path / "g.mp4"
    src.write_bytes(videos["regular"].read_bytes())
    default = output_for(src, detector=WHOLE)
    assert default.name == "g.mp4.analysis.jsonl"
    detect_video(src, default, detector=WHOLE, end=6)  # a partial run of other settings
    assert output_for(src, detector=WHOLE, stride=2).name == "g.mp4.whole-s2.analysis.jsonl"
    tiled = output_for(src, detector=WHOLE, tiles=TileSpec())
    assert tiled.name == "g.mp4.tiles.analysis.jsonl"
    default.unlink()
    detect_video(src, default, detector=WHOLE, stride=2)  # whole video, stride 2
    assert output_for(src, detector=WHOLE, stride=2) == default  # same settings: continue


def test_detect_only_the_playing_time(videos, tmp_path):
    from openpitch.core.detect.run import detect_params

    src = videos["regular"]  # 90 frames
    index = load_frame_index(src)
    p = index.pts_of
    spans = [(p(10), p(30)), (p(61), p(70))]
    out = tmp_path / "p.analysis.jsonl"
    token = CancelToken()
    seen = []

    def stop_soon(fraction):
        seen.append(fraction)
        if len(seen) == 4:
            token.cancel()

    with pytest.raises(Cancelled):
        detect_video(
            src, out, detector=WHOLE, stride=3, periods=spans, progress=stop_soon, cancel=token
        )
    result = detect_video(src, out, detector=WHOLE, stride=3, periods=spans)
    assert result.resumed
    analysis = Analysis.load(out)
    # The stride grid (0, 3, 6, ...) inside the playing time.
    assert sorted(analysis.frames) == [12, 15, 18, 21, 24, 27, 63, 66, 69]
    assert analysis.header.params["periods"] == [list(s) for s in spans]
    # Without periods the params are what they always were: running files resume.
    assert "periods" not in detect_params(WHOLE, None, 3, 0, 90)
    assert "periods" not in detect_params(WHOLE, None, 3, 0, 90, [])


def test_detect_cli_periods(videos, tmp_path):
    from openpitch.core.schema.annotations import PERIOD, Event, open_for_video

    src = tmp_path / "g.mp4"
    src.write_bytes(videos["regular"].read_bytes())
    index = load_frame_index(src)
    ann = open_for_video(src, index)
    ann.put(Event(event_type=PERIOD, pts_start=index.pts_of(30), pts_end=index.pts_of(40)))
    args = ["detect", str(src), "--backend", "detect_fake:whole", "--tile", "0"]
    result = CliRunner().invoke(main, [*args, "-o", str(tmp_path / "a.jsonl")])
    assert result.exit_code == 0, result.output
    assert len(Analysis.load(tmp_path / "a.jsonl").frames) == 90  # default: everything
    result = CliRunner().invoke(main, [*args, "-o", str(tmp_path / "b.jsonl"), "--periods", "auto"])
    assert result.exit_code == 0, result.output
    assert "playing time: 1 periods" in result.output
    assert sorted(Analysis.load(tmp_path / "b.jsonl").frames) == list(range(30, 40))


AREA = ((0, 1350), (885, 1232), (2400, 1232), (3840, 1420), (3840, 2340), (1800, 2430), (0, 2100))


def test_tiles_over_the_far_part_of_the_pitch_area():
    whole = tile_grid(3840, 2880, TileSpec())
    far = tile_grid(3840, 2880, TileSpec(area=AREA))
    assert len(whole) == 12 and len(far) == 4
    top = min(y for _, y in AREA)
    assert all(y1 == top - 256 for _, y1, _, _ in far)  # room for heads on the far line
    assert all(y2 <= top + 0.5 * (2430 - top) + 256 + 1 for _, _, _, y2 in far)
    deep = tile_grid(3840, 2880, TileSpec(area=AREA, area_depth=1.0))
    assert len(deep) == 8
    # Tiles that do not touch the area are left out.
    corner = ((0, 0), (500, 0), (500, 500), (0, 500))
    spec = TileSpec(size=400, overlap=100, area=corner, area_depth=1.0)
    assert tile_grid(3840, 2880, spec) == [
        (0, 0, 400, 400),
        (200, 0, 600, 400),
        (0, 200, 400, 600),
        (200, 200, 600, 600),
    ]


def test_a_single_tile_that_is_not_the_frame_is_still_a_tile():
    image = _scene(boxes=[(30, 30, 60, 90)])  # 1000x600
    spec = TileSpec(size=400, overlap=100, area=((10, 10), (300, 10), (300, 200), (10, 200)))
    assert len(tile_grid(1000, 600, spec)) == 1
    detect_fake.CALLS.clear()
    det = detect_frame(image, make_detector(RED), spec)
    assert [tuple(int(v) for v in b) for b in det.boxes] == [(30, 30, 60, 90)]
    (sizes,) = detect_fake.CALLS
    assert sizes[0] != (1000, 600) and sizes[-1] == (1000, 600)  # a tile, then the frame


def test_params_without_an_area_are_unchanged():
    from openpitch.core.detect.run import detect_params

    params = detect_params(DetectorSpec(), TileSpec(), 2, 0, 100)
    assert set(params["tiles"]) == {"size", "overlap", "full_frame", "iou", "ios"}
    with_area = detect_params(DetectorSpec(), TileSpec(area=AREA), 2, 0, 100)
    assert with_area["tiles"]["area_depth"] == 0.5 and len(with_area["tiles"]["area"]) == 7


def test_detect_cli_tiles_the_pitch_area(videos, tmp_path):
    from openpitch.core.schema.annotations import View, open_for_video

    src = tmp_path / "game.mp4"
    src.write_bytes(videos["regular"].read_bytes())  # 64x48
    open_for_video(src, load_frame_index(src)).put_view(
        View(area=[(4, 30), (60, 30), (60, 44), (4, 44)])
    )
    args = ["detect", str(src), "--backend", "detect_fake:whole", "--tile", "32"]
    args += ["--overlap", "8", "--duration", "0.2", "--tile-area", "auto"]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert "tiles over the pitch area (4 points)" in result.output
    header = Analysis.load(tmp_path / "game.mp4.analysis.jsonl").header
    assert header.params["tiles"]["area"] == [[4, 30], [60, 30], [60, 44], [4, 44]]
