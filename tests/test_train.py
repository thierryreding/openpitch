# SPDX-License-Identifier: GPL-3.0-or-later
"""Fine-tuning the detector (docs/decisions/0027): the training set, its pictures, the
model card, and the job with a stand-in trainer and detector (no GPU)."""

import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.detect.base import Detections
from openpitch.core.schema import analysis as A
from openpitch.core.schema.annotations import PERIOD, Annotations, Event, VideoRef, View
from openpitch.core.schema.annotations import annotations_path as ann_path
from openpitch.core.schema.labels import SPARE, Label, Labels
from openpitch.core.schema.labels import locate as labels_locate
from openpitch.core.train import SetSettings, build_set, load_set, save_set
from openpitch.core.train.manifest import place
from openpitch.core.train.run import (
    TrainSettings,
    list_models,
    train_detector,
    trained_dir,
    trained_weights,
    training_files,
)
from openpitch.core.train.tiles import cut_tiles, tile_boxes, write_dataset
from openpitch.core.video import load_frame_index
from videogen import VideoSpec, make_video

W, H = 128, 96
TILE = 32
#: Frames 0..79 are the playing time; 80..89 are not.
PLAY = 80
BIG = {15, 46, 61}  # frames whose chosen ball is large (near the camera)


def _ball(frame: int) -> tuple[float, float, float, float]:
    x = 20.0 + frame
    size = 16.0 if frame in BIG else 4.0
    return (x, 50.0, x + size, 50.0 + size)


def _make(
    tmp_path: Path, name: str, labeled: bool = True, gop: int = 15, skip: frozenset = frozenset()
) -> Path:
    path = make_video(tmp_path / name, VideoSpec(frames=90, width=W, height=H, gop=gop))
    index = load_frame_index(path)
    pts = index.pts_of
    ref = VideoRef(content_hash=index.content_hash, time_base=str(index.time_base))
    ann = Annotations.open(ann_path(path), ref)
    ann.put_view(View(area=[(10, 40), (118, 40), (118, 90), (10, 90)]))
    ann.put(Event(event_type=PERIOD, pts_start=pts(0), pts_end=pts(PLAY)))
    video = A.AnalysisVideo(
        content_hash=index.content_hash,
        path_hint=path.name,
        width=W,
        height=H,
        time_base=str(index.time_base),
        frame_count=len(index),
    )
    detect = {
        "stage": "detect",
        "detector": {"backend": "test_train:make_fake", "weights": "base.pt", "imgsz": 32},
        "tiles": None,
        "stride": 1,
    }
    header = A.Header(
        video=video,
        models=[A.ModelRef(role="detector", name="base.pt", version="sha256:0")],
        params={"stage": "track", "detections": {"file": "x", "params": detect}, "ball": {}},
    )
    tracks = path.with_name(path.name + ".tracks.analysis.jsonl")
    with A.AnalysisWriter.open(tracks, header) as w:
        for f in range(90):
            if f in skip:
                continue
            conf = 0.2 if f == 50 else 0.6
            dets = [
                A.Detection(track_id=2, cls="person", conf=0.9, bbox=(30.0, 40.0, 38.0, 60.0)),
                A.Detection(track_id=3, cls="person", conf=0.3, bbox=(60.0, 40.0, 68.0, 60.0)),
                A.Detection(cls="ball", conf=0.1, bbox=(100.0, 10.0, 104.0, 14.0)),
                A.Detection(track_id=1, cls="ball", conf=conf, bbox=_ball(f), interpolated=f == 60),
            ]
            w.write(A.Frame(frame=f, pts=pts(f), detections=dets))
    if labeled:
        labels = Labels.open(labels_locate(path, index.content_hash), ref)
        labels.set_ball(20, pts(20), (40.0, 52.0, 44.0, 56.0))
        labels.set_ball(30, pts(30), None)
        labels.put(Label(frame=45, pts=pts(45), cls="ball", bbox=(100, 10, 104, 14), verdict="not"))
        spare = Label(frame=35, pts=pts(35), cls=SPARE, bbox=(100, 10, 104, 14), source="verified")
        labels.put(spare)
    return path


@pytest.fixture
def videos(tmp_path):
    return _make(tmp_path, "a.mp4"), _make(tmp_path, "b.mp4", gop=10)


def test_the_training_set(videos):
    a, b = videos
    settings = SetSettings(tile=TILE, per_second=2.0, shrink=1.0)
    ts = build_set([a], [b], settings)
    ha, hb = (load_frame_index(v).content_hash for v in (a, b))
    train = [i for i in ts.items if i.content_hash == ha]
    held = [i for i in ts.items if i.content_hash == hb]

    tracker = [i for i in train if i.reason == "tracker"]
    frames = [i.frame for i in tracker]
    # One per half second of play, not on hand-labeled frames, not below conf, not
    # interpolated, not outside the playing time.
    assert frames == [0, 15, 31, 46, 61, 75]
    assert not {20, 30, 45, 50, 60} & set(frames)
    assert max(frames) < PLAY
    times = sorted(load_frame_index(a).seconds(load_frame_index(a).pts_of(f)) for f in frames)
    assert all(t2 - t1 > 0.4 for t1, t2 in zip(times, times[1:], strict=False))
    for i in tracker:
        assert i.kind == "positive" and i.split == "train"
        balls = [x for x in i.boxes if x.cls == "ball"]
        assert [x.source for x in balls] == ["tracker"] and balls[0].bbox == _ball(i.frame)
        # The base model's people from 0.5 only, where they are in the tile.
        people = [x for x in i.boxes if x.cls == "person"]
        assert all(x.bbox == (30.0, 40.0, 38.0, 60.0) and x.source == "base" for x in people)
    # Large balls are cut from a larger region, so they come out at the far side's size.
    shrunk = [i for i in tracker if i.shrunk]
    assert shrunk and all(i.frame in BIG for i in shrunk)
    assert all(i.region[2] - i.region[0] > TILE for i in shrunk)

    by = {(i.frame, i.reason): i for i in train}
    assert by[20, "manual"].kind == "positive"
    assert by[30, "no_ball"].kind == "negative" and not [
        x for x in by[30, "no_ball"].boxes if x.cls == "ball"
    ]
    # A spare ball is a ball for the detector.
    spare = by[35, "spare"]
    assert spare.kind == "positive"
    assert [(x.bbox, x.source) for x in spare.boxes if x.cls == "ball"] == [
        ((100, 10, 104, 14), "verified")
    ]
    rejected = by[45, "rejected"]
    assert rejected.kind == "negative"
    x1, y1, x2, y2 = rejected.region
    assert x1 <= 100 and x2 >= 104 and y1 <= 10 and y2 >= 14
    assert all(i.region[2] - i.region[0] <= W and i.region[3] - i.region[1] <= H for i in train)

    # The held-out video gives only its hand labels, as the validation split.
    assert {i.reason for i in held} == {"manual", "no_ball", "rejected", "spare"}
    assert {i.split for i in held} == {"val"}
    entries = {v.content_hash: v for v in ts.header.videos}
    assert entries[hb].role == "hold_out" and entries[ha].counts["tracker"] == len(tracker)
    assert entries[ha].far_ball == pytest.approx(4.0)
    assert entries[ha].camera.width == W and entries[ha].detector == "base.pt"


def test_labels_on_frames_the_analysis_skipped(tmp_path):
    # Frame 20 (manual ball) and 30 (no ball) are not analyzed: their people come from a
    # neighbour, at their own time. Frame 45 has no analyzed neighbour: left out.
    a = _make(tmp_path, "a.mp4", skip=frozenset({20, 30, 44, 45, 46}))
    ts = build_set([a], [], SetSettings(tile=TILE, per_second=0.0))
    pts = load_frame_index(a).pts_of
    by = {(i.frame, i.reason): i for i in ts.items}
    manual = by[20, "manual"]
    assert manual.kind == "positive" and manual.pts == pts(20)
    assert any(x.cls == "person" for x in manual.boxes)
    assert by[30, "no_ball"].pts == pts(30)
    assert (45, "rejected") not in by
    notes = ts.header.videos[0].notes
    assert any("2 labeled frames not analyzed" in n for n in notes)
    assert any("1 labeled frames are not in the analysis" in n for n in notes)


def test_the_manifest_has_no_file_names(videos, tmp_path):
    a, b = videos
    ts = build_set([a], [b], SetSettings(tile=TILE, per_second=2.0))
    path = save_set(ts, tmp_path / "set.manifest.jsonl")
    text = path.read_text()
    assert "a.mp4" not in text and "b.mp4" not in text and str(tmp_path) not in text
    again = load_set(path)
    assert again.items == ts.items and again.digest == ts.digest
    # The same videos and settings make the same set.
    assert build_set([a], [b], SetSettings(tile=TILE, per_second=2.0)).digest == ts.digest


def test_a_video_without_labels_or_tracks(tmp_path):
    a = _make(tmp_path, "a.mp4", labeled=False)
    ts = build_set([a], [], SetSettings(tile=TILE, per_second=1.0))
    assert {i.reason for i in ts.items} == {"tracker"}
    bare = make_video(tmp_path / "bare.mp4", VideoSpec(frames=10))
    with pytest.raises(ValueError, match="no tracked analysis"):
        build_set([bare], [], SetSettings(tile=TILE))
    with pytest.raises(ValueError, match="given twice"):
        build_set([a], [a], SetSettings(tile=TILE))


def test_place_keeps_the_point_inside_the_frame():
    rng = np.random.default_rng(0)
    for x, y in [(0, 0), (127, 95), (64, 48), (5, 90)]:
        x1, y1, x2, y2 = place((x, y), TILE, W, H, rng)
        assert 0 <= x1 <= x <= x2 <= W and 0 <= y1 <= y <= y2 <= H
        assert (x2 - x1, y2 - y1) == (TILE, TILE)
    assert place((10, 10), 500, W, H, rng) == (0, 0, W, H)


def test_tiles_are_cut_and_labeled(videos, tmp_path):
    a, b = videos
    ts = build_set([a], [b], SetSettings(tile=TILE, per_second=2.0, shrink=1.0))
    paths = {load_frame_index(v).content_hash: v for v in (a, b)}
    out = tmp_path / "tiles"
    tiles = cut_tiles(ts, paths, out)
    assert len(tiles) == len(ts.items)
    import cv2

    for t, item in zip(tiles, ts.items, strict=True):
        image = cv2.imread(str(t.image))
        assert image.shape[:2] == (t.height, t.width) and max(t.width, t.height) <= TILE
        assert t.split == item.split and "a.mp4" not in t.image.name
    shrunk = next(i for i, item in enumerate(ts.items) if item.shrunk)
    _, _, scale, boxes = tile_boxes(ts.items[shrunk], TILE)
    ball = next(b for b in boxes if b[0] == "ball")
    assert scale > 1.2 and ball[3] - ball[1] == pytest.approx(16.0 / scale)
    # Cut again: nothing is decoded, the pictures are there.
    stamp = tiles[0].image.stat().st_mtime_ns
    cut_tiles(ts, paths, out)
    assert tiles[0].image.stat().st_mtime_ns == stamp
    with pytest.raises(ValueError, match="no video given"):
        cut_tiles(ts, {}, out)

    names = {0: "person", 32: "sports ball", 33: "kite"}
    dataset = write_dataset(tiles, out, names, {"person": 0, "ball": 32})
    text = dataset.read_text()
    assert "val: images/val" in text and '32: "sports ball"' in text
    item = next(i for i, it in enumerate(ts.items) if it.reason == "manual")
    lines = (out / "labels" / tiles[item].split / (tiles[item].image.stem + ".txt")).read_text()
    classes = sorted(int(line.split()[0]) for line in lines.splitlines())
    assert 32 in classes
    for line in lines.splitlines():
        assert all(0.0 <= float(v) <= 1.0 for v in line.split()[1:])


# -- the job, with a stand-in trainer and detector ----------------------------------------


class _Fake:
    """Finds the ball where the labels put it, more surely with trained weights."""

    channels = "rgb"

    def __init__(self, spec) -> None:
        self.spec = spec
        self.trained = Path(spec.weights).name.startswith("mine")

    def detect(self, images):
        conf = 0.8 if self.trained else 0.2
        boxes = np.array([[40, 52, 44, 56], [100, 10, 104, 14]], np.float32)
        scores = np.array([conf, 0.5], np.float32)
        return [Detections(boxes, scores, np.array(["ball", "ball"], object)) for _ in images]


def make_fake(spec):
    return _Fake(spec)


def _fake_train(weights, tiles, out, *, progress=None, cancel=None, **kw):
    assert tiles and all(t.image.exists() for t in tiles)
    last = out / "last.pt"
    last.write_bytes(b"trained weights")
    if progress is not None:
        progress(1.0)
    return last


def test_train_keeps_weights_and_a_model_card(videos, monkeypatch):
    import openpitch.core.detect.base as base

    a, b = videos
    monkeypatch.setattr(base, "trainer", lambda backend="ultralytics": _fake_train)
    result = train_detector(
        [str(a)],
        [str(b)],
        "mine",
        set_settings=SetSettings(tile=TILE, per_second=2.0),
        settings=TrainSettings(base="base.pt", epochs=1),
    )
    weights = Path(result.weights)
    assert weights == trained_dir() / "mine.pt" and weights.read_bytes() == b"trained weights"
    assert trained_weights("mine") == weights and trained_weights("other") is None
    assert result.images is None and not Path(result.manifest).with_suffix("").name.endswith("x")
    card = json.loads(Path(result.card).read_text())
    assert card["license"] == "AGPL-3.0" and card["base"] == "base.pt"
    assert card["held_out"] == [load_frame_index(b).content_hash]
    assert card["cameras"] == [
        {"model": None, "fov": None, "stabilization": None, "width": W, "height": H}
    ]
    assert "a.mp4" not in Path(result.card).read_text()
    (score,) = result.scores
    # Frames 20 (ball) and 30 (none) are done for the ball on the held-out video.
    assert score.base["frames"] == 2 and score.base["with_ball"] == 1
    assert score.base["top_recall"] == 0.0 and score.trained["top_recall"] == 1.0
    assert score.trained["false_alarms"] == 1  # 0.8 on frame 30, which has no ball
    # The pictures are gone, the set and the weights are listed.
    kinds = [f.kind for f in training_files()]
    assert kinds == ["manifest", "weights", "model-card"]
    assert [p.name for p, _ in list_models()] == ["mine.pt"]
    with pytest.raises(FileExistsError):
        train_detector([str(a)], [], "mine", settings=TrainSettings(base="base.pt"))


def test_train_cli_dry_run(videos):
    a, b = videos
    res = CliRunner().invoke(
        main, ["train", str(a), "--hold-out", str(b), "--dry-run", "--per-second", "2"]
    )
    assert res.exit_code == 0, res.output
    assert "a.mp4 (train" in res.output and "b.mp4 (held out" in res.output
    assert "1 manual" in res.output and "tracker" in res.output
    assert not trained_dir().exists()
    res = CliRunner().invoke(main, ["train", str(a), "--name", "bad/name"])
    assert res.exit_code != 0 and "model name" in res.output
    res = CliRunner().invoke(main, ["data", "training"])
    assert res.exit_code == 0 and "no training sets" in res.output


@pytest.mark.gpu
def test_ultralytics_fine_tunes(videos, tmp_path):
    """A real (tiny) fine-tuning run through the backend: needs the gpu extra and
    downloads the small base weights once."""
    from openpitch.core.detect.ultralytics_backend import train

    a, b = videos
    ts = build_set([a], [b], SetSettings(tile=TILE, per_second=2.0))
    paths = {load_frame_index(v).content_hash: v for v in (a, b)}
    out = tmp_path / "tiles"
    tiles = cut_tiles(ts, paths, out)
    last = train("yolo26n.pt", tiles, out, epochs=1, imgsz=64, batch=4, device="cpu")
    assert last.exists() and last.stat().st_size > 0


def test_exposure_ranges_merge():
    from openpitch.core.train.manifest import ExposureRange

    a = ExposureRange(iso=(800.0, 800.0), shutter=("1/100", "1/100"), wb_kelvin=(6000, 6000))
    b = ExposureRange(
        iso=(1600.0, 6400.0), shutter=("1/125", "1/63"), wb_kelvin=(3000, 3010), changing=["iso"]
    )
    m = ExposureRange.merge([a, b])
    assert m.iso == (800.0, 6400.0) and m.shutter == ("1/125", "1/63")
    assert m.wb_kelvin == (3000, 6000) and m.changing == ["iso"]
    assert ExposureRange.merge([]) is None
