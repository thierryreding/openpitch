# SPDX-License-Identifier: GPL-3.0-or-later
"""The stitch job end to end on two generated recordings of one scene (docs/design/
panorama.md): sync, geometry, warp, encode, resume, provenance, CLI."""

import json

import av
import numpy as np
import pytest
from click.testing import CliRunner

cv2 = pytest.importorskip("cv2")

from audiogen import RATE, camera, video_with_audio, world  # noqa: E402
from openpitch.cli import main  # noqa: E402
from openpitch.core.jobs import Cancelled  # noqa: E402
from openpitch.core.stitch.run import (  # noqa: E402
    StitchFile,
    StitchSettings,
    stitch_file_path,
    stitch_still,
    stitch_videos,
)
from openpitch.core.video import probe  # noqa: E402
from stitchscene import LENS, render_view, scene_texture, world_panorama  # noqa: E402

#: The right camera started this much later (s).
OFFSET = 1.5
FPS = 10


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    """20 s from each camera of a rig 80 degrees apart, the right one started later."""
    d = tmp_path_factory.mktemp("rig")
    texture = scene_texture(seed=5)
    views = {"left": render_view(texture, yaw=-40), "right": render_view(texture, yaw=40)}
    sound = world(24.0, 21)
    left = video_with_audio(
        d / "left.mp4",
        sound[: 20 * RATE],
        "2026-01-01T10:00:00Z",
        fps=FPS,
        frame=lambda i: views["left"],
        size=(LENS.width, LENS.height),
    )
    right = video_with_audio(
        d / "right.mp4",
        camera(sound, OFFSET, 0.0, 22)[: 20 * RATE],
        "2026-01-01T10:00:01Z",
        fps=FPS,
        frame=lambda i: views["right"],
        size=(LENS.width, LENS.height),
    )
    return left, right, texture


SETTINGS = StitchSettings(
    focal_left=LENS.focal,
    focal_right=LENS.focal,
    warp="cv2",
    encoder="software",
    hwaccel=None,
    part_seconds=1.0,
    start=5.0,
    duration=3.0,
)


def _frames(path):
    with av.open(str(path)) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def test_stitch_video(rig, tmp_path):
    left, right, texture = rig
    out = tmp_path / "pano.mp4"
    seen = []
    r = stitch_videos(left, right, out, SETTINGS, progress=seen.append)
    assert seen[0] == 0.0 and seen[-1] == 1.0 and seen == sorted(seen)
    assert abs(r.sync.offset - OFFSET) < 1e-3
    assert abs(r.geometry.angle_deg - 80) < 0.3
    assert not r.resumed and r.frames == r.total_frames == 3 * FPS
    assert not (tmp_path / "pano.mp4.parts").exists()

    info = probe(out)
    assert (info.width, info.height) == (r.width, r.height)
    assert info.width % 2 == 0 and info.height % 2 == 0
    with av.open(str(out)) as c:
        v = c.streams.video[0]
        assert v.codec_context.name == "hevc"
        assert c.streams.audio and abs(float(c.duration / 1e6) - 3.0) < 0.15
    frames = _frames(out)
    assert len(frames) == 3 * FPS
    # The panorama shows the scene (static here), through two lossy encodes.
    stitch = StitchFile.load(stitch_file_path(out))
    expected = world_panorama(texture, stitch.layout)
    seen_px = frames[10].max(axis=-1) > 20
    diff = np.abs(frames[10].astype(float) - expected.astype(float)).mean(axis=-1)
    assert diff[seen_px].mean() < 12

    # Lineage: the left camera's timeline, both cameras and the geometry.
    (step,) = info.provenance
    assert step.op == "stitch" and step.source.file_name == "left.mp4"
    assert [i.source.file_name for i in step.inputs] == ["left.mp4", "right.mp4"]
    assert abs(step.inputs[1].offset - OFFSET) < 1e-3
    assert step.geometry["layout"]["width"] == r.width
    from openpitch.core.video import load_frame_index

    index = load_frame_index(left)
    assert step.source_pts(0) == index.pts_of(stitch.frames[0])  # 5 s into the left camera
    assert abs(float(index.pts_of(stitch.frames[0]) * index.time_base) - 5.0) < 1 / FPS


def test_stitch_resumes_after_cancel(rig, tmp_path):
    left, right, _ = rig
    out = tmp_path / "pano.mp4"
    count = [0]

    def stop_midway(fraction: float) -> None:
        if fraction > 0.5:
            raise Cancelled()

    with pytest.raises(Cancelled):
        stitch_videos(left, right, out, SETTINGS, progress=stop_midway)
    parts = sorted((tmp_path / "pano.mp4.parts").glob("*.mp4"))
    assert parts and not out.exists()
    assert not list((tmp_path / "pano.mp4.parts").glob("*.partial"))

    def count_calls(fraction: float) -> None:
        count[0] += 1

    r = stitch_videos(left, right, out, SETTINGS, progress=count_calls)
    assert r.resumed and 0 < r.frames < 3 * FPS
    assert r.total_frames == 3 * FPS
    assert len(_frames(out)) == 3 * FPS


def test_stitch_with_a_saved_geometry(rig, tmp_path):
    left, right, texture = rig
    still = tmp_path / "still.png"
    r = stitch_still(left, right, still, 6.0, SETTINGS)
    image = cv2.cvtColor(cv2.imread(str(still)), cv2.COLOR_BGR2RGB)
    assert image.shape[:2] == (r.height, r.width)
    stitch = StitchFile.load(stitch_file_path(still))
    expected = world_panorama(texture, stitch.layout)
    seen_px = image.max(axis=-1) > 20
    assert np.abs(image.astype(float) - expected)[seen_px].mean() < 8

    # Reused: the same geometry, and the sync of the same two files.
    out = tmp_path / "again.png"
    again = stitch_still(left, right, out, 7.0, SETTINGS, geometry=stitch_file_path(still))
    assert again.geometry == r.geometry and again.sync == r.sync


def test_stitch_refuses_unknown_lenses(rig, tmp_path):
    left, right, _ = rig
    from openpitch.core.stitch.geometry import LensError

    with pytest.raises(LensError, match="focal"):
        stitch_still(left, right, tmp_path / "x.png", 6.0, StitchSettings(hwaccel=None))


def test_stitch_cli(rig, tmp_path):
    left, right, _ = rig
    still = tmp_path / "still.jpg"
    args = ["stitch", str(left), str(right), "--focal", "200", "--no-hwdec", "--warp", "cv2"]
    res = CliRunner().invoke(main, [*args, "-o", str(still), "--still", "6", "--top", "20"])
    assert res.exit_code == 0, res.output
    assert "80.0" in res.output and still.exists()
    data = json.loads(stitch_file_path(still).read_text())
    assert data["panorama"]["top"] == 20

    out = tmp_path / "pano.mp4"
    res = CliRunner().invoke(
        main,
        [*args, "-o", str(out), "--geometry", str(stitch_file_path(still)), "--start", "5"]
        + ["--duration", "1", "--encoder", "software", "--bottom", "-30"],
    )
    assert res.exit_code == 0, res.output
    assert "10 frames" in res.output
    data = json.loads(stitch_file_path(out).read_text())
    assert data["panorama"]["top"] == 20 and data["panorama"]["bottom"] == -30

    res = CliRunner().invoke(main, [*args, "-o", str(out), "--still", "6"])
    assert res.exit_code != 0 and "exists" in res.output
