# SPDX-License-Identifier: GPL-3.0-or-later
"""Rendering a clip of a panorama through its camera path (docs/decisions/0016): the
picture along the path, the snapped range, audio, provenance, coarse maps."""

import json

import av
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from openpitch.core.schema.annotations import CameraKey, CameraPath  # noqa: E402
from openpitch.core.stitch.camerapath import PathCurve, layout_id  # noqa: E402
from openpitch.core.stitch.render import RenderSettings, render_clip  # noqa: E402
from openpitch.core.stitch.view import (  # noqa: E402
    View,
    clamp_view,
    coarse_view_maps,
    find_layout,
    render_view,
    view_maps,
)
from openpitch.core.video import load_frame_index, probe  # noqa: E402
from stitchscene import level_layout, scene_texture, world_panorama  # noqa: E402
from videogen import _encode_tone  # noqa: E402

LAYOUT = level_layout(200.0)
FPS = 10
FRAMES = 30
SMALL = RenderSettings(width=320, height=180, encoder="software", maps="coarse", hwaccel=None)


@pytest.fixture(scope="module")
def panorama():
    return world_panorama(scene_texture(seed=5), LAYOUT)


@pytest.fixture(scope="module")
def pano_video(tmp_path_factory, panorama):
    """A 3 s panorama with a keyframe every 5 frames, a tone and its stitch file."""
    d = tmp_path_factory.mktemp("render")
    path = d / "pano.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=FPS)
        stream.height, stream.width = panorama.shape[:2]
        stream.pix_fmt = "yuv420p"
        stream.codec_context.gop_size = 5
        stream.options = {"crf": "12", "bf": "0"}
        audio = out.add_stream("aac", rate=48000)
        audio.layout = "stereo"
        for i in range(FRAMES):
            vf = av.VideoFrame.from_ndarray(panorama, format="rgb24")
            vf.pts = i
            for packet in stream.encode(vf):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
        _encode_tone(out, audio, seconds=FRAMES / FPS)
    stitch = {"kind": "stitch", "layout": LAYOUT.model_dump()}
    (d / "pano.mp4.stitch.json").write_text(json.dumps(stitch))
    return path


def _path(index) -> CameraPath:
    return CameraPath(
        keys=[
            CameraKey(pts=index.pts_of(3), yaw=-40.0, pitch=-5.0, fov=70.0),
            CameraKey(pts=index.pts_of(22), yaw=30.0, pitch=-10.0, fov=55.0),
        ],
        layout=layout_id(LAYOUT),
    )


def _decode(path):
    with av.open(str(path)) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def test_coarse_maps_match_full_maps():
    for view in (View(yaw=10, pitch=-8, fov=80), View(yaw=-50, pitch=-20, fov=45, width=640)):
        full = view_maps(LAYOUT, view)
        coarse = coarse_view_maps(LAYOUT, view, step=8)
        assert coarse[0].shape == full[0].shape
        assert np.abs(coarse[0] - full[0]).max() < 0.05
        assert np.abs(coarse[1] - full[1]).max() < 0.05
    panini = View(yaw=0, fov=150, width=320, height=120, projection="panini")
    assert np.array_equal(coarse_view_maps(LAYOUT, panini)[0], view_maps(LAYOUT, panini)[0])


def test_render_follows_the_path(pano_video, panorama, tmp_path):
    index = load_frame_index(pano_video)
    path = _path(index)
    dst = tmp_path / "rendered.mp4"
    seen = []
    # Markers at frames 6..17: the export covers the keyframes around them, 5..20.
    result = render_clip(
        pano_video, dst, index.pts_of(6), index.pts_of(17), path, SMALL, progress=seen.append
    )
    assert (result.frames, result.width, result.height) == (15, 320, 180)
    assert result.pts_in == index.pts_of(5) and result.maps == "coarse"
    assert result.audio == "copied" and result.fits is True and seen[-1] == 1.0
    frames = _decode(dst)
    assert len(frames) == 15 and frames[0].shape == (180, 320, 3)
    curve = PathCurve(path)
    for k in (0, 7, 14):
        yaw, pitch, fov = curve.at(index.pts_of(5 + k))
        view = clamp_view(LAYOUT, View(yaw=yaw, pitch=pitch, fov=fov, width=320, height=180))
        want = render_view(LAYOUT, view, panorama).astype(np.float32)
        got = frames[k].astype(np.float32)
        assert np.abs(got - want)[8:-8, 8:-8].mean() < 8, k
    # The camera really moved: first and last frames differ.
    assert np.abs(frames[0].astype(float) - frames[-1].astype(float)).mean() > 20

    with av.open(str(dst)) as c:
        v, a = c.streams.video[0], c.streams.audio[0]
        assert v.codec_context.name == "h264"
        duration = float(v.duration * v.time_base) if v.duration else 1.5
        audio_s = sum(float(p.duration * a.time_base) for p in c.demux(a) if p.duration)
    assert abs(audio_s - duration) < 0.1

    steps = probe(dst).provenance
    assert steps[-1].op == "view" and steps[-1].pts_offset == index.pts_of(5)
    assert steps[-1].view["camera_path"]["keys"][1]["yaw"] == 30.0
    assert steps[-1].view["width"] == 320
    assert find_layout(dst) is None  # a normal video, no longer a panorama


def test_render_without_audio_and_a_path_of_another_stitch(pano_video, tmp_path):
    index = load_frame_index(pano_video)
    path = _path(index).model_copy(update={"layout": "000000000000"})
    settings = SMALL.model_copy(update={"audio": False})
    result = render_clip(
        pano_video, tmp_path / "a.mkv", index.pts_of(0), index.pts_of(4), path, settings
    )
    assert result.audio == "none" and result.fits is False and result.frames == 5
    with pytest.raises(ValueError, match="even"):
        render_clip(
            pano_video,
            tmp_path / "b.mp4",
            0,
            index.pts_of(4),
            path,
            SMALL.model_copy(update={"width": 321}),
        )


def test_clip_cli_renders_marked_clips(pano_video, tmp_path):
    from click.testing import CliRunner

    from openpitch.cli import main
    from openpitch.core.schema.annotations import Annotations, Event, VideoRef

    index = load_frame_index(pano_video)
    video = tmp_path / "pano.mp4"
    video.write_bytes(pano_video.read_bytes())
    stitch = pano_video.with_name("pano.mp4.stitch.json")
    (tmp_path / stitch.name).write_bytes(stitch.read_bytes())
    annotations = Annotations.open(
        tmp_path / "pano.mp4.annotations.jsonl",
        VideoRef(content_hash=index.content_hash, time_base=str(index.time_base)),
    )
    annotations.put(Event(pts_start=index.pts_of(0), pts_end=index.pts_of(9), title="Plain"))
    annotations.put(
        Event(
            pts_start=index.pts_of(10),
            pts_end=index.pts_of(20),
            title="Pan",
            camera_path=_path(index).model_copy(update={"layout": "000000000000"}),
        )
    )
    runner = CliRunner()
    out = tmp_path / "out"
    args = ["clip", str(video), "-d", str(out), "--size", "320x180"]
    res = runner.invoke(main, [*args, "--clip", "Plain", "--clip", "Pan", "-n"])
    assert res.exit_code == 0, res.output
    assert "copied" in res.output and "rendered through its camera path" in res.output
    res = runner.invoke(main, [*args, "--clip", "2"])
    assert res.exit_code == 0, res.output
    assert "another stitch" in res.output and "320x180" in res.output
    (rendered,) = out.iterdir()
    assert _decode(rendered)[0].shape[:2] == (180, 320)
    res = runner.invoke(main, [*args, "--clip", "Pan", "--no-render", "-f"])
    assert res.exit_code == 0, res.output
    assert _decode(rendered)[0].shape[1] == LAYOUT.width
    res = runner.invoke(main, ["clip", str(video), "0-1", "--clip", "Pan"])
    assert res.exit_code != 0 and "one of them" in res.output
    res = runner.invoke(main, ["clip", str(video), "--clip", "Nope"])
    assert res.exit_code != 0 and "no clip" in res.output


def test_export_clips_renders_clips_with_a_path(pano_video, tmp_path):
    from openpitch.core.stitch.render import RenderResult
    from openpitch.core.video.clip import ClipRequest, ClipResult, export_clips

    index = load_frame_index(pano_video)
    requests = [
        ClipRequest(tmp_path / "copy.mp4", index.pts_of(0), index.pts_of(9)),
        ClipRequest(tmp_path / "view.mp4", index.pts_of(0), index.pts_of(9), _path(index)),
    ]
    copied, rendered = export_clips(pano_video, requests, render_settings=SMALL)
    assert isinstance(copied, ClipResult) and isinstance(rendered, RenderResult)
    assert _decode(tmp_path / "copy.mp4")[0].shape[1] == LAYOUT.width
    assert _decode(tmp_path / "view.mp4")[0].shape[:2] == (180, 320)


@pytest.mark.gpu
def test_gpu_matches_cpu(pano_video, tmp_path):
    index = load_frame_index(pano_video)
    path = _path(index)
    cpu = render_clip(pano_video, tmp_path / "cpu.mp4", 0, index.pts_of(9), path, SMALL)
    gpu_settings = SMALL.model_copy(update={"maps": "torch"})
    gpu = render_clip(pano_video, tmp_path / "gpu.mp4", 0, index.pts_of(9), path, gpu_settings)
    assert gpu.maps == "torch" and gpu.frames == cpu.frames
    a, b = _decode(tmp_path / "cpu.mp4"), _decode(tmp_path / "gpu.mp4")
    for x, y in zip(a, b, strict=True):
        assert np.abs(x.astype(float) - y.astype(float))[4:-4, 4:-4].mean() < 3
