# SPDX-License-Identifier: GPL-3.0-or-later
"""The camera motion estimator and the motion stage, on synthetic swaying footage."""

from pathlib import Path

import av
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from openpitch.core.motion import apply, rotation_homography  # noqa: E402
from openpitch.core.motion.estimate import Estimator, people_mask  # noqa: E402
from openpitch.core.sim import SwaySpec  # noqa: E402
from openpitch.core.sim.render import background, people  # noqa: E402

W, H = 480, 360
FOCAL = 0.4 * W


def _frames(n, sway, seed=1):
    """Swayed pictures (grayscale) with moving people, and each frame's homography from
    the reference picture to it."""
    bg = background(W, H, seed=seed)
    rng = np.random.default_rng(0)
    blobs = np.column_stack([rng.uniform(0, W - 20, 12), rng.uniform(0.35 * H, H - 50, 12)])
    out = []
    for k, a in enumerate(sway.angles(np.arange(n) / 15)):
        warp = rotation_homography(*a, FOCAL, (W / 2, H / 2))
        img = cv2.warpPerspective(bg, warp, (W, H), borderMode=cv2.BORDER_CONSTANT)
        boxes = np.column_stack([blobs + (2 * k, 0), blobs + (2 * k + 8, 25)])
        out.append((warp, people(img, boxes, seed=k), boxes))
    return out


GRID = np.array(
    [(x, y) for x in np.linspace(30, W - 30, 6) for y in np.linspace(0.4 * H, H - 30, 4)]
)


@pytest.mark.parametrize("method", ["orb", "sift"])
def test_estimator_recovers_sway(method):
    frames = _frames(30, SwaySpec(yaw=1.0, pitch=0.6, roll=0.3, knock_at=1.2))
    est = Estimator(method)
    _, ref, boxes = frames[0]
    est.set_reference(ref, people_mask((H, W), boxes))
    errors = []
    for warp, img, boxes in frames:
        found = est.estimate(img, people_mask((H, W), boxes))
        assert found is not None and found.inliers >= 20
        # frame -> reference must undo the reference -> frame warp (relative to frame 0).
        true = np.linalg.inv(warp) @ frames[0][0]
        errors.append(np.abs(apply(found.h, GRID) - apply(true, GRID)).max())
    assert np.median(errors) < 0.5 and max(errors) < 2.0


def test_estimator_gives_up_on_another_scene():
    est = Estimator("orb")
    est.set_reference(background(W, H, seed=1))
    assert est.estimate(np.full((H, W), 90, np.uint8)) is None


def _write(path, pictures, fps=15):
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=fps)
        s.width, s.height, s.pix_fmt = W, H, "yuv420p"
        s.options = {"crf": "12", "g": "15"}
        for img in pictures:
            frame = av.VideoFrame.from_ndarray(np.repeat(img[..., None], 3, 2), format="rgb24")
            for p in s.encode(frame):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


def test_motion_stage_on_a_video(tmp_path):
    from click.testing import CliRunner

    from openpitch.cli import main
    from openpitch.core.motion.run import motion_video
    from openpitch.core.schema.motion import MotionTrack, Reference, iter_records

    frames = _frames(40, SwaySpec(yaw=1.0, pitch=0.6, roll=0.3))
    # A cut to another scene after frame 30: the reference is lost for good.
    other = background(W, H, seed=7)[::-1, ::-1].copy()
    pictures = [img for _, img, _ in frames[:30]] + [other] * 10
    video = tmp_path / "v.mp4"
    _write(video, pictures)
    result = motion_video(video, stride=1, work_width=W)
    assert result.frames == 40 and result.references == 2 and result.moved > 20
    track = MotionTrack.load(result.output)
    errors = []
    for k in range(30):
        true = np.linalg.inv(frames[k][0]) @ frames[0][0]
        errors.append(np.abs(apply(track.at(k), GRID) - apply(true, GRID)).max())
    assert np.median(errors) < 1.0  # through H.264 at crf 12
    refs = [r for r in iter_records(result.output) if isinstance(r, Reference)]
    assert [r.frame for r in refs] == [0, 30] and refs[1].to_previous is None
    assert not track.linked(35) and track.linked(10)

    # Interrupted after 20 frames: the run continues.
    out = Path(result.output)
    lines = out.read_text().splitlines()
    cut = [i for i, line in enumerate(lines) if '"frame":20,' in line][0]
    out.write_text("\n".join(lines[:cut]) + "\n")
    again = motion_video(video, stride=1, work_width=W)
    assert again.resumed and again.frames == 20
    assert np.allclose(MotionTrack.load(again.output).at(25), track.at(25), atol=1e-3)

    cli = CliRunner().invoke(main, ["motion", str(video), "--stride", "1", "--width", str(W)])
    assert cli.exit_code == 0, cli.output
    assert "0 frames (continued)" in cli.output
