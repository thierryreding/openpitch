# SPDX-License-Identifier: GPL-3.0-or-later
"""Taking the pitch area over from another recording of the same setup."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from openpitch.core.motion import apply, rotation_homography  # noqa: E402
from openpitch.core.sim.render import background  # noqa: E402
from test_motion_estimate import FOCAL, H, W, _write  # noqa: E402

AREA = [(20.0, 150.0), (460.0, 150.0), (470.0, 340.0), (10.0, 340.0)]


def _recordings(tmp_path, reaim):
    """Recording A (still) with a pitch area, and B: the same scene re-aimed by
    ``reaim`` (yaw, pitch, roll in degrees). Returns the paths and A -> B."""
    from openpitch.core.schema.annotations import View, open_for_video
    from openpitch.core.video import load_frame_index

    bg = background(W, H, seed=3)
    warp = rotation_homography(*reaim, FOCAL, (W / 2, H / 2))
    moved = cv2.warpPerspective(bg, warp, (W, H), borderMode=cv2.BORDER_CONSTANT)
    a, b = tmp_path / "first.mp4", tmp_path / "second.mp4"
    _write(a, [bg] * 12)
    _write(b, [moved] * 12)
    open_for_video(a, load_frame_index(a)).put_view(View(area=AREA))
    return a, b, warp


def test_area_follows_a_reaimed_camera(tmp_path):
    from openpitch.core.pitch.transfer import transfer_area

    a, b, warp = _recordings(tmp_path, (2.0, -1.0, 0.5))
    t = transfer_area(a, b, work_width=W)
    assert t.ok and t.inliers >= 60
    true = apply(warp, np.array(AREA))
    assert np.abs(np.array(t.area) - true).max() < 1.0


def test_another_scene_is_refused(tmp_path):
    from openpitch.core.pitch.transfer import transfer_area

    a, _, _ = _recordings(tmp_path, (0, 0, 0))
    # Another pitch: at most a weak match on the line layout, never trusted.
    other = tmp_path / "other.mp4"
    _write(other, [background(W, H, seed=9)] * 12)
    try:
        t = transfer_area(a, other, work_width=W)
    except ValueError as e:
        assert "do not match" in str(e)
    else:
        assert not t.ok and t.inliers < 60
    # Nothing in common at all: refused.
    flat = tmp_path / "flat.mp4"
    _write(flat, [np.full((H, W), 90, np.uint8)] * 12)
    with pytest.raises(ValueError, match="do not match"):
        transfer_area(a, flat, work_width=W)
    with pytest.raises(ValueError, match="no pitch area"):
        transfer_area(other, a, work_width=W)


def test_area_cli(tmp_path):
    from click.testing import CliRunner

    from openpitch.cli import main
    from openpitch.core.schema.annotations import Annotations, annotations_path

    a, b, warp = _recordings(tmp_path, (1.5, 0.5, 0.0))
    runner = CliRunner()
    result = runner.invoke(main, ["area", "show", str(b)])
    assert result.exit_code != 0 and "no pitch area" in result.output
    result = runner.invoke(main, ["area", "copy", str(a), str(b), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "background points" in result.output and not annotations_path(b).exists()
    result = runner.invoke(main, ["area", "copy", str(a), str(b)])
    assert result.exit_code == 0, result.output
    view = Annotations.load(annotations_path(b)).view()
    assert np.abs(np.array(view.area) - apply(warp, np.array(AREA))).max() < 1.0
    assert view.area_from is not None and view.area_from.path_hint == "first.mp4"
    assert view.area_from.inliers >= 60
    result = runner.invoke(main, ["area", "show", str(b)])
    assert result.exit_code == 0 and len(result.output.split()) == 4

    # A poor match is refused unless forced.
    import openpitch.core.pitch.transfer as transfer

    poor = transfer.AreaTransfer(
        area=AREA,
        h=list(np.eye(3).ravel()),
        inliers=25,
        share=0.05,
        error=3.0,
        source_frame=0,
        target_frame=0,
        ok=False,
    )
    real = transfer.transfer_area
    transfer.transfer_area = lambda *args, **kw: poor
    try:
        result = runner.invoke(main, ["area", "copy", str(a), str(b)])
        assert result.exit_code != 0 and "match poorly" in result.output
        result = runner.invoke(main, ["area", "copy", str(a), str(b), "--force"])
        assert result.exit_code == 0
        assert Annotations.load(annotations_path(b)).view().area_from.inliers == 25
    finally:
        transfer.transfer_area = real


def test_studio_takes_the_area_from_another_recording(tmp_path):
    import os
    import time

    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from openpitch.core.schema.annotations import Annotations
    from openpitch.studio.window import MainWindow

    app = QApplication.instance() or QApplication([])
    a, b, warp = _recordings(tmp_path, (-1.5, 0.8, 0.2))

    def until(condition, timeout=60.0):
        deadline = time.monotonic() + timeout
        while not condition():
            assert time.monotonic() < deadline, "condition not met"
            app.processEvents()
            time.sleep(0.005)

    w = MainWindow(hwaccel=None)
    w.show()
    try:
        w.open(b)
        until(lambda: w.video is not None and w.annotations is not None)
        assert w.take_area_action.isEnabled() and w.view.area is None
        job = w.take_area(a)
        until(lambda: w.job is None)
        assert job.outcome.kind == "done", job.outcome
        assert np.abs(np.array(w.view.area) - apply(warp, np.array(AREA))).max() < 1.0
        saved = Annotations.load(w.annotations.path).view()
        assert saved.area_from is not None and saved.area_from.path_hint == "first.mp4"
        assert "Pitch area taken from first.mp4" in w.statusBar().currentMessage()
    finally:
        w.close()
