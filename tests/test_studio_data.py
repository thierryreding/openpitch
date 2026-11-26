# SPDX-License-Identifier: GPL-3.0-or-later
"""Studio and files changed on disk, and moving files back (docs/decisions/0018)."""

import os
import time

import pytest

pytest.importorskip("PySide6")

from openpitch.core.data.compact import compact  # noqa: E402
from openpitch.core.schema.annotations import Annotations, Event, annotations_path  # noqa: E402


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _until(app, condition, timeout=30.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError("condition not met")
        app.processEvents()
        time.sleep(0.005)


def _settle(app, seconds=0.5):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)


def _open(app, path):
    from openpitch.studio.window import MainWindow

    w = MainWindow(hwaccel=None)
    w.show()
    w.open(path)
    _until(app, lambda: w.video is not None and w.annotations is not None)
    return w


@pytest.fixture
def window(app, videos, tmp_path):
    src = tmp_path / "footage" / "game.mp4"
    src.parent.mkdir()
    src.write_bytes(videos["regular"].read_bytes())
    w = _open(app, src)
    yield w
    w.close()


def _mark(window, a, b):
    window.seek(a)
    window.mark_in()
    window.seek(b)
    window.mark_out()


def test_own_writes_do_not_ask_to_reload(app, window):
    _mark(window, 10, 20)
    window.annotations.put_view(window.annotations.view() or _view())
    _settle(app)
    assert window.disk.reload_bar.isHidden()
    assert str(window.annotations.path) in window.disk.watcher.paths


def _view():
    from openpitch.core.schema.annotations import View

    return View(area=[(0, 0), (10, 0), (10, 10)])


def test_changes_by_others_offer_a_reload(app, window):
    _mark(window, 10, 20)
    path = window.annotations.path
    theirs = Annotations.load(path).put(Event(pts_start=0, pts_end=500, title="theirs"))
    _until(app, lambda: not window.disk.reload_bar.isHidden())
    assert "clips" in window.disk.reload_bar.label.text()
    assert window.clip_list.topLevelItemCount() == 1  # nothing changes by itself
    window.disk.reload_bar.button.click()
    assert window.disk.reload_bar.isHidden()
    assert window.clip_list.topLevelItemCount() == 2
    assert window.annotations.get(theirs.id) is not None


def test_a_compacted_file_is_reloaded_before_the_next_write(app, window):
    _mark(window, 10, 20)
    clip = window.annotations.events[0]
    window.annotations.put(clip.model_copy(update={"title": "moved"}))
    path = window.annotations.path
    result = compact(path)
    _until(app, lambda: not window.disk.reload_bar.isHidden())
    backup = result.backup.read_bytes()

    # The user marks another clip without reloading: it goes into the new file.
    _mark(window, 40, 50)
    assert result.backup.read_bytes() == backup
    again = Annotations.load(path)
    assert [e.title for e in again.events] == ["moved", None]
    assert window.clip_list.topLevelItemCount() == 2

    # Compacted again, replaced by a rename once more: still watched.
    window.disk.reload_bar.button.click()
    window.annotations.put(window.annotations.events[0].model_copy(update={"title": "again"}))
    _settle(app)
    assert window.disk.reload_bar.isHidden()
    assert compact(path, backup=False).changed
    _until(app, lambda: not window.disk.reload_bar.isHidden())


def test_a_changed_analysis_offers_a_reload(app, window):
    from test_data_status import analysis_file

    video = window.video.path
    path = analysis_file(video.with_name(video.name + ".analysis.jsonl"), video)
    window.loader.load(path)
    _until(app, lambda: window.overlay is not None)
    _settle(app)
    assert window.disk.reload_bar.isHidden()
    with path.open("a") as f:
        f.write('{"type":"frame","frame":3,"pts":3,"detections":[]}\n')
    _until(app, lambda: not window.disk.reload_bar.isHidden())
    assert "analysis" in window.disk.reload_bar.label.text()
    window.disk.reload_bar.button.click()
    _until(app, lambda: len(window.overlay.frames) == 4)


def test_studio_offers_to_move_files_back(app, videos, tmp_path):
    from test_data_status import read_only

    folder = tmp_path / "card"
    folder.mkdir()
    src = folder / "game.mp4"
    src.write_bytes(videos["regular"].read_bytes())
    with read_only(folder):
        w = _open(app, src)
        try:
            assert w.annotations.path.parent != folder
            assert w.disk.move_bar.isHidden()  # nowhere to move them
            _mark(w, 10, 20)
            data_copy = w.annotations.path
        finally:
            w.close()

    w = _open(app, src)
    try:
        assert w.annotations.path == data_copy
        assert not w.disk.move_bar.isHidden()
        assert not w.saved_label.isHidden()
        w.disk.move_bar.button.click()
        assert w.annotations.path == annotations_path(src)
        assert not data_copy.exists()
        assert w.disk.move_bar.isHidden() and w.saved_label.isHidden()
        assert w.clip_list.topLevelItemCount() == 1
        _mark(w, 40, 50)
        assert len(Annotations.load(annotations_path(src)).events) == 2
        _settle(app)
        assert w.disk.reload_bar.isHidden()
    finally:
        w.close()


def test_labels_changed_while_labeling_offer_a_reload(app, window):
    from openpitch.core.schema.labels import Labels

    window.toggle_labeling()
    labels = window.labeler.labels
    window.label_no_ball()
    _settle(app)
    assert window.disk.reload_bar.isHidden()
    Labels.load(labels.path).set_ball(80, window.index.pts_of(80), None)
    _until(app, lambda: not window.disk.reload_bar.isHidden())
    assert "labels" in window.disk.reload_bar.label.text()
    window.disk.reload_bar.button.click()
    assert 80 in window.labeler.labels.done_frames("ball")
    window.toggle_labeling()
