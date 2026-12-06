# SPDX-License-Identifier: GPL-3.0-or-later
"""Files changed on disk while Studio has them open (docs/decisions/0018).

``openpitch data compact`` and ``data move-back`` replace or move the files of the
video Studio shows, and other programs append to them. Studio watches them
(``FileWatcher``) and, when one changed, offers to reload it in a bar in the status bar;
it does not reload by itself, so nothing on screen changes under the user's hands. Its
own appends do not count: the annotations and labels objects know their file's stamp as
of their last write (``openpitch.core.schema.userfile.AppendOnly``), and they reload
before they write into a file someone else changed, so a write never goes into a file
replaced under Studio, whether or not the user reloaded.

``DiskWatch`` also offers "Move back" when the open video's files are in the data
directory although its folder can be written (``openpitch.core.data.tidy``).

The main window's own code only calls ``DiskWatch.opened``, ``watch`` and
``analysis_loaded``; everything else lives here.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from PySide6.QtCore import QFileSystemWatcher, QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QMessageBox, QToolButton, QWidget

from openpitch.core.schema.userfile import Stamp, file_stamp

#: Changes closer together than this (ms) are one (an append is several events).
SETTLE_MS = 150


class FileWatcher(QObject):
    """Emits ``changed(path)`` when a watched file changes, is replaced by a rename, is
    removed or appears. Its folder is watched too: an editor or ``os.replace`` puts a
    new file in place, and Qt stops watching the old one."""

    changed = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._watcher = QFileSystemWatcher(self)
        self._watcher.fileChanged.connect(self._file_changed)
        self._watcher.directoryChanged.connect(self._dir_changed)
        self._stamps: dict[str, Stamp | None] = {}
        self._pending: set[str] = set()
        self._timer = QTimer(self, singleShot=True, interval=SETTLE_MS)
        self._timer.timeout.connect(self._flush)

    @property
    def paths(self) -> list[str]:
        return list(self._stamps)

    def watch(self, paths: Iterable[Path]) -> None:
        """Watch exactly ``paths`` (they need not exist)."""
        wanted = {str(p) for p in paths}
        old = self._watcher.files() + self._watcher.directories()
        if old:
            self._watcher.removePaths(old)
        self._stamps = {p: file_stamp(p) for p in wanted}
        self._pending &= wanted
        folders = {str(Path(p).parent) for p in wanted}
        existing = [p for p in wanted if Path(p).exists()]
        folders = [d for d in folders if Path(d).is_dir()]
        if existing or folders:
            self._watcher.addPaths(existing + folders)

    def _file_changed(self, path: str) -> None:
        if path not in self._stamps:
            return
        if Path(path).exists() and path not in self._watcher.files():
            self._watcher.addPath(path)  # replaced by a rename: watch the new file
        self._pending.add(path)
        self._timer.start()

    def _dir_changed(self, folder: str) -> None:
        for path, stamp in self._stamps.items():
            if str(Path(path).parent) == folder and file_stamp(path) != stamp:
                self._file_changed(path)

    def _flush(self) -> None:
        pending, self._pending = sorted(self._pending), set()
        for path in pending:
            self._stamps[path] = file_stamp(path)
            if Path(path).exists() and path not in self._watcher.files():
                self._watcher.addPath(path)
            self.changed.emit(path)


class OfferBar(QWidget):
    """A message with one button and a close button, for the status bar: it offers and
    never blocks."""

    accepted = Signal()

    def __init__(self, button: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel()
        self.label.setStyleSheet("color: #b35c00;")
        self.button = QToolButton()
        self.button.setText(button)
        self.button.clicked.connect(self.accepted)
        self.close_button = QToolButton()
        self.close_button.setText("×")
        self.close_button.setToolTip("Not now")
        self.close_button.clicked.connect(self.hide)
        for widget in (self.label, self.button, self.close_button):
            row.addWidget(widget)
        self.hide()

    def offer(self, text: str, tooltip: str = "") -> None:
        self.label.setText(text)
        self.setToolTip(tooltip)
        self.show()


class DiskWatch(QObject):
    """Watches the open video's annotations, labels (while labeling) and analysis, and
    offers to reload them or to move them back next to the video."""

    def __init__(self, window) -> None:
        super().__init__(window)
        self.w = window
        self.watcher = FileWatcher(self)
        self.watcher.changed.connect(self._changed)
        self.reload_bar = OfferBar("Reload")
        self.reload_bar.accepted.connect(self.reload)
        self.move_bar = OfferBar("Move back")
        self.move_bar.accepted.connect(self.move_back)
        window.statusBar().addPermanentWidget(self.reload_bar)
        window.statusBar().addPermanentWidget(self.move_bar)
        #: What changed on disk and was not reloaded yet: "clips", "labels", "analysis".
        self.stale: set[str] = set()
        self._analysis_stamp: Stamp | None = None

    # -- what is watched --------------------------------------------------------------

    def _labels(self):
        return self.w.labeler.labels if self.w.labeler is not None else None

    def watch(self) -> None:
        """Watch the files the window has open now."""
        paths = []
        if self.w.annotations is not None:
            paths.append(self.w.annotations.path)
        if self._labels() is not None:
            paths.append(self._labels().path)
        if self.w.overlay is not None and self.w.overlay_path is not None:
            paths.append(self.w.overlay_path)
        self.watcher.watch(paths)

    def opened(self) -> None:
        """A video was opened: watch its files, offer to move them back."""
        self.stale.clear()
        self.reload_bar.hide()
        self.watch()
        self.offer_move_back()

    def analysis_loaded(self, path: Path) -> None:
        self._analysis_stamp = file_stamp(path)
        self.stale.discard("analysis")
        if not self.stale:
            self.reload_bar.hide()
        self.watch()

    def _changed(self, path: str) -> None:
        w, p = self.w, Path(path)
        a, labels = w.annotations, self._labels()
        if a is not None and p == a.path and a.changed_on_disk():
            self.stale.add("clips")
        if labels is not None and p == labels.path and labels.changed_on_disk():
            self.stale.add("labels")
        analysis = w.overlay is not None and p == w.overlay_path
        if analysis and file_stamp(p) != self._analysis_stamp:
            self.stale.add("analysis")
        if self.stale:
            names = {"clips": "the clips", "labels": "the labels", "analysis": "the analysis"}
            what = " and ".join(names[s] for s in sorted(self.stale))
            self.reload_bar.offer(
                f"{what[0].upper()}{what[1:]} changed on disk",
                "Another program (for example openpitch data compact or move-back) changed"
                " the file. Reload shows what it holds now. Anything you change first is"
                " saved into the new file, after reloading it.",
            )

    # -- reloading ----------------------------------------------------------------------

    def reload(self) -> None:
        w, video = self.w, self.w.video
        self.reload_bar.hide()
        stale, self.stale = self.stale, set()
        if video is None:
            return
        errors = []
        if "clips" in stale and w.annotations is not None:
            errors += self._reopen_annotations()
        if "labels" in stale and w.labeler is not None:
            errors += self._reopen_labels()
            w._labels_changed()
        if "analysis" in stale and w.overlay_path is not None:
            if w.overlay_path.exists():
                w.loader.load(w.overlay_path)
            else:
                errors.append(f"{w.overlay_path.name} was deleted; the analysis on screen stays")
        self.watch()
        w._update_overlay()
        w._update_enabled()
        if errors:
            QMessageBox.warning(w, "Could not reload", "\n".join(errors))
        else:
            w.statusBar().showMessage("Reloaded from disk")

    def _reopen_annotations(self) -> list[str]:
        from openpitch.core.schema.analysis import DEFAULT_VIEW
        from openpitch.core.schema.annotations import (
            AnnotationsError,
            find_annotations,
            open_for_video,
        )

        w, video = self.w, self.w.video
        a = w.annotations
        try:
            where = find_annotations(video.index.content_hash or "", video.path)
            if a is not None and a.path.exists() and where == a.path:
                a.reload()
            else:  # moved: open it where it is now
                w.annotations = open_for_video(video.path, video.index)
        except (AnnotationsError, OSError) as exc:
            return [str(exc)]
        finally:
            view = w.annotations.view(DEFAULT_VIEW) if w.annotations is not None else None
            w._set_area(view.area if view is not None else None)
            w._refresh_clips()
            w._show_saved_location()
        return []

    def _reopen_labels(self) -> list[str]:
        from openpitch.core.schema.labels import LabelsError, find_labels, open_for_video

        w, video = self.w, self.w.video
        labels = w.labeler.labels
        try:
            where = find_labels(video.index.content_hash or "", video.path)
            if labels.path.exists() and where == labels.path:
                labels.reload()
            else:
                w.labeler.labels = open_for_video(video.path, video.index)
        except (LabelsError, OSError) as exc:
            return [str(exc)]
        finally:
            w._update_label_view()
        return []

    # -- moving back ----------------------------------------------------------------------

    def offer_move_back(self) -> None:
        from openpitch.core.data.tidy import movable_for

        video = self.w.video
        files = []
        if video is not None and video.index.content_hash:
            try:
                files = movable_for(video.path, video.index.content_hash)
            except (OSError, ValueError):
                files = []
        if not files:
            self.move_bar.hide()
            return
        self.move_bar.offer(
            f"{len(files)} file(s) of this video are in the data directory",
            "The video's folder could not be written when they were made, and can now:"
            " Move back puts them next to the video, where they travel with it.\n"
            + "\n".join(f.path for f in files),
        )

    def move_back(self) -> None:
        """File > Move files next to the video."""
        from openpitch.core.data.status import video_status
        from openpitch.core.data.tidy import move_back

        w, video = self.w, self.w.video
        if video is None or not video.index.content_hash:
            return
        self.move_bar.hide()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            results = move_back(video_status(video.path, video.index.content_hash))
        except OSError as exc:
            results = []
            QMessageBox.warning(w, "Could not move the files", str(exc))
        finally:
            QApplication.restoreOverrideCursor()
        moved = [m for m in results if m.action == "moved"]
        problems = [f"{Path(m.source).name}: {m.reason}" for m in results if m.action == "refused"]
        if moved:
            errors = self._reopen_annotations() if w.annotations is not None else []
            if w.labeler is not None:
                errors += self._reopen_labels()
            for m in moved:
                if w.overlay_path is not None and str(w.overlay_path) == m.source:
                    w.overlay_path = Path(m.target)
                    self._analysis_stamp = file_stamp(w.overlay_path)
            w._load_motion()
            w._load_whistles()
            self.stale.clear()
            self.reload_bar.hide()
            self.watch()
            w._update_overlay()
            w._update_enabled()
            problems += errors
        if problems:
            QMessageBox.warning(w, "Some files were not moved", "\n".join(problems))
        if not results:
            w.statusBar().showMessage("No files of this video in the data directory")
        else:
            w.statusBar().showMessage(f"Moved {len(moved)} file(s) next to {video.path.name}")
        self.offer_move_back()
