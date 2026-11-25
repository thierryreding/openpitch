# SPDX-License-Identifier: GPL-3.0-or-later
"""Analysis > Suggest playing time from whistles: which recordings of the match to use.

The list comes from ``openpitch.core.video.footage.match_files``: the files of the open
video's camera in its folder, a joined file in place of its parts, sorted by start. The
open video and the others of the same day are ticked; the user unticks what does not
belong (warm-up clips, another match).
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QLabel,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from openpitch.core.video.footage import MatchFile
from openpitch.studio.timeline import format_time


def _start(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    return _dt.datetime.fromtimestamp(seconds).strftime("%Y-%m-%d %H:%M:%S")


class MatchFilesDialog(QDialog):
    def __init__(self, files: list[MatchFile], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Suggest playing time from whistles")
        self.files = files
        layout = QVBoxLayout(self)
        intro = QLabel(
            "The referee's whistles are looked for in every ticked recording, and the"
            " playing time is suggested over all of them together. Tick every file of the"
            " match (both halves), untick warm-up clips and other matches."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.list = QTreeWidget()
        self.list.setRootIsDecorated(False)
        self.list.setHeaderLabels(["File", "Start", "Length", ""])
        self.list.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for f in files:
            notes = []
            if f.current:
                notes.append("open")
            if f.parts:
                notes.append(f"joined from {f.parts} files")
            if not f.same_day:
                notes.append("another day")
            length = format_time(f.duration, millis=False) if f.duration else "?"
            item = QTreeWidgetItem([Path(f.path).name, _start(f.start), length, ", ".join(notes)])
            item.setToolTip(0, f.path)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(0, Qt.CheckState.Checked if f.same_day else Qt.CheckState.Unchecked)
            self.list.addTopLevelItem(item)
        layout.addWidget(self.list, 1)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Find whistles")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.resize(720, 360)

    def checked_paths(self) -> list[Path]:
        """The ticked files, in start order."""
        return [
            Path(f.path)
            for i, f in enumerate(self.files)
            if self.list.topLevelItem(i).checkState(0) == Qt.CheckState.Checked
        ]

    def set_checked(self, path: Path, checked: bool) -> None:
        for i, f in enumerate(self.files):
            if Path(f.path) == Path(path):
                state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
                self.list.topLevelItem(i).setCheckState(0, state)
