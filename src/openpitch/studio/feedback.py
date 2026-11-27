# SPDX-License-Identifier: GPL-3.0-or-later
"""Saying what Studio waits for, and why an action is unavailable.

- ``set_available(action, reason)``: an action is enabled when ``reason`` is None;
  otherwise it is greyed out, and its tooltip says what it does and then why it is
  unavailable now. What it does is the tooltip the action had the first time.
- ``WaitLabel``: a status bar label naming everything Studio is waiting for at the
  moment (an analysis loading, the teams being sorted). Work that runs as a job has its
  own progress bar; this is for what runs on a thread of Studio's own.
"""

from __future__ import annotations

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QLabel, QWidget

_ABOUT = "openpitch_about"


def set_available(action: QAction, reason: str | None) -> None:
    """Enable ``action``, or grey it out with ``reason`` in its tooltip."""
    about = action.property(_ABOUT)
    if about is None:
        about = action.toolTip()
        # Qt makes up a tooltip from the text when none is set: not worth repeating.
        if about == action.text().replace("&", "").rstrip("…"):
            about = ""
        action.setProperty(_ABOUT, about)
    action.setEnabled(reason is None)
    if reason is None:
        action.setToolTip(about or action.text().replace("&", ""))
    else:
        action.setToolTip(f"{about}\n\n{reason}" if about else reason)


def first_reason(*checks: tuple[bool, str]) -> str | None:
    """The reason of the first check that holds (is a reason not to), or None."""
    for blocked, reason in checks:
        if blocked:
            return reason
    return None


class WaitLabel(QLabel):
    """What Studio waits for now, by key; hidden when nothing."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._waits: dict[str, str] = {}
        self.hide()

    def begin(self, key: str, text: str) -> None:
        self._waits[key] = text
        self._show()

    def end(self, key: str) -> None:
        self._waits.pop(key, None)
        self._show()

    def waiting(self, key: str) -> str | None:
        return self._waits.get(key)

    def _show(self) -> None:
        self.setText("; ".join(self._waits.values()))
        self.setVisible(bool(self._waits))
