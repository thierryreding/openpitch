# SPDX-License-Identifier: GPL-3.0-or-later
"""Recently opened videos, the folder to start the open dialog in, and the layout
choices Studio remembers (``option``: whether the clip list is shown, ...).

Kept in ``studio-state.json`` next to the configuration file
(``openpitch.core.config.config_path``): state Studio remembers between runs, not
analysis settings. A missing or damaged file is an empty history, never an error.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

#: Videos kept in the list.
MAX_RECENT = 10


def state_path() -> Path:
    from openpitch.core.config import config_path

    return config_path().with_name("studio-state.json")


class Recent:
    """The recent videos, newest first, and the folder of the last one opened."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or state_path()
        self.files: list[str] = []
        self.last_dir: str | None = None
        self.options: dict = {}
        try:
            data = json.loads(self.path.read_text())
            files = data.get("recent", [])
            self.files = [f for f in files if isinstance(f, str)][:MAX_RECENT]
            last = data.get("last_dir")
            self.last_dir = last if isinstance(last, str) else None
            options = data.get("options", {})
            self.options = options if isinstance(options, dict) else {}
        except (OSError, ValueError, AttributeError):
            pass

    def add(self, video: str | os.PathLike[str]) -> None:
        """Put ``video`` first and remember its folder."""
        path = str(Path(video).resolve())
        self.files = [path, *(f for f in self.files if f != path)][:MAX_RECENT]
        self.last_dir = str(Path(path).parent)
        self._save()

    def clear(self) -> None:
        self.files = []
        self._save()

    def option(self, key: str, default):
        """A remembered layout choice, or ``default`` (also when of another type)."""
        value = self.options.get(key, default)
        return value if isinstance(value, type(default)) else default

    def set_option(self, key: str, value) -> None:
        self.options[key] = value
        self._save()

    def start_dir(self) -> str:
        """The folder of the last video opened if it still exists, else ""."""
        if self.last_dir and Path(self.last_dir).is_dir():
            return self.last_dir
        return ""

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(f".{self.path.name}.partial")
            data = {"recent": self.files, "last_dir": self.last_dir, "options": self.options}
            tmp.write_text(json.dumps(data))
            os.replace(tmp, self.path)
        except OSError:
            pass  # a history that cannot be saved is not worth an error
