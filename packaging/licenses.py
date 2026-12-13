# SPDX-License-Identifier: GPL-3.0-or-later
"""The licences of everything the coach build bundles (docs/decisions/0033).

Walks the requirements of ``openpitch[studio,cv]`` as installed in the build
environment and copies each distribution's licence files, plus Python's own licence and
a note on where the source of this version is, into one folder of the build."""

import re
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement

#: The extras of the coach build.
EXTRAS = ("studio", "cv")
SOURCE = "https://github.com/thierryreding/openpitch"
#: PySide6 wheels carry modules the build leaves out (Studio uses QtCore, QtGui and
#: QtWidgets only; PyInstaller collects what is imported).
NOT_BUNDLED = {"pyside6-addons", "pyside6-pdf", "pyside6-webengine"}
#: Licence texts for distributions whose wheels carry none (packaging/licenses/).
TEXTS = {
    "pyside6": "LGPL-3.0.txt",
    "pyside6-essentials": "LGPL-3.0.txt",
    "shiboken6": "LGPL-3.0.txt",
}
HERE = Path(__file__).parent


def bundled(root: str = "openpitch", extras: tuple[str, ...] = EXTRAS) -> list[str]:
    """Names of the distributions installed for ``root[extras]``, root first."""
    seen: dict[str, metadata.Distribution] = {}
    todo: list[tuple[str, tuple[str, ...]]] = [(root, extras)]
    while todo:
        name, wanted = todo.pop()
        key = _key(name)
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue  # not for this platform, or optional and not installed
        first = key not in seen
        seen[key] = dist
        for text in dist.requires or []:
            req = Requirement(text)
            envs = [{"extra": e} for e in wanted] or [{"extra": ""}]
            if req.marker is not None and not any(req.marker.evaluate(env) for env in envs):
                continue
            if first or req.extras:
                todo.append((req.name, tuple(req.extras)))
    return [seen[k].metadata["Name"] for k in seen if k not in NOT_BUNDLED]


def collect(dest: Path) -> list[str]:
    """Copy the licences into ``dest``; returns the distribution names covered."""
    dest.mkdir(parents=True, exist_ok=True)
    names = bundled()
    lines = []
    for name in names:
        dist = metadata.distribution(name)
        files = _licence_files(dist)
        folder = dest / f"{_key(name)}-{dist.version}"
        if _key(name) in TEXTS:
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(HERE / "licenses" / TEXTS[_key(name)], folder / TEXTS[_key(name)])
        for f in files:
            target = folder / Path(f).name
            if target.exists():
                target = folder / "-".join(Path(f).parts[-2:])
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dist.locate_file(f), target)
        expression = dist.metadata.get("License-Expression") or dist.metadata.get("License")
        lines.append(f"{name} {dist.version}: {_short(expression) or 'see its folder'}")
    python = Path(sys.base_prefix) / "LICENSE.txt"
    if python.is_file():
        shutil.copyfile(python, dest / "python-LICENSE.txt")
        lines.append(f"Python {sys.version.split()[0]}: PSF-2.0 (python-LICENSE.txt)")
    lines.append("PyInstaller bootloader: GPL-2.0-or-later with the bootloader exception")
    (dest / "README.txt").write_text(_readme(lines), encoding="utf-8")
    return names


def _readme(lines: list[str]) -> str:
    return (
        "OpenPitch is free software under the GNU General Public License, version 3 or\n"
        "later (openpitch-*/LICENSE). The source of this version is at\n"
        f"{SOURCE} (revision {_revision()}).\n\n"
        "This build bundles the following software, each under its own licence (the\n"
        "folders here hold the licence texts). PySide6 and Qt (LGPL-3.0) are separate\n"
        "libraries in the program folder and can be replaced. PyAV's FFmpeg is built with\n"
        "GPL parts (x264).\n\n" + "\n".join(lines) + "\n"
    )


def _licence_files(dist: metadata.Distribution) -> list[str]:
    files = [str(f) for f in dist.files or []]
    named = [f for f in files if ".dist-info/licenses/" in f]
    if named:
        return named
    pattern = re.compile(r"(LICEN[CS]E|COPYING|NOTICE|AUTHORS)", re.IGNORECASE)
    return [f for f in files if ".dist-info/" in f and pattern.search(Path(f).name)]


def _short(text: str | None) -> str:
    if not text:
        return ""
    first = text.strip().splitlines()[0]
    return first if len(first) <= 80 else first[:77] + "..."


def _key(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _revision() -> str:
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--tags"],
            capture_output=True,
            text=True,
            check=True,
            cwd=HERE,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


if __name__ == "__main__":
    for n in collect(Path(sys.argv[1] if len(sys.argv) > 1 else "licenses")):
        print(n)
