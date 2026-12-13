# SPDX-License-Identifier: GPL-3.0-or-later
# PyInstaller spec of the coach build (docs/decisions/0033): one folder holding
# "OpenPitch Studio" (windowed) and "openpitch" (the command), sharing one runtime.
#
#   uv sync --extra studio --extra cv --group build
#   uv run pyinstaller --noconfirm packaging/openpitch.spec
#
# The result is dist/OpenPitch/. packaging/build.py runs this, adds the licences and
# zips the folder; packaging/windows/openpitch.iss makes the installer from it.

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules, copy_metadata

HERE = Path(SPECPATH)  # noqa: F821 (set by PyInstaller)
sys.path.insert(0, str(HERE))

# Commands and Studio import most of openpitch lazily (inside functions).
hidden = collect_submodules("openpitch", filter=lambda name: ".tests" not in name)
# The gpu extra and things nothing in the build uses; Qt modules Studio does not import.
excludes = [
    "torch",
    "torchvision",
    "ultralytics",
    "tkinter",
    "matplotlib",
    "IPython",
    "PIL",
    "pytest",
    "PySide6.QtNetwork",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtWebEngineCore",
    "PySide6.QtPdf",
]
datas = copy_metadata("openpitch")  # openpitch.__version__

icon = HERE / "openpitch.ico"
icon = str(icon) if icon.is_file() else None


def analysis(script):
    return Analysis(  # noqa: F821
        [str(HERE / script)],
        pathex=[str(HERE.parent / "src")],
        hiddenimports=hidden,
        datas=datas,
        excludes=excludes,
        noarchive=False,
    )


studio = analysis("studio.py")
cli = analysis("cli.py")

studio_exe = EXE(  # noqa: F821
    PYZ(studio.pure),  # noqa: F821
    studio.scripts,
    [],
    exclude_binaries=True,
    name="OpenPitch Studio",
    console=False,
    icon=icon,
    upx=False,
)
cli_exe = EXE(  # noqa: F821
    PYZ(cli.pure),  # noqa: F821
    cli.scripts,
    [],
    exclude_binaries=True,
    name="openpitch",
    console=True,
    icon=icon,
    upx=False,
)

COLLECT(  # noqa: F821
    studio_exe,
    studio.binaries,
    studio.datas,
    cli_exe,
    cli.binaries,
    cli.datas,
    name="OpenPitch",
    upx=False,
)
