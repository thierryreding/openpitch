# 0033: Coach builds are made with PyInstaller

- Status: proposed
- Date: 2026-12-12

## Context
Coaches run Studio on Windows and Mac laptops without a Python setup (docs/PLANNING.md,
"Distribution"). Until now Studio ran only from a source checkout with uv. Panorama
recordings make this urgent: a coach can't watch a 5600 px wide panorama in a normal
player, and Studio's virtual camera is what makes it watchable.

docs/issues/17-installers.md left the tool open: PyInstaller, pyside6-deploy (Nuitka) or
Briefcase. What the build has to carry:
- Python 3.12, PySide6 (LGPL: dynamically linked), PyAV with its own ffmpeg, NumPy,
  pydantic, and OpenCV headless (the virtual camera and calibration use it);
- not the gpu extra: no torch, no Ultralytics. Detection runs on the author's machines,
  and coaches open its results (0029 data packs).

## Decision
- **PyInstaller, one-folder mode.** The build is a folder: `OpenPitch Studio.exe`
  beside the Python runtime and the packages' own libraries, unchanged. PySide6's Qt
  libraries stay separate DLLs, so they can be replaced (LGPL). One-file mode is not
  used: it unpacks itself to a temporary folder on every start.
- **The coach build** is Studio with the `studio` and `cv` extras. The `openpitch`
  command is included as a second executable, so the same install runs `recode`,
  `clip`, `upload`, `view` and so on from a terminal.
- **Windows first.** An Inno Setup installer wraps the folder: a Start menu entry,
  per-user install (no administrator rights), an uninstaller. A zip of the folder is
  built too, for laptops where installing is not allowed. macOS follows with an app
  bundle in a disk image, by the same build script.
- **Built in CI.** A GitHub Actions workflow builds on a Windows runner, for tags and on
  demand, and runs a smoke test there: the built Studio starts headless, opens a small
  generated video and its panorama view, and quits; the built `openpitch` runs
  `probe`. The build is an artifact of the run; tagged builds become release
  downloads.
- **Unsigned for now.** Windows SmartScreen warns about an unknown publisher; the
  install guide shows the "More info, Run anyway" step. Signing waits until the
  warnings are a real obstacle for coaches.
- **Licences.** The build includes the licences of everything bundled and a pointer to
  the source of this version. PyAV's ffmpeg includes GPL parts (x264), which fits
  GPL-3.0-or-later (0001).

## Relation to earlier records
- [0002](0002-package-dependency-direction.md): the build packs Studio and the CLI side
  by side; the dependency direction stays as is.
- [0029](0029-a-data-pack-for-sharing-games.md): coaches open data packs in the build;
  making the data stays on the author's machines.
- Closes docs/issues/17-installers.md (tooling, signing for now, CI).

## Consequences
- Coaches install Studio like any program and get updates as new downloads.
- The build is large (about 300-400 MB unpacked: Qt, ffmpeg, OpenCV, NumPy), most of
  it Qt.
- Packages that load modules by name (PyAV, PySide6 plugins) need hooks or hidden
  imports in the build spec; the smoke test is there to catch a missing one.
- Releases need a tag and a working CI run, and a person testing the build on a real
  laptop before coaches get it.
