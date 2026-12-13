# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the coach build (docs/decisions/0033): PyInstaller folder, licences, zip.

    uv sync --extra studio --extra cv --group build
    uv run python packaging/build.py [--self-test]

Writes dist/OpenPitch/ (the program folder) and dist/OpenPitch-<version>-<platform>.zip.
--self-test runs the built Studio's self-test and the built ``openpitch probe`` on the
panorama it writes. The Windows installer is made from dist/OpenPitch/ by
packaging/windows/openpitch.iss (Inno Setup).
"""

import argparse
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from licenses import collect  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dist", type=Path, default=ROOT / "dist")
    parser.add_argument("--work", type=Path, default=ROOT / "build")
    parser.add_argument("--self-test", action="store_true", help="Test the build after.")
    args = parser.parse_args()

    from openpitch import __version__ as ver  # YYYY.0M.P (docs/decisions/0034)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--log-level",
            "WARN",
            "--distpath",
            str(args.dist),
            "--workpath",
            str(args.work),
            str(HERE / "openpitch.spec"),
        ],
        check=True,
    )
    folder = args.dist / "OpenPitch"
    shutil.copyfile(ROOT / "LICENSE", folder / "LICENSE.txt")
    names = collect(folder / "licenses")
    print(f"licences of {len(names)} distributions in {folder / 'licenses'}")

    if args.self_test:
        self_test(folder, args.work / "selftest")

    archive = args.dist / f"OpenPitch-{ver}-{_platform()}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(folder.rglob("*")):
            z.write(path, Path("OpenPitch") / path.relative_to(folder))
    print(f"wrote {archive} ({archive.stat().st_size / 1e6:.0f} MB)")
    (args.dist / "version.txt").write_text(ver + "\n", encoding="utf-8")
    return 0


def self_test(folder: Path, work: Path) -> None:
    """The built Studio's self-test, then ``openpitch probe`` on its panorama."""
    shutil.rmtree(work, ignore_errors=True)
    exe = ".exe" if sys.platform == "win32" else ""
    env = dict(os.environ)
    if sys.platform == "linux" and not (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")):
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    studio = subprocess.run(
        [str(folder / f"OpenPitch Studio{exe}"), "--self-test", str(work)],
        env=env,
        timeout=600,
    )
    log = work / "selftest.log"
    print(log.read_text(encoding="utf-8") if log.is_file() else "(no selftest.log)")
    if studio.returncode != 0:
        raise SystemExit(f"Studio self-test failed (exit {studio.returncode})")
    cli = folder / f"openpitch{exe}"
    subprocess.run([str(cli), "--version"], check=True, timeout=120)
    subprocess.run(
        [str(cli), "probe", str(work / "selftest-panorama.mp4")], check=True, timeout=120
    )


def _platform() -> str:
    machine = platform.machine().lower().replace("amd64", "x64").replace("x86_64", "x64")
    system = {"win32": "windows", "darwin": "macos"}.get(sys.platform, sys.platform)
    return f"{system}-{machine}"


if __name__ == "__main__":
    sys.exit(main())
