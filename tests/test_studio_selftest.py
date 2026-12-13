# SPDX-License-Identifier: GPL-3.0-or-later
"""Studio's self-test (the installer builds run it) passes from the source tree."""

import os

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("cv2")


def test_self_test_passes(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from openpitch.studio.selftest import run

    assert run(tmp_path, hwaccel=None) == 0
    log = (tmp_path / "selftest.log").read_text(encoding="utf-8")
    assert "virtual camera: 1280x720" in log and "self-test passed" in log
    assert (tmp_path / "selftest-panorama.mp4.stitch.json").is_file()
