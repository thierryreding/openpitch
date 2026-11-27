# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared camera profiles: without what identifies a camera, shipped, and found by the
recording's camera model and mode (docs/decisions/0022). No OpenCV needed."""

import json
import os
from pathlib import Path

import pytest
from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.camera.board import BoardSpec
from openpitch.core.camera.profile import (
    CameraInfo,
    CameraMode,
    CameraProfile,
    FieldOfView,
    Fit,
    Intrinsics,
    SourceRef,
    load_profile,
    save_profile,
)
from openpitch.core.camera.share import (
    SHIPPED,
    check,
    find_profile,
    share,
    shared_name,
    shipped_profiles,
)
from openpitch.core.video.dji import DjiHeader

FULL = ["########"] * 6


def _profile(model="none", fov="standard", stab=False, width=3840, height=2880, fx=1513.0,
             coverage=FULL, distortion=None) -> CameraProfile:  # fmt: skip
    k = Intrinsics(fx=fx, fy=fx, cx=width / 2 - 0.5, cy=height / 2 - 0.5)
    v = FieldOfView(horizontal=100.0, vertical=80.0, diagonal=110.0)
    d = distortion or [0.0] * (4 if model == "fisheye" else 5)
    f = Fit(distortion_model=model, rms_px=0.3, frame_rms_median_px=0.3, frame_rms_max_px=0.4,
            intrinsics=k, distortion=d, fov=v)  # fmt: skip
    return CameraProfile(
        camera=CameraInfo(model="DJI OsmoAction6", serial="9KRXP0000TEST", firmware="02.01.19"),
        mode=CameraMode(
            width=width, height=height, fps="60000/1001", fov_setting=fov, stabilization=stab
        ),  # fmt: skip
        intrinsics=k,
        distortion_model=model,
        distortion=d,
        rms_px=0.3,
        fov=v,
        fits=[f],
        frames_used=60,
        corners_used=4000,
        coverage=list(coverage),
        board=BoardSpec(
            dictionary="DICT_5X5_250",
            squares=(15, 9),
            square_px=160,
            marker_ratio=0.75,
            square_mm=21.25,
            image_px=(2560, 1600),
        ),  # fmt: skip
        source=SourceRef(content_hash="opfp1:abc", file_name="DJI_20261127002631_0007_D.MP4"),
        created_at="2026-11-26T23:31:50Z",
        tool="openpitch test",
    )


def test_share_drops_what_identifies_the_camera():
    profile = _profile(stab=True)
    assert "it identifies the camera" in " ".join(check(profile))
    shared, warnings = share(profile)
    assert shared.camera.serial is None and shared.source is None and shared.created_at is None
    assert shared.shared and "approximately" in shared.note
    assert shared.camera.model == "DJI OsmoAction6" and shared.camera.firmware == "02.01.19"
    assert warnings == []
    text = shared.model_dump_json()
    assert "9KRXP" not in text and "DJI_2026" not in text and "2026-11-26" not in text
    assert shared_name(shared) == "djiosmoaction6-3840x2880-standard-stab.camera.json"


def test_share_warns_below_the_bar():
    sparse = ["..####.."] * 6
    _, warnings = share(_profile(coverage=sparse))
    assert any("covered 24 of 48 cells" in w for w in warnings)


def test_profiles_from_before_still_load(tmp_path):
    path = tmp_path / "old.camera.json"
    save_profile(_profile(), path)
    data = json.loads(path.read_text())
    for key in ("shared", "note", "unfitted"):
        data.pop(key, None)
    path.write_text(json.dumps(data))
    assert load_profile(path).source.file_name.startswith("DJI_")


@pytest.mark.parametrize("path", sorted(SHIPPED.glob("*.camera.json")), ids=lambda p: p.name)
def test_shipped_profiles_meet_the_bar(path):
    profile = load_profile(path)
    assert profile.shared
    assert check(profile) == []
    assert path.name == shared_name(profile)


def test_shipped_folder_has_only_profiles_and_its_readme():
    names = {p.name for p in SHIPPED.iterdir() if p.name != "__pycache__"}
    assert "README.md" in names
    assert all(n == "README.md" or n.endswith(".camera.json") for n in names)
    assert len(shipped_profiles()) == len(names) - 1


@pytest.fixture
def dji(monkeypatch):
    """Recordings whose DJI metadata the test sets (by file name)."""
    from openpitch.core.video import dji as dji_module

    headers = {}
    monkeypatch.setattr(dji_module, "read_header", lambda path: headers.get(Path(path).name))
    return headers


def test_find_profile_by_model_and_mode(tmp_path, dji, monkeypatch):
    monkeypatch.setattr("openpitch.core.camera.share.SHIPPED", tmp_path / "shipped")
    (tmp_path / "shipped").mkdir()
    users = Path(os.environ["OPENPITCH_DATA_DIR"]) / "cameras"
    users.mkdir(parents=True)
    shipped, _ = share(_profile(fx=1515.0))
    save_profile(shipped, tmp_path / "shipped" / shared_name(shipped))
    save_profile(_profile(model="fisheye", fov="ultra_wide", stab=True, fx=1742.0),
                 users / "mine.camera.json")  # fmt: skip
    dji["std.mp4"] = DjiHeader(model="DJI OsmoAction6", fov="standard", stabilization=False)
    dji["uw.mp4"] = DjiHeader(model="DJI OsmoAction6", fov="ultra_wide", stabilization=True)
    dji["wide.mp4"] = DjiHeader(model="DJI OsmoAction6", fov="wide", stabilization=False)
    path, profile = find_profile("std.mp4", 1920, 1440)  # a proxy: same aspect ratio
    assert profile.intrinsics.fx == 1515.0 and path.parent.name == "shipped"
    assert find_profile("std.mp4", 3840, 2160) is None  # 16:9 is another crop
    assert find_profile("wide.mp4", 3840, 2880) is None
    assert find_profile("other.mp4", 3840, 2880) is None  # no metadata
    # The user's own profile comes first.
    save_profile(_profile(fx=1513.0), users / "std.camera.json")
    assert find_profile("std.mp4", 3840, 2880)[1].intrinsics.fx == 1513.0

    # Pitch calibration takes the lens; stitching only a rectilinear one.
    from openpitch.core.pitch.lens import FisheyeLens, PinholeLens, lens_for_video
    from openpitch.core.stitch.geometry import LensError, lens_for

    lens = lens_for_video("uw.mp4", 3840, 2880)
    assert isinstance(lens, FisheyeLens) and lens.source == "profile"
    assert lens.note == "mine.camera.json"
    lens = lens_for_video("std.mp4", 3840, 2880)
    assert isinstance(lens, PinholeLens) and lens.fx == 1513.0
    stitch_lens, warning = lens_for("std.mp4", 1920, 1440)
    assert stitch_lens.focal == pytest.approx(756.5) and warning is None
    assert stitch_lens.cx == pytest.approx(960)
    with pytest.raises(LensError, match="stitching needs a rectilinear"):
        lens_for("uw.mp4", 3840, 2880)


def test_cli_share(tmp_path):
    mine = tmp_path / "mine.camera.json"
    save_profile(_profile(stab=True, coverage=["..####.."] * 6), mine)
    out = tmp_path / "out"
    out.mkdir()
    runner = CliRunner()
    result = runner.invoke(main, ["camera", "share", str(mine), "-o", str(out)])
    assert result.exit_code == 0, result.output
    written = out / "djiosmoaction6-3840x2880-standard-stab.camera.json"
    assert f"written to {written}" in result.output
    assert "warning: the board covered 24 of 48 cells" in result.output
    assert "9KRXP" not in written.read_text()
    result = runner.invoke(main, ["camera", "share", str(mine), "-o", str(out)])
    assert result.exit_code == 1 and "--force" in result.output
