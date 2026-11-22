# SPDX-License-Identifier: GPL-3.0-or-later
import os
import shutil
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.config import ConfigError, config_path, load_config
from openpitch.core.share import (
    Destination,
    UploadError,
    destinations,
    get_destination,
    has_lineage,
    upload,
)
from openpitch.core.video import build_frame_index, export_clip
from videogen import VideoSpec, make_video

FAKE = Path(__file__).with_name("fake_rclone.py")


@pytest.fixture
def fake_rclone(tmp_path):
    """An executable that runs fake_rclone.py, on every platform."""
    if sys.platform == "win32":
        launcher = tmp_path / "rclone.bat"
        launcher.write_text(f'@"{sys.executable}" "{FAKE}" %*\n')
    else:
        launcher = tmp_path / "rclone"
        launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
        launcher.chmod(0o755)
    return str(launcher)


@pytest.fixture
def files(tmp_path):
    """Two files in different directories."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    one, two = tmp_path / "a" / "one.bin", tmp_path / "b" / "two.bin"
    one.write_bytes(os.urandom(300_000))
    two.write_bytes(os.urandom(200_000))
    return [one, two]


def _config(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


# -- config -----------------------------------------------------------------------------


def test_config_file(tmp_path):
    assert config_path() == tmp_path / "config" / "config.toml"  # isolated by conftest
    assert load_config() == {}
    _config(config_path(), "[upload.x]\nremote = 'r:'\n")
    assert load_config() == {"upload": {"x": {"remote": "r:"}}}
    _config(config_path(), "[upload\n")
    with pytest.raises(ConfigError):
        load_config()


def test_destinations():
    config = {"upload": {"default": "b", "a": {"remote": "r:A"}, "b": {"remote": "r:B"}}}
    found, default = destinations(config)
    assert sorted(found) == ["a", "b"] and default == "b"
    assert get_destination(config).name == "b"
    assert get_destination(config, "a").remote == "r:A"
    assert get_destination({"upload": {"only": {"remote": "r:"}}}).name == "only"
    with pytest.raises(UploadError, match="choose one"):
        get_destination({"upload": {"a": {"remote": "r:"}, "b": {"remote": "r:"}}})
    with pytest.raises(UploadError, match="unknown destination"):
        get_destination(config, "c")
    with pytest.raises(UploadError, match="no upload destinations"):
        get_destination({})
    with pytest.raises(UploadError, match="not a configured destination"):
        destinations({"upload": {"default": "x", "a": {"remote": "r:"}}})
    with pytest.raises(UploadError, match=r"\[upload.a\].*remot"):
        destinations({"upload": {"a": {"remot": "r:"}}})  # typo: rejected, not ignored
    with pytest.raises(UploadError):
        destinations({"upload": {"a": {"remote": "r:", "backend": "ftp"}}})


def test_target_folder():
    d = Destination(name="d", remote="drive:Club/Videos")
    assert d.target() == "drive:Club/Videos"
    assert d.target("2026-11-08 - Cup") == "drive:Club/Videos/2026-11-08 - Cup"
    assert d.target("a\\b") == "drive:Club/Videos/a/b"
    assert Destination(name="d", remote="drive:").target("x/y") == "drive:x/y"
    for bad in ("../x", "/abs", "a/../b"):
        with pytest.raises(ValueError):
            d.target(bad)


# -- uploads (fake rclone) --------------------------------------------------------------


def test_upload_copies_skips_and_reports_progress(fake_rclone, files, tmp_path):
    dest = Destination(name="t", remote=str(tmp_path / "remote"), rclone=fake_rclone)
    seen = []
    result = upload(files, dest, "match", progress=seen.append)
    for f in files:
        assert (tmp_path / "remote" / "match" / f.name).read_bytes() == f.read_bytes()
    assert result.transferred_bytes == result.total_bytes == 500_000
    assert result.target == str(tmp_path / "remote") + "/match"
    assert seen[-1] == 1.0 and seen == sorted(seen)

    again = upload(files, dest, "match")  # unchanged: skipped
    assert again.transferred_bytes == 0


def test_upload_never_replaces_unless_asked(fake_rclone, files, tmp_path):
    dest = Destination(name="t", remote=str(tmp_path / "remote"), rclone=fake_rclone)
    upload(files, dest)
    files[1].write_bytes(b"changed")
    with pytest.raises(UploadError, match=r"two.bin: differs .*--replace"):
        upload(files, dest)
    assert (tmp_path / "remote" / "two.bin").stat().st_size == 200_000
    upload(files, dest, replace=True)
    assert (tmp_path / "remote" / "two.bin").read_bytes() == b"changed"


def test_dry_run_copies_nothing(fake_rclone, files, tmp_path):
    dest = Destination(name="t", remote=str(tmp_path / "remote"), rclone=fake_rclone)
    result = upload(files, dest, dry_run=True)
    assert result.dry_run and result.transferred_bytes == 0
    assert not (tmp_path / "remote").exists()


def test_upload_errors(fake_rclone, files, tmp_path, monkeypatch):
    dest = Destination(name="t", remote=str(tmp_path / "remote"), rclone=fake_rclone)
    with pytest.raises(UploadError, match="several files named"):
        upload([files[0], files[0]], dest)
    with pytest.raises(UploadError, match="no files"):
        upload([], dest)
    missing = Destination(name="t", remote="x:", rclone=str(tmp_path / "no-such-rclone"))
    with pytest.raises(UploadError, match="rclone.org"):
        upload(files, missing)
    monkeypatch.setenv("FAKE_RCLONE_FAIL", "1")
    with pytest.raises(UploadError, match="didn't find section"):
        upload(files, dest)


def test_cancel_stops_the_upload(fake_rclone, files, tmp_path):
    dest = Destination(name="t", remote=str(tmp_path / "remote"), rclone=fake_rclone)

    def cancel(fraction):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        upload(files, dest, progress=cancel)


@pytest.mark.skipif(shutil.which("rclone") is None, reason="rclone not installed")
def test_real_rclone(files, tmp_path):
    dest = Destination(name="t", remote=str(tmp_path / "remote"))
    result = upload(files, dest, "match")
    assert result.transferred_bytes == 500_000
    assert upload(files, dest, "match").transferred_bytes == 0
    files[0].write_bytes(b"changed")
    with pytest.raises(UploadError, match="one.bin: differs"):
        upload(files, dest, "match")


# -- lineage and CLI --------------------------------------------------------------------


def test_lineage_tells_derived_files_from_originals(tmp_path, files):
    original = make_video(tmp_path / "original.mp4", VideoSpec(frames=10))
    index = build_frame_index(original)
    clip = tmp_path / "clip.mp4"
    export_clip(original, clip, 0, index.end_pts, index=index)
    assert has_lineage(clip) is True
    assert has_lineage(original) is False
    assert has_lineage(files[0]) is None  # not a video


def test_cli(fake_rclone, files, tmp_path):
    runner = CliRunner()
    result = runner.invoke(main, ["upload", "--list"])
    assert result.exit_code == 0 and "no destinations configured" in result.output
    remote = tmp_path / "remote"
    _config(config_path(), f"[upload.club]\nremote = '{remote}'\nrclone = '{fake_rclone}'\n")
    result = runner.invoke(main, ["upload", "--list"])
    assert "club: rclone" in result.output

    args = ["upload", "--folder", "match", *map(str, files)]
    result = runner.invoke(main, args, input="n\n")  # declined
    assert result.exit_code == 1 and not remote.exists()
    result = runner.invoke(main, [*args, "-y"])
    assert result.exit_code == 0, result.output
    assert "uploaded 500.0 KB" in result.output
    assert (remote / "match" / "one.bin").exists()
    result = runner.invoke(main, [*args, "-y", "--to", "nope"])
    assert result.exit_code == 1 and "unknown destination" in result.output
    result = runner.invoke(main, ["upload"])
    assert result.exit_code == 2
