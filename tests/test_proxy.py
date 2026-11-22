# SPDX-License-Identifier: GPL-3.0-or-later
"""Preview proxies: discovery, timeline checks, frame mapping, making one."""

import shutil

import numpy as np
from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.video import load_frame_index
from openpitch.core.video.proxy import (
    Proxy,
    camera_original,
    camera_proxy,
    check_proxy,
    find_proxy,
    make_proxy,
    proxy_cache_path,
)
from videogen import VideoSpec, make_video


def test_lrf_maps_by_time(tmp_path):
    # Like the Osmo: 60 fps original, 30 fps LRF over the same time span.
    original = make_video(tmp_path / "DJI_0001_D.MP4", VideoSpec(fps=60, frames=120, gop=60))
    lrf = make_video(tmp_path / "x.mp4", VideoSpec(fps=30, frames=60, gop=30))
    lrf = lrf.rename(tmp_path / "DJI_0001_D.LRF")
    assert camera_proxy(original) == lrf
    index = load_frame_index(original)
    proxy = find_proxy(original, index)
    assert proxy is not None and proxy.kind == "camera" and proxy.path == lrf
    assert [proxy.to_proxy(f) for f in (0, 1, 2, 3, 59, 60, 119)] == [0, 0, 1, 1, 29, 30, 59]
    assert [proxy.to_original(f) for f in (0, 1, 30, 59)] == [0, 2, 60, 118]
    assert camera_original(lrf) == original
    assert camera_original(original) is None


def test_lone_lrf_is_its_own_original(tmp_path):
    lrf = make_video(tmp_path / "x.mp4", VideoSpec(frames=10)).rename(tmp_path / "a.LRF")
    assert camera_original(lrf) is None


def test_proxy_with_another_duration_is_not_used(tmp_path):
    original = make_video(tmp_path / "a.MP4", VideoSpec(frames=90))
    make_video(tmp_path / "a.mp4.tmp", VideoSpec(frames=60)).rename(tmp_path / "a.LRF")
    index = load_frame_index(original)
    reason = check_proxy(index, load_frame_index(tmp_path / "a.LRF"))
    assert reason is not None and "duration" in reason
    assert find_proxy(original, index) is None


def test_no_camera_proxy_for_other_files(tmp_path):
    video = make_video(tmp_path / "a.mkv", VideoSpec(frames=10))
    (tmp_path / "a.LRF").touch()
    assert camera_proxy(video) is None


def test_make_proxy_goes_to_the_cache_and_wins(videos, tmp_path):
    src = tmp_path / "game.MP4"
    shutil.copy(videos["regular"], src)
    index = load_frame_index(src)
    path = make_proxy(src, encoder="software")
    assert path == proxy_cache_path(index.content_hash)
    proxy = find_proxy(src, index)
    assert isinstance(proxy, Proxy) and proxy.kind == "made"
    assert len(proxy.index) == len(index)
    assert all(proxy.to_proxy(f) == f for f in range(len(index)))
    # Keyframes at most 0.5 s (15 frames) apart.
    keys = list(proxy.index.keyframes)
    assert keys[0] == 0 and int(np.diff(keys).max()) <= 15


def test_proxy_cli(videos, tmp_path):
    src = tmp_path / "game.mp4"
    shutil.copy(videos["regular"], src)
    runner = CliRunner()
    result = runner.invoke(main, ["proxy", "--encoder", "software", str(src)])
    assert result.exit_code == 0, result.output
    assert proxy_cache_path(load_frame_index(src).content_hash).is_file()
    again = runner.invoke(main, ["proxy", str(src)])
    assert again.exit_code == 0 and "has a proxy (made)" in again.output
