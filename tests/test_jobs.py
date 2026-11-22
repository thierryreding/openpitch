# SPDX-License-Identifier: GPL-3.0-or-later
"""The job API: worker process, progress, cancel, errors; and batch clip export."""

import time

import av
import pytest

from openpitch.core.jobs import Cancelled, CancelToken, Job, checked_progress
from openpitch.core.video import load_frame_index
from openpitch.core.video.clip import ClipRequest, export_clips, unique_outputs


def count(n, *, progress, cancel):
    for i in range(n):
        progress((i + 1) / n)
    return n * 2


def wait_for_cancel(*, progress, cancel):
    progress(0.0)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        cancel.check()
        time.sleep(0.01)
    return "not cancelled"


def fail(*, progress, cancel):
    raise ValueError("bad input")


def test_job_reports_progress_and_result():
    job = Job(count, 5).start()
    outcome = job.wait(timeout=60)
    assert outcome is not None and outcome.kind == "done" and outcome.value == 10
    assert job.finished and job.poll() == []


def test_job_cancel():
    job = Job(wait_for_cancel).start()
    updates = job.poll(timeout=30)  # the first progress report: the job is running
    assert updates and updates[0].kind == "progress"
    job.cancel()
    outcome = job.wait(timeout=30)
    assert outcome is not None and outcome.kind == "cancelled"


def test_job_error_carries_the_message():
    outcome = Job(fail).start().wait(timeout=60)
    assert outcome is not None and outcome.kind == "error"
    assert "ValueError: bad input" in outcome.value


def test_checked_progress():
    seen = []
    token = CancelToken()
    report = checked_progress(seen.append, token)
    report(0.5)
    token.cancel()
    with pytest.raises(Cancelled):
        report(0.6)
    assert seen == [0.5]


def test_unique_outputs(videos, tmp_path):
    src = videos["regular"]
    index = load_frame_index(src)
    p0 = index.pts_of(0)
    (tmp_path / f"{src.stem}_000000-000001.mp4").touch()
    names = unique_outputs(
        src,
        index,
        [(p0, index.pts_of(30)), (p0, index.pts_of(31)), (p0, index.pts_of(60))],
        tmp_path,
    )
    assert [n.name for n in names] == [
        f"{src.stem}_000000-000001_2.mp4",
        f"{src.stem}_000000-000001_3.mp4",
        f"{src.stem}_000000-000002.mp4",
    ]


def test_export_clips_in_a_job(videos, tmp_path):
    src = videos["regular"]  # keyframes every 30 frames
    index = load_frame_index(src)
    clips = [
        ClipRequest(tmp_path / "a.mp4", index.pts_of(5), index.pts_of(20)),
        ClipRequest(tmp_path / "b.mkv", index.pts_of(35), index.pts_of(70)),
    ]
    seen = []
    direct = export_clips(src, clips, progress=seen.append)
    assert [len(r.model_dump()) > 0 for r in direct] == [True, True]
    assert seen[0] == 0.0 and seen[-1] == 1.0 and seen == sorted(seen)
    for clip in clips:
        clip.dst.unlink()

    outcome = Job(export_clips, src, clips).start().wait(timeout=120)
    assert outcome is not None and outcome.kind == "done", outcome
    frames = []
    for clip in clips:
        with av.open(str(clip.dst)) as container:
            frames.append(sum(1 for _ in container.decode(video=0)))
    assert frames == [30, 60]  # [0, 30) and [30, 90): snapped outward to keyframes


def test_export_clips_cancelled_leaves_no_partial_file(videos, tmp_path):
    src = videos["regular"]
    index = load_frame_index(src)
    out = tmp_path / "out"
    out.mkdir()
    token = CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        export_clips(
            src, [ClipRequest(out / "a.mp4", index.pts_of(0), index.pts_of(10))], cancel=token
        )
    assert list(out.iterdir()) == []
