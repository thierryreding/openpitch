# SPDX-License-Identifier: GPL-3.0-or-later
"""The job API: worker process, progress, cancel, errors."""

import time

import pytest

from openpitch.core.jobs import Cancelled, CancelToken, Job, checked_progress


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
