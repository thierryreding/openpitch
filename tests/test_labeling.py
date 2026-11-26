# SPDX-License-Identifier: GPL-3.0-or-later
"""Ball labeling logic (Studio, without Qt)."""

from openpitch.core.schema.analysis import Detection
from openpitch.core.schema.annotations import VideoRef
from openpitch.core.schema.labels import Labels
from openpitch.studio.labeling import BallLabeler

VIDEO = VideoRef(content_hash="opfp1:" + "ab" * 32, time_base="1/30")


def _labeler(tmp_path):
    return BallLabeler(Labels.open(tmp_path / "x.labels.jsonl", VIDEO), height=2880, fps=59.94)


def test_click_snaps_to_a_candidate_and_remembers_its_size(tmp_path):
    lab = _labeler(tmp_path)
    assert lab.step == 30 and lab.size == 2880 * 0.004
    near = Detection(cls="ball", conf=0.06, bbox=(100, 100, 116, 116))
    person = Detection(cls="person", conf=0.9, bbox=(90, 90, 130, 200))
    label = lab.click(5, 5000, 112, 104, [person, near])
    assert label.bbox == (100, 100, 116, 116) and label.source == "verified"
    assert lab.size == 16
    # Far from any candidate: a box of the last size around the click.
    label = lab.click(6, 6000, 500, 500, [near])
    assert label.bbox == (492, 492, 508, 508) and label.source == "manual"
    assert lab.ball(6) == label and lab.done == 2


def test_no_ball_accept_and_clear(tmp_path):
    lab = _labeler(tmp_path)
    lab.no_ball(1, 1)
    assert lab.ball(1) is None and lab.is_done(1)
    chosen = Detection(cls="ball", conf=0.2, bbox=(10, 10, 20, 20), track_id=1)
    assert lab.accept(2, 2, chosen).source == "verified"
    lab.clear(2, 2)
    assert lab.ball(2) is None and not lab.is_done(2) and lab.done == 1
    # A new labeler on the same file starts from the labeled size.
    lab.click(3, 3, 50, 50, [])
    again = BallLabeler(Labels.load(lab.labels.path), height=2880, fps=30)
    assert again.size == lab.size and again.step == 15


def test_click_does_not_snap_to_an_interpolated_ball(tmp_path):
    lab = _labeler(tmp_path)
    filled = Detection(
        cls="ball", conf=0.2, bbox=(100, 100, 116, 116), track_id=1, interpolated=True
    )
    label = lab.click(5, 5000, 110, 106, [filled])
    assert label.source == "manual" and label.center == (110, 106)
    # Enter accepts the filled-in position itself: the verdict on that box.
    assert lab.accept(6, 6000, filled).bbox == filled.bbox
