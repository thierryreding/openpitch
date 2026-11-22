# SPDX-License-Identifier: GPL-3.0-or-later
"""Scores of a tracked analysis against the ground truth of a synthetic scene.

Tracking (players and referee, the people on the pitch): per frame, ground-truth boxes
and tracked boxes are matched greedily by IoU. From that:
- MOTA = 1 - (missed + false positives + id switches) / ground-truth boxes;
- IDF1: each ground-truth id paired with at most one track id (greedily by frames
  together), F1 of the boxes in those pairs;
- id switches: a person matched to another track id than the last time;
- fragmentations: a matched person losing their track and getting one again later;
- mostly tracked: the share of people matched in at least 80% of their frames.
Tracked boxes on spectators count as false positives and are also counted on their own.

Ball: the chosen ball (a ball with a track id) is correct if it is within
``tolerance`` ball sizes of the true ball. Precision is over chosen frames, recall over
frames where the ball is in the image, and selection recall over frames where the
detector reported the true ball (what selection could have found at best).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openpitch.core.schema.analysis import Analysis
from openpitch.core.sim.detect import Truth
from openpitch.core.track.bytetrack import greedy_match, iou_matrix


@dataclass(frozen=True)
class TrackingMetrics:
    gt: int
    matched: int
    missed: int
    false_positives: int
    id_switches: int
    fragmentations: int
    mota: float
    idf1: float
    mostly_tracked: float
    #: Tracked boxes on spectators (also in false_positives).
    on_spectators: int
    #: Distinct track ids of people in the output.
    tracks: int
    #: Distinct people in the ground truth.
    people: int


@dataclass(frozen=True)
class BallMetrics:
    frames: int
    visible: int
    detected: int
    chosen: int
    correct: int
    precision: float
    recall: float
    selection_recall: float
    #: Recall while the ball is in play (not dead and lying still).
    recall_in_play: float
    segments: int


def tracking_metrics(analysis: Analysis, truth: Truth, iou: float = 0.5) -> TrackingMetrics:
    last: dict[int, int] = {}  # person -> last matched track id
    was_matched: dict[int, bool] = {}
    pairs: dict[tuple[int, int], int] = {}
    frames_of: dict[int, int] = {}
    matched_of: dict[int, int] = {}
    gt = matched = missed = fp = switches = frags = on_spec = 0
    predicted = 0
    tracks: set[int] = set()
    for k, f in enumerate(truth.frames):
        frame = analysis.frames.get(int(f))
        dets = [] if frame is None else frame.detections
        out = [d for d in dets if d.cls != "ball" and d.track_id is not None]
        out_boxes = np.array([d.bbox for d in out], np.float64).reshape(-1, 4)
        out_ids = [int(d.track_id) for d in out]  # type: ignore[arg-type]
        tracks.update(out_ids)
        predicted += len(out)
        ids, boxes = truth.ids[k], truth.boxes[k]
        gt += len(ids)
        overlap = iou_matrix(boxes, out_boxes)
        # CLEAR MOT: a person keeps last frame's track while it still overlaps enough,
        # so that two overlapping people do not swap tracks back and forth in scoring.
        hits = []
        for r, person in enumerate(ids):
            track = last.get(int(person))
            if track is not None and track in out_ids:
                c = out_ids.index(track)
                if overlap[r, c] >= iou:
                    hits.append((r, c))
        kept_r = {r for r, _ in hits}
        kept_c = {c for _, c in hits}
        overlap[list(kept_r), :] = 0
        overlap[:, list(kept_c)] = 0
        hits += greedy_match(overlap, iou)
        hit_gt = {r for r, _ in hits}
        hit_out = {c for _, c in hits}
        for person in ids:
            frames_of[int(person)] = frames_of.get(int(person), 0) + 1
        for r, c in hits:
            person, track = int(ids[r]), out_ids[c]
            matched += 1
            matched_of[person] = matched_of.get(person, 0) + 1
            pairs[(person, track)] = pairs.get((person, track), 0) + 1
            if person in last and last[person] != track:
                switches += 1
            if person in was_matched and not was_matched[person]:
                frags += 1
            last[person] = track
            was_matched[person] = True
        for r, person in enumerate(ids):
            if r not in hit_gt:
                missed += 1
                if int(person) in was_matched:
                    was_matched[int(person)] = False
        rest = [c for c in range(len(out)) if c not in hit_out]
        fp += len(rest)
        if rest and len(truth.spectators[k]):
            spec_hits = greedy_match(iou_matrix(truth.spectators[k], out_boxes[rest]), iou)
            on_spec += len(spec_hits)

    used_p: set[int] = set()
    used_t: set[int] = set()
    idtp = 0
    for (person, track), n in sorted(pairs.items(), key=lambda kv: -kv[1]):
        if person not in used_p and track not in used_t:
            used_p.add(person)
            used_t.add(track)
            idtp += n
    idf1 = 2 * idtp / max(1, gt + predicted)
    people = len(frames_of)
    mostly = sum(1 for p, n in frames_of.items() if matched_of.get(p, 0) >= 0.8 * n)
    return TrackingMetrics(
        gt=gt,
        matched=matched,
        missed=missed,
        false_positives=fp,
        id_switches=switches,
        fragmentations=frags,
        mota=1 - (missed + fp + switches) / max(1, gt),
        idf1=idf1,
        mostly_tracked=mostly / max(1, people),
        on_spectators=on_spec,
        tracks=len(tracks),
        people=people,
    )


def ball_metrics(analysis: Analysis, truth: Truth, tolerance: float = 2.0) -> BallMetrics:
    from openpitch.core.sim.scene import DEAD

    chosen = correct = correct_play = correct_found = 0
    ids: set[int] = set()
    for k, f in enumerate(truth.frames):
        frame = analysis.frames.get(int(f))
        balls = (
            []
            if frame is None
            else [d for d in frame.detections if d.cls == "ball" and d.track_id is not None]
        )
        if not balls:
            continue
        chosen += 1
        ball = balls[0]
        ids.add(int(ball.track_id))  # type: ignore[arg-type]
        x1, y1, x2, y2 = ball.bbox
        u, v, size = truth.ball[k]
        near = np.hypot((x1 + x2) / 2 - u, (y1 + y2) / 2 - v) <= tolerance * max(size, 2.0)
        if truth.ball_visible[k] and near:
            correct += 1
            correct_play += int(truth.ball_state[k] != DEAD)
            correct_found += int(truth.ball_detected[k])
    visible = int(truth.ball_visible.sum())
    detected = int(truth.ball_detected.sum())
    return BallMetrics(
        frames=len(truth.frames),
        visible=visible,
        detected=detected,
        chosen=chosen,
        correct=correct,
        precision=correct / max(1, chosen),
        recall=correct / max(1, visible),
        selection_recall=correct_found / max(1, detected),
        recall_in_play=correct_play
        / max(1, int((truth.ball_visible & (truth.ball_state != DEAD)).sum())),
        segments=len(ids),
    )
