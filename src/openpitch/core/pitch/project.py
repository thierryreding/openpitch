# SPDX-License-Identifier: GPL-3.0-or-later
"""Pitch positions of detections, derived on load and never stored (docs/decisions/0003,
0019; docs/design/calibration.md, "Positions").

A detection's ground point is its ``foot`` when the detector gave one, else the bottom
centre of its box. For the ball that is the bottom of its box, which is only where it is
when it rolls: in the air it lies further away, so ball positions are marked
approximate. The ground point is first mapped to the reference picture through the
motion file (sway, a knock), then through the view's calibration onto the pitch.

Also: the calibration of a video (``load_view``), saving one (``save_calibration``),
and mapping a point clicked on a later frame to the reference (``to_reference``).
"""

from __future__ import annotations

import csv
import io
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

import numpy as np

from openpitch.core.pitch.calibration import (
    CalibrationError,
    CalibrationPoint,
    Camera,
    PitchCalibration,
    calibrate,
)
from openpitch.core.pitch.lens import CylinderLens, FisheyeLens, PinholeLens
from openpitch.core.pitch.model import PitchDims, outside_distance

#: Positions further than this (meters) outside the pitch rectangle are flagged.
DEFAULT_MARGIN = 3.0


@dataclass(frozen=True)
class Position:
    """One detection on the pitch."""

    frame: int
    pts: int
    track_id: int | None
    cls: str
    team: int | None
    #: Meters (NaN: the ground point's ray misses the ground).
    x: float
    y: float
    #: The ball: its box's bottom, which is on the ground only when it rolls.
    approximate: bool
    #: Further than the margin outside the pitch rectangle.
    outside: bool
    #: Filled in between detections (the chosen ball across a gap).
    interpolated: bool = False
    #: player, goalkeeper, substitute, referee, other, from the team assignment (None:
    #: unknown).
    role: str | None = None
    #: Meters per pixel at the ground point: the Jacobian of pixels to the pitch,
    #: ``(dx/du, dx/dv, dy/du, dy/dv)``, and the box's height (px). Only filled when
    #: asked for (``positions(..., jacobian=True)``), for smoothing (``smooth``).
    jacobian: tuple[float, float, float, float] | None = None
    box_height: float | None = None

    @property
    def valid(self) -> bool:
        return not (np.isnan(self.x) or np.isnan(self.y))


def ground_points(boxes: np.ndarray, feet: list | None = None) -> np.ndarray:
    """Ground points ``(N, 2)``: the given foot points, else the bottom centres."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    out = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
    if feet is not None:
        for i, foot in enumerate(feet):
            if foot is not None:
                out[i] = foot
    return out


def _apply(h: np.ndarray | None, points: np.ndarray) -> np.ndarray:
    if h is None or len(points) == 0:
        return points
    from openpitch.core.motion import apply

    return apply(h, points)


class Projector:
    """Pixels of a frame to pitch meters: through the motion (frame to the reference
    picture) and the calibration."""

    def __init__(
        self,
        calibration: PitchCalibration,
        dims: PitchDims | None = None,
        motion=None,
        margin: float = DEFAULT_MARGIN,
        field=None,
    ) -> None:
        """``dims``: the reference pitch the camera is calibrated on. ``field``: the
        pitch played on, when it is a field placed on it (``openpitch.core.pitch.field.
        PitchField``, docs/decisions/0024): positions and ``dims`` are then the
        field's."""
        self.calibration = calibration
        self.camera: Camera = calibration.camera()
        self.dims = dims or PitchDims()
        self.field = field if field is not None and field.ready else None
        if self.field is not None:
            from openpitch.core.pitch.field import FieldCamera

            self.camera = FieldCamera(self.camera, self.field)  # type: ignore[assignment]
            self.dims = self.field.dims
        #: ``openpitch.core.schema.motion.MotionTrack`` or None (a still camera).
        self.motion = motion
        self.margin = margin

    def to_pitch(self, points: np.ndarray, frame: int | None = None) -> np.ndarray:
        """Pitch meters ``(N, 2)`` of pixels ``(N, 2)`` of ``frame`` (None: of the
        reference picture); NaN where the ray misses the ground."""
        p = np.asarray(points, np.float64).reshape(-1, 2)
        if frame is not None and self.motion is not None:
            p = _apply(self.motion.at(frame), p)
        return self.camera.to_pitch(p)[0]

    def jacobian(self, pixels: np.ndarray) -> np.ndarray:
        """Meters per pixel ``(N, 2, 2)`` at pixels ``(N, 2)`` of the reference picture:
        the derivative of the pitch position by the pixel (rows x, y; columns u, v), by
        central differences over a pixel. NaN where a ray misses the ground."""
        p = np.asarray(pixels, np.float64).reshape(-1, 2)
        n = len(p)
        du = np.array([0.5, 0.0])
        dv = np.array([0.0, 0.5])
        xy = self.camera.to_pitch(np.concatenate([p + du, p - du, p + dv, p - dv]))[0]
        out = np.empty((n, 2, 2))
        out[:, :, 0] = xy[:n] - xy[n : 2 * n]
        out[:, :, 1] = xy[2 * n : 3 * n] - xy[3 * n :]
        return out

    def frame(self, record, jacobian: bool = False) -> list[Position]:
        """The positions of an analysis ``Frame`` record's detections."""
        h = self.motion.at(record.frame) if self.motion is not None else None
        return self.detections(record.detections, record.frame, record.pts, h, jacobian)

    def detections(
        self, dets, frame: int, pts: int, h: np.ndarray | None = None, jacobian: bool = False
    ) -> list[Position]:
        """The positions of detections of ``frame``, whose picture maps to the reference
        through ``h`` (None: it does not move). ``jacobian``: also the meters per pixel
        at each ground point (in the reference picture; the sway's own scale, close to
        1, is left out)."""
        if not dets:
            return []
        boxes = np.array([d.bbox for d in dets], np.float64)
        ref = _apply(h, ground_points(boxes, [d.foot for d in dets]))
        xy = self.camera.to_pitch(ref)[0]
        out = outside_distance(self.dims, np.nan_to_num(xy, nan=1e9)) > self.margin
        if jacobian:
            jac = self.jacobian(ref).reshape(-1, 4).tolist()
            heights = (boxes[:, 3] - boxes[:, 1]).tolist()
        else:
            jac = heights = [None] * len(dets)
        return [
            Position(
                frame=frame,
                pts=pts,
                track_id=d.track_id,
                cls=d.cls,
                team=d.team,
                x=x,
                y=y,
                approximate=d.cls == "ball",
                outside=o,
                interpolated=d.interpolated,
                jacobian=None if j is None else tuple(j),
                box_height=bh,
            )
            for d, (x, y), o, j, bh in zip(
                dets, xy.tolist(), out.tolist(), jac, heights, strict=True
            )
        ]


def project_lines(camera: Camera, dims: PitchDims, step: float = 0.5) -> list[np.ndarray]:
    """The pitch markings in the picture: polylines ``(N, 2)`` of pixels, cut where they
    leave the picture (beyond a tenth of its size) or pass behind the camera."""
    from openpitch.core.pitch.model import densify, lines

    width, height = camera.lens.width, camera.lens.height
    pad_x, pad_y = width * 0.1, height * 0.1
    out: list[np.ndarray] = []
    for line in lines(dims):
        px, ok = camera.to_image(densify(line, step))
        ok &= (px[:, 0] > -pad_x) & (px[:, 0] < width + pad_x)
        ok &= (px[:, 1] > -pad_y) & (px[:, 1] < height + pad_y)
        # Cut where a point is not shown, and where the line jumps across the picture
        # (it went round behind a panorama).
        jump = np.zeros(len(px), bool)
        jump[1:] = np.nan_to_num(np.abs(np.diff(px, axis=0)), nan=0.0).max(axis=1) > width / 4
        run: list[int] = []
        for i in range(len(px)):
            if not ok[i] or jump[i]:
                if len(run) >= 2:
                    out.append(px[run])
                run = [i] if ok[i] else []
            else:
                run.append(i)
        if len(run) >= 2:
            out.append(px[run])
    return out


# -- the calibration of a video --------------------------------------------------------------


def load_view(content_hash: str, video=None, view_id: str | None = None):
    """The saved view of a video (``openpitch.core.schema.annotations.View``) or None."""
    from openpitch.core.schema.analysis import DEFAULT_VIEW
    from openpitch.core.schema.annotations import saved_view

    return saved_view(content_hash, video, view_id or DEFAULT_VIEW)


def cone_marks(view) -> list[tuple[float, float]]:
    """Where the view's clicked marks on the ground are, in the reference picture: the
    field's marks (cones, 0024) and the calibration's points given in meters (a cone or
    a mark, 0019), not its landmarks (line crossings). Ball selection never takes them
    for the ball."""
    if view is None:
        return []
    marks = [p.image for p in view.field.points] if view.field is not None else []
    if view.calibration is not None:
        marks += [p.image for p in view.calibration.points if p.name is None]
    return [(float(x), float(y)) for x, y in marks]


def view_for_analysis(analysis: str | os.PathLike[str]):
    """The saved view (with the calibration) of the video an analysis belongs to, and
    that video's likely path (None if not found next to it)."""
    from openpitch.core.schema.analysis import read_header, video_candidates
    from openpitch.core.schema.annotations import find_annotations

    header = read_header(analysis)
    if header is None:
        raise ValueError(f"{analysis}: not an analysis file")
    content_hash = header.video.content_hash
    view_id = header.view.id
    for video in video_candidates(analysis, header):
        if find_annotations(content_hash, video) is not None:
            return load_view(content_hash, video, view_id), video
    return load_view(content_hash, None, view_id), None


def projector_for_analysis(
    analysis: str | os.PathLike[str],
    *,
    margin: float = DEFAULT_MARGIN,
    motion: bool | str | os.PathLike[str] = True,
) -> Projector:
    """The projector of an analysis: its video's saved calibration, and its motion file
    (``motion``: True finds it, False uses none, a path uses that file). Raises
    ``CalibrationError`` when the video has no calibration (or too few points)."""
    from openpitch.core.schema.motion import MotionTrack, motion_for_analysis

    view, _ = view_for_analysis(analysis)
    if view is None or view.calibration is None:
        raise CalibrationError("the video has no pitch calibration: openpitch pitch calibrate")
    if not view.calibration.ready:
        raise CalibrationError(
            f"the pitch calibration has {len(view.calibration.points)} points;"
            " it needs at least 4 (5 for an unknown lens)"
        )
    track = None
    if motion is True:
        found = motion_for_analysis(analysis)
        track = MotionTrack.load(found) if found is not None else None
    elif motion:
        track = MotionTrack.load(motion)  # type: ignore[arg-type]
    return Projector(view.calibration, view.pitch, track, margin, view.field)


def positions(
    analysis: str | os.PathLike[str],
    projector: Projector | None = None,
    progress: Callable[[float], None] | None = None,
    teams=None,
    jacobian: bool = False,
    pts_range: tuple[int, int] | None = None,
) -> Iterator[Position]:
    """Every detection of an analysis file on the pitch, frame by frame (read as it
    goes, so a half needs little memory). ``teams``: a team assignment
    (``openpitch.core.teams.assign.TeamAssignment``) that gives the team and role of
    tracked people (docs/decisions/0020). ``jacobian``: also each position's meters
    per pixel, for smoothing (docs/decisions/0023). ``pts_range``: only frames from its
    start up to its end (exclusive), the others are skipped before projecting."""
    from openpitch.core.schema.analysis import Frame, Header, iter_records

    projector = projector or projector_for_analysis(analysis)
    total = None
    done = 0
    for record in iter_records(analysis):
        if isinstance(record, Header):
            total = record.video.frame_count or None
        elif isinstance(record, Frame):
            done += 1
            if progress is not None and total and done % 500 == 0:
                progress(min(1.0, record.frame / total))
            if pts_range is not None and not pts_range[0] <= record.pts < pts_range[1]:
                continue
            found = projector.frame(record, jacobian=True) if jacobian else projector.frame(record)
            for p in found:
                if teams is not None and p.cls != "ball":
                    segment = teams.at(p.track_id, p.frame)
                    if segment is not None and segment.role is not None:
                        p = replace(p, team=segment.team, role=segment.role)
                yield p
    if progress is not None:
        progress(1.0)


CSV_FIELDS = [
    "frame",
    "pts",
    "time",
    "track_id",
    "cls",
    "team",
    "role",
    "x",
    "y",
    "approximate",
    "outside",
    "interpolated",
]


def write_csv(rows: Iterator[Position], out: io.TextIOBase, time_base: Fraction) -> int:
    """Positions as CSV (meters to the centimetre, empty where unknown); the row count."""
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(CSV_FIELDS)
    n = 0
    for p in rows:
        writer.writerow(
            [
                p.frame,
                p.pts,
                f"{float(p.pts * time_base):.3f}",
                "" if p.track_id is None else p.track_id,
                p.cls,
                "" if p.team is None else p.team,
                p.role or "",
                f"{p.x:.2f}" if p.valid else "",
                f"{p.y:.2f}" if p.valid else "",
                int(p.approximate),
                int(p.outside),
                int(p.interpolated),
            ]
        )
        n += 1
    return n


# -- making a calibration --------------------------------------------------------------------


def to_reference(motion, frame: int, points: np.ndarray) -> np.ndarray:
    """Pixels clicked on ``frame`` mapped to the reference picture (``motion``: a
    ``MotionTrack`` or None)."""
    p = np.asarray(points, np.float64).reshape(-1, 2)
    if motion is None:
        return p
    return _apply(motion.at(frame), p)


def save_calibration(
    video: str | os.PathLike[str],
    points: list[CalibrationPoint],
    lens: PinholeLens | FisheyeLens | CylinderLens,
    dims: PitchDims | None = None,
    *,
    author: str | None = None,
    view_id: str | None = None,
) -> tuple[PitchCalibration, Path]:
    """Fit ``points`` and save the calibration (and ``dims``) with the video's view;
    returns it and the annotations file. Raises ``CalibrationError`` if the points
    cannot be fitted."""
    from openpitch.core.schema.analysis import DEFAULT_VIEW
    from openpitch.core.schema.annotations import open_for_video
    from openpitch.core.video import load_frame_index

    video = Path(video)
    annotations = open_for_video(video, load_frame_index(video))
    view_id = view_id or DEFAULT_VIEW
    old = annotations.view(view_id)
    dims = dims or (old.pitch if old is not None else None) or PitchDims()
    calibration = calibrate(points, lens, dims, author=author)
    field = old.field if old is not None else None
    if field is not None and calibration.ready:
        from openpitch.core.pitch.field import place_field

        field = place_field(field, calibration.camera(), author=author)  # same clicks
    annotations.update_view(view_id, pitch=dims, calibration=calibration, field=field)
    return calibration, annotations.path


def save_field(
    video: str | os.PathLike[str],
    points=None,
    dims: PitchDims | None = None,
    *,
    add: bool = False,
    goal_width: float | None = None,
    author: str | None = None,
    view_id: str | None = None,
):
    """Place the field played on (docs/decisions/0024) from ``points`` (``FieldPoint``,
    marks clicked in the video) on the video's calibrated pitch, and save it with the
    view. ``dims``: the field's size, when known (else it is measured). ``add``: add to
    the saved points (a mark clicked again replaces its old click). ``points`` None and
    not ``add``: remove the field. ``goal_width``: between its posts (meters), else as
    before (5 m for a new field). Returns the field (None: removed) and the annotations
    file. Raises ``CalibrationError`` without a calibration."""
    from openpitch.core.pitch.field import new_field, place_field
    from openpitch.core.schema.analysis import DEFAULT_VIEW
    from openpitch.core.schema.annotations import open_for_video
    from openpitch.core.video import load_frame_index

    video = Path(video)
    annotations = open_for_video(video, load_frame_index(video))
    view_id = view_id or DEFAULT_VIEW
    old = annotations.view(view_id)
    if points is None and not add:
        annotations.update_view(view_id, field=None)
        return None, annotations.path
    if old is None or old.calibration is None or not old.calibration.ready:
        raise CalibrationError(
            "calibrate the camera on the full-size pitch first: openpitch pitch calibrate"
        )
    base = old.field if (add and old.field is not None) else None
    if base is None or dims is not None:
        base = (
            new_field(dims)
            if base is None
            else base.model_copy(update={"dims": dims, "size_given": True})
        )
    if goal_width is not None and goal_width != base.dims.goal_width:
        base = base.model_copy(
            update={"dims": base.dims.model_copy(update={"goal_width": goal_width})}
        )
    merged = {p.name: p for p in (base.points if add else [])}
    merged.update({p.name: p for p in points or []})
    field = place_field(
        base.model_copy(update={"points": list(merged.values())}),
        old.calibration.camera(),
        author=author,
    )
    annotations.update_view(view_id, field=field)
    return field, annotations.path
