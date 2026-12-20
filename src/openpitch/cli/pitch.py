# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch pitch``: the pitch model, pitch calibration and pitch positions
(docs/decisions/0019, docs/design/calibration.md)."""

from __future__ import annotations

import sys
from pathlib import Path

import click

VIDEO = click.Path(exists=True, dir_okay=False, path_type=Path)


def _pair(text: str, what: str) -> tuple[float, float]:
    try:
        a, b = (float(v) for v in text.split(","))
    except ValueError:
        raise click.BadParameter(f"{what} must be two numbers, X,Y: {text!r}") from None
    return a, b


def _size(text: str, what: str) -> tuple[float, float]:
    try:
        a, b = (float(v) for v in text.lower().split("x"))
    except ValueError:
        raise click.BadParameter(f"{what} must be DEPTHxWIDTH in meters: {text!r}") from None
    return a, b


def pitch_options(f):
    """Options that set the pitch's size and markings (meters)."""
    options = [
        click.option(
            "--pitch",
            "pitch_name",
            metavar="NAME",
            help="A pitch from the library (openpitch pitch library); the options below change it.",
        ),
        click.option("--length", type=float, help="Length of the pitch, touchline (m)."),
        click.option("--width", "width_", type=float, help="Width of the pitch, goal line (m)."),
        click.option("--box", help="Penalty area, DEPTHxWIDTH (m), e.g. 16.5x40.32."),
        click.option("--six", help="Goal area, DEPTHxWIDTH (m), e.g. 5.5x18.32."),
        click.option("--spot", type=float, help="Penalty spot from the goal line (m)."),
        click.option("--circle", type=float, help="Radius of centre circle and penalty arc."),
        click.option("--goal", type=float, help="Goal width between the posts (m)."),
    ]
    for option in reversed(options):
        f = option(f)
    return f


def _dims(base, pitch_name, length, width, box, six, spot, circle, goal):
    from openpitch.core.pitch.model import PitchDims

    if pitch_name:
        from openpitch.core.pitch.library import LibraryError, find_pitch

        try:
            base = find_pitch(pitch_name).dims
        except LibraryError as e:
            raise click.ClickException(str(e)) from e
    if base is None and (length is not None or width is not None):
        from openpitch.core.pitch.measure import pitch_dims

        # A small pitch has smaller boxes: scale the full-size ones as a first guess.
        full = PitchDims()
        base = pitch_dims(length or full.length, width or full.width)
    fields: dict = {}
    if length is not None:
        fields["length"] = length
    if width is not None:
        fields["width"] = width
    if box:
        fields["penalty_depth"], fields["penalty_width"] = _size(box, "--box")
    if six:
        fields["goal_area_depth"], fields["goal_area_width"] = _size(six, "--six")
    if spot is not None:
        fields["penalty_spot"] = spot
    if circle is not None:
        fields["circle_radius"] = circle
    if goal is not None:
        fields["goal_width"] = goal
    data = (base or PitchDims()).model_dump()
    data.update(fields)
    try:
        return PitchDims.model_validate(data)
    except ValueError as e:
        raise click.ClickException(f"pitch size: {_reason(e)}") from e


def _reason(e: ValueError) -> str:
    """The message of a validation error, without pydantic's details."""
    from pydantic import ValidationError

    if isinstance(e, ValidationError):
        return "; ".join(str(err["msg"]).removeprefix("Value error, ") for err in e.errors())
    return str(e)


def _point(text: str, frame_pts: int | None):
    """``NAME=X,Y`` (a landmark) or ``@MX,MY=X,Y`` (a position in meters)."""
    from openpitch.core.pitch.calibration import CalibrationPoint

    if "=" not in text:
        raise click.BadParameter(f"a point is NAME=X,Y or @MX,MY=X,Y: {text!r}")
    name, _, pixel = text.partition("=")
    image = _pair(pixel, "the pixel")
    try:
        if name.startswith("@"):
            return CalibrationPoint(
                pitch=_pair(name[1:], "the position"), image=image, pts=frame_pts
            )
        return CalibrationPoint(name=name, image=image, pts=frame_pts)
    except ValueError as e:
        raise click.BadParameter(f"{name}: not a landmark (see openpitch pitch landmarks)") from e


@click.group("pitch")
def pitch_cmd() -> None:
    """Pitch calibration and positions on the pitch (Studio: Analysis > Calibrate pitch)."""


@pitch_cmd.command("landmarks")
@pitch_options
def landmarks_cmd(**size) -> None:
    """List the landmarks of the pitch, with their positions in meters.

    The origin is the centre spot, x runs to the right end as seen from the camera and
    y towards the far touchline.
    """
    from openpitch.core.pitch.model import LANDMARK_GROUPS, landmarks

    dims = _dims(None, *_size_args(size))
    lm = landmarks(dims)
    for group, names in LANDMARK_GROUPS.items():
        click.echo(f"{group}:")
        for name in names:
            x, y = lm[name]
            click.echo(f"  {name:22} {x:8.2f} {y:8.2f}")


def _size_args(size: dict):
    return (
        size["pitch_name"],
        size["length"],
        size["width_"],
        size["box"],
        size["six"],
        size["spot"],
        size["circle"],
        size["goal"],
    )


def _describe(calibration, dims) -> list[str]:
    lens = calibration.lens
    lines = [
        f"pitch: {dims.length:g} x {dims.width:g} m, penalty area {dims.penalty_depth:g}"
        f" x {dims.penalty_width:g}, goal area {dims.goal_area_depth:g}"
        f" x {dims.goal_area_width:g}",
    ]
    if lens.kind == "cylinder":
        lines.append(f"lens: panorama cylinder, {lens.hfov:.0f} degrees wide")
    elif lens.kind == "fisheye":
        what = "fitted" if lens.source == "fitted" else lens.source
        lines.append(
            f"lens: fisheye ({what}), {lens.focal:.0f} px per radian, k1 {lens.k1:+.3f},"
            f" k2 {lens.k2:+.3f}, {lens.hfov:.0f} degrees wide"
        )
    else:
        what = {
            "profile": "camera profile",
            "known": "known camera",
            "fitted": "unknown lens, focal length fitted",
            "given": "focal length given",
        }[lens.source]
        note = f" {lens.note}" if lens.note else ""
        lines.append(
            f"lens: pinhole ({what}{note}), focal {lens.fx:.0f} px, {lens.hfov:.0f} degrees wide"
            + (", with distortion" if lens.distorted else "")
        )
    lines.append(f"points: {len(calibration.points)}")
    if calibration.pose is None:
        lines.append("not fitted yet: at least 4 points are needed (5 for an unknown lens)")
        return lines
    x, y, z = calibration.pose.position
    yaw, pitch, roll = calibration.pose.angles()
    lines.append(
        f"camera: x {x:.2f} m, y {y:.2f} m, height {z:.2f} m;"
        f" yaw {yaw:.1f}, pitch {pitch:.1f}, roll {roll:.1f} degrees"
    )
    fit = calibration.fit
    if fit is not None:

        def m(v):
            return "-" if v is None else f"{v:.2f}"

        lines.append(
            f"fit: RMS {m(fit.rms_m)} m (max {m(fit.max_m)}), {m(fit.rms_px)} px,"
            f" {fit.rms_deg:.3f} degrees; redundancy {fit.redundancy}"
            + ("  (no check: add points)" if fit.redundancy < 2 else "")
        )
        for r in fit.residuals:
            ground = "misses the ground" if r.ground_m is None else f"{r.ground_m:7.2f} m"
            image = "  not in the picture" if r.image_px is None else f"{r.image_px:8.1f} px"
            lines.append(f"  {r.key:22} {ground} {image}")
    return lines


@pitch_cmd.command("calibrate")
@click.argument("video", type=VIDEO)
@click.option(
    "-p",
    "--point",
    "points",
    multiple=True,
    metavar="NAME=X,Y",
    help="A landmark and its pixel (source pixels), or @MX,MY=X,Y for a position in"
    " meters. Repeat for each point.",
)
@click.option("--add", is_flag=True, help="Add the points to the saved ones (same name: replaced).")
@click.option(
    "--frame",
    type=int,
    help="The frame the pixels were read on: mapped to the reference picture through the"
    " motion file (default: the first frame, the reference).",
)
@click.option(
    "--profile",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Camera profile of the lens (openpitch camera calibrate).",
)
@click.option("--focal", type=float, help="Focal length (px) of a rectilinear lens.")
@click.option(
    "--fisheye/--no-fisheye",
    default=None,
    help="Fit a fisheye lens (focal length and distortion): action cameras in a wide FOV"
    " setting (the default for DJI cameras in those), or --no-fisheye for a rectilinear one.",
)
@click.option(
    "--unknown-lens",
    is_flag=True,
    help="Fit the focal length too (a rectilinear lens of unknown focal length).",
)
@pitch_options
@click.option("--dry-run", is_flag=True, help="Fit and print, but save nothing.")
def calibrate_cmd(
    video: Path,
    points: tuple[str, ...],
    add: bool,
    frame: int | None,
    profile: Path | None,
    focal: float | None,
    unknown_lens: bool,
    fisheye: bool | None,
    dry_run: bool,
    **size,
) -> None:
    """Calibrate the pitch of VIDEO from landmarks and their pixels.

    The lens is the panorama's cylinder for a stitched panorama, a camera profile or
    focal length if given, a known camera (DJI Osmo Action 6 in Standard FOV), or else an
    unknown rectilinear lens whose focal length is fitted. Pixels are of the first frame
    unless --frame is given. Example:

      openpitch pitch calibrate game.mp4 --length 64 --width 45
        -p corner_far_left=812,402 -p corner_far_right=3010,398
        -p halfway_far=1915,380 -p centre=1920,620 -p left_box_far=1180,470
    """
    from openpitch.core.pitch import lens as lenses
    from openpitch.core.pitch.calibration import CalibrationError, calibrate, merge_points
    from openpitch.core.pitch.project import save_calibration, to_reference
    from openpitch.core.video import load_frame_index, probe

    index = load_frame_index(video)
    info = probe(video)
    from openpitch.core.pitch.project import load_view

    view = load_view(index.content_hash or "", video)
    dims = _dims(view.pitch if view is not None else None, *_size_args(size))
    frame_pts = index.pts_of(frame) if frame is not None else None
    new = [_point(p, frame_pts) for p in points]
    if frame is not None and new:
        from openpitch.core.schema.motion import MotionTrack, find_motion

        found = find_motion(index.content_hash or "", video)
        if found is None:
            click.echo("no motion file: the pixels are taken as they are", err=True)
        else:
            track = MotionTrack.load(found)
            mapped = to_reference(track, frame, [p.image for p in new])
            new = [
                p.model_copy(update={"image": (round(float(x), 2), round(float(y), 2))})
                for p, (x, y) in zip(new, mapped, strict=True)
            ]
    if add and view is not None and view.calibration is not None:
        new = merge_points(view.calibration.points, new)
    if not new:
        raise click.ClickException("no points: give them with --point NAME=X,Y")
    if unknown_lens and not fisheye:
        lens = lenses.unknown_lens(info.width, info.height)
    else:
        try:
            lens = lenses.lens_for_video(
                video, info.width, info.height, profile=profile, focal=focal, fisheye=fisheye
            )
        except ValueError as e:
            raise click.ClickException(str(e)) from e
    try:
        if dry_run:
            calibration = calibrate(new, lens, dims)
        else:
            calibration, path = save_calibration(video, new, lens, dims)
    except CalibrationError as e:
        raise click.ClickException(str(e)) from e
    for line in _describe(calibration, dims):
        click.echo(line)
    if not dry_run:
        click.echo(f"saved in {path}")


def describe_field(field) -> list[str]:
    """Lines about a placed field: its size, place and the error of each mark."""
    if not field.ready:
        return [f"field: {len(field.points)} marks, not placed yet (see the help)"]
    d, fit = field.dims, field.fit
    how = "measured" if fit is not None and fit.measured else "given"
    out = [
        f"field: {d.length:.1f} x {d.width:.1f} m ({how}), goals {d.goal_width:g} m wide",
        f"  on the pitch: centre {field.centre[0]:+.1f}, {field.centre[1]:+.1f} m,"
        f" length at {field.angle:+.1f} degrees",
    ]
    if fit is not None:
        out.append(f"  {fit.points} marks: RMS {fit.rms_m:.2f} m, largest {fit.max_m:.2f} m")
        for r in fit.residuals:
            off = "misses the ground" if r.ground_m is None else f"{r.ground_m:.2f} m off"
            out.append(f"    {r.name:18s} {off}")
    return out


@pitch_cmd.command("field")
@click.argument("video", type=VIDEO)
@click.option(
    "-p",
    "--point",
    "points",
    multiple=True,
    metavar="NAME=X,Y",
    help="A mark of the field and its pixel, named as seen from the camera:"
    " corner_near_left, corner_far_left, corner_near_right, corner_far_right,"
    " halfway_near, halfway_far (the middles of the near and far sides), centre,"
    " left_post_near and so on. Repeat for each mark.",
)
@click.option("--add", is_flag=True, help="Add the marks to the saved ones (same name: replaced).")
@click.option(
    "--frame",
    type=int,
    help="The frame the pixels were read on (default: the first frame, the reference).",
)
@click.option(
    "--size",
    "size_text",
    metavar="LxW",
    help="The field's length and width in meters, when known: then 2 marks place it."
    " Without it, the size is measured from the marks.",
)
@click.option(
    "--goal-width",
    type=float,
    default=None,
    help="Between the goal posts (meters; default 5).",
)
@click.option(
    "--area",
    "make_area",
    is_flag=True,
    help="Also set the pitch area (for detection and tracking) to the field and --margin"
    " around it.",
)
@click.option(
    "--margin",
    type=click.FloatRange(0.0, 20.0),
    default=3.0,
    show_default=True,
    help="Meters around the field that --area takes in.",
)
@click.option("--remove", is_flag=True, help="Remove the field: the full-size pitch is played on.")
def field_cmd(
    video: Path,
    points: tuple[str, ...],
    add: bool,
    frame: int | None,
    size_text: str | None,
    goal_width: float | None,
    make_area: bool,
    margin: float,
    remove: bool,
) -> None:
    """Place the field played on, on the calibrated full-size pitch of VIDEO
    (docs/decisions/0024): for a small-sided game on a field marked with cones.

    Calibrate the camera on the full-size pitch first (openpitch pitch calibrate). Then
    give the field's marks and their pixels; with its 4 corners (or 3 marks that span it)
    the field's size is measured. Positions, the pitch view and the team shape then use
    the field."""
    from openpitch.core.pitch.calibration import CalibrationError
    from openpitch.core.pitch.field import DEFAULT_GOAL_WIDTH, FieldPoint, field_area
    from openpitch.core.pitch.measure import pitch_dims
    from openpitch.core.pitch.project import load_view, save_field, to_reference
    from openpitch.core.video import load_frame_index

    index = load_frame_index(video)
    if remove:
        save_field(video, None)
        click.echo("field removed: the full-size pitch is played on")
        return
    view = load_view(index.content_hash or "", video)
    old = view.field if view is not None else None
    gw = goal_width or (old.dims.goal_width if old is not None else DEFAULT_GOAL_WIDTH)
    dims = None
    if size_text is not None:
        length, width = _size(size_text, "--size")
        try:
            dims = pitch_dims(max(length, width), min(length, width), {"goal_width": gw})
        except ValueError as e:
            raise click.ClickException(_reason(e)) from e
    frame_pts = index.pts_of(frame) if frame is not None else None
    marks = []
    for text in points:
        if "=" not in text:
            raise click.BadParameter(f"a mark is NAME=X,Y: {text!r}")
        name, _, pixel = text.partition("=")
        try:
            marks.append(FieldPoint(name=name, image=_pair(pixel, "the pixel"), pts=frame_pts))
        except ValueError as e:
            raise click.BadParameter(_reason(e)) from e
    if frame is not None and marks:
        from openpitch.core.schema.motion import MotionTrack, find_motion

        found = find_motion(index.content_hash or "", video)
        if found is not None:
            mapped = to_reference(MotionTrack.load(found), frame, [m.image for m in marks])
            marks = [
                m.model_copy(update={"image": (round(float(x), 2), round(float(y), 2))})
                for m, (x, y) in zip(marks, mapped, strict=True)
            ]
    if not marks and not add:
        raise click.ClickException("no marks: give them with --point NAME=X,Y")
    try:
        field, path = save_field(video, marks, dims, add=add, goal_width=goal_width)
    except CalibrationError as e:
        raise click.ClickException(str(e)) from e
    for line in describe_field(field):
        click.echo(line)
    if make_area:
        if not field.ready:
            raise click.ClickException("the field is not placed yet: no pitch area made")
        from openpitch.core.schema.annotations import open_for_video

        camera = load_view(index.content_hash or "", video).calibration.camera()
        area = field_area(field, camera, margin=margin)
        if area is None:
            raise click.ClickException("too little of the field is in the picture")
        open_for_video(video, index).update_view(area=area, area_from=None)
        click.echo(f"pitch area: the field and {margin:g} m around it, {len(area)} points")
    click.echo(f"saved in {path}")


@pitch_cmd.command("check")
@click.argument("video", type=VIDEO)
def check_cmd(video: Path) -> None:
    """Show the saved pitch calibration of VIDEO: the camera, the residuals per point,
    a fresh fit of the same points, and the homography check (pinhole lenses)."""
    from openpitch.core.pitch.calibration import check
    from openpitch.core.pitch.model import PitchDims
    from openpitch.core.pitch.project import load_view
    from openpitch.core.video import load_frame_index

    view = load_view(load_frame_index(video).content_hash or "", video)
    if view is None or view.calibration is None:
        raise click.ClickException(f"{video.name} has no pitch calibration")
    calibration = view.calibration
    dims = view.pitch or PitchDims()
    for line in _describe(calibration, dims):
        click.echo(line)
    if calibration.pose is None:
        return
    result = check(calibration, dims)
    if result.refit is None:
        click.echo(f"refit: {result.error}")
    else:
        click.echo(
            f"refit: camera moves {result.refit_moved_m:.2f} m, RMS {result.refit.rms_px:.2f} px"
            + (" (the saved fit is out of date: calibrate again)" if result.out_of_date else "")
        )
    if result.homography_rms_m is not None:
        click.echo(f"homography check: RMS {result.homography_rms_m:.2f} m on the ground")
    elif calibration.lens.kind == "cylinder":
        click.echo("homography check: none for a panorama (no homography maps it)")
    if view.field is not None:
        for line in describe_field(view.field):
            click.echo(line)


@pitch_cmd.command("positions")
@click.argument("analysis", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--csv",
    "csv_out",
    type=click.Path(dir_okay=False, allow_dash=True, path_type=Path),
    help="Write every position as CSV to this file ('-': standard output).",
)
@click.option(
    "--margin",
    default=3.0,
    show_default=True,
    help="Flag positions further than this outside the pitch (m).",
)
@click.option("--no-motion", is_flag=True, help="Ignore the video's motion file.")
@click.option(
    "--no-teams",
    is_flag=True,
    help="Leave out the team assignment (by default used when there are colour samples).",
)
def positions_cmd(
    analysis: Path, csv_out: Path | None, margin: float, no_motion: bool, no_teams: bool
) -> None:
    """Pitch positions of the detections of ANALYSIS, from its video's calibration.

    Positions are derived, never stored: calibrate again and run this again. Without
    --csv, prints a summary. With colour samples (openpitch teams sample), tracked
    people get their team and role (openpitch teams show).
    """
    from fractions import Fraction

    from openpitch.core.pitch.calibration import CalibrationError
    from openpitch.core.pitch.project import positions, projector_for_analysis, write_csv
    from openpitch.core.schema.analysis import read_header

    header = read_header(analysis)
    if header is None:
        raise click.ClickException(f"{analysis}: not an analysis file")
    try:
        projector = projector_for_analysis(analysis, margin=margin, motion=not no_motion)
    except CalibrationError as e:
        raise click.ClickException(str(e)) from e
    teams = None
    if not no_teams:
        from openpitch.core.teams.assign import teams_for_analysis
        from openpitch.core.teams.sample import find_colors

        if find_colors(analysis) is not None:
            try:
                teams = teams_for_analysis(analysis)
            except ValueError as e:
                raise click.ClickException(str(e)) from e
    rows = positions(analysis, projector, teams=teams)
    if csv_out is not None:
        time_base = Fraction(header.video.time_base)
        if str(csv_out) == "-":
            n = write_csv(rows, sys.stdout, time_base)
        else:
            with csv_out.open("w", encoding="utf-8", newline="") as f:
                n = write_csv(rows, f, time_base)
            click.echo(f"{n} positions written to {csv_out}")
        return
    frames: set[int] = set()
    counts: dict[str, list[int]] = {}
    for p in rows:
        frames.add(p.frame)
        c = counts.setdefault(p.cls, [0, 0, 0])
        c[0] += 1
        c[1] += not p.valid
        c[2] += p.valid and p.outside
    motion = "with" if projector.motion is not None else "without"
    click.echo(f"{len(frames)} frames, {motion} camera motion")
    for cls, (n, missing, outside) in sorted(counts.items()):
        click.echo(
            f"  {cls:10} {n:8} detections, {outside} outside the pitch by more than"
            f" {margin:g} m, {missing} off the ground"
        )


@pitch_cmd.command("far-ball")
@click.argument("analysis", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--far",
    default=12.0,
    show_default=True,
    help="A chosen ball further than this from every player is far (m).",
)
@click.option(
    "--min-seconds",
    default=0.5,
    show_default=True,
    help="List stretches of a far ball at least this long.",
)
@click.option("--top", default=15, show_default=True, help="How many stretches to list.")
@click.option("--json", "as_json", is_flag=True, help="Print the report as JSON.")
def far_ball_cmd(analysis: Path, far: float, min_seconds: float, top: int, as_json: bool) -> None:
    """Where the chosen ball of a tracked ANALYSIS is far from every player: a check of
    ball selection without labels.

    Lists the longest stretches, with the time in the video (Ctrl+G in Studio), the
    playing time, the ball's place on the pitch and how far it moved. A ball that stays
    put far from the players, at the same place in several games, is likely a cone or a
    spare ball; one that moves tens of meters in seconds is likely in the air. Needs a
    calibration (openpitch pitch calibrate).
    """
    import json
    from dataclasses import asdict

    from openpitch.core.pitch.calibration import CalibrationError
    from openpitch.core.pitch.far import far_ball

    try:
        report = far_ball(analysis, far=far, min_seconds=min_seconds)
    except (CalibrationError, ValueError) as e:
        raise click.ClickException(str(e)) from e
    if as_json:
        click.echo(json.dumps({**asdict(report), "far_seconds": report.far_seconds}, indent=2))
        return
    p50, p90, p99 = report.percentiles
    click.echo(
        f"{report.frames} frames with a chosen ball; nearest player median {p50:.1f} m,"
        f" 90% within {p90:.1f} m, 99% within {p99:.1f} m"
    )
    click.echo(
        f"far (more than {far:g} m from every player): {report.share:.1%} of frames;"
        f" {len(report.stretches)} stretches of {min_seconds:g} s or more,"
        f" {report.far_seconds:.0f} s in all"
    )
    for s in report.stretches[:top]:
        h, rest = divmod(s.start, 3600)
        clock = f"{int(h)}:{int(rest // 60):02d}:{rest % 60:04.1f}"
        game = f"playing time {s.period}" if s.period else "outside playing time"
        click.echo(
            f"  {clock}  {game}  {s.seconds:4.1f} s  nearest player {s.nearest:4.1f} m"
            f"  at ({s.x:.0f}, {s.y:.0f}) m, moved {s.moved:.1f} m"
            f"  ({s.interpolated}/{s.frames} filled in, {s.outside} off the pitch)"
        )


def _segment(text: str, what: str):
    """``X1,Y1:X2,Y2`` -> two points."""
    a, sep, b = text.partition(":")
    if not sep:
        raise click.BadParameter(f"{what} must be X1,Y1:X2,Y2: {text!r}")
    return _pair(a, what), _pair(b, what)


@pitch_cmd.command("measure")
@click.option(
    "--scale",
    metavar="X1,Y1:X2,Y2=M",
    help="The map's scale bar: the pixels of its two ends and its length in meters.",
)
@click.option("--mpp", type=float, help="Meters per pixel, instead of --scale.")
@click.option(
    "-c",
    "--corner",
    "corners",
    multiple=True,
    metavar="X,Y",
    help="A corner of the pitch (pixels; where touchline and goal line meet). Give 4.",
)
@click.option(
    "-m",
    "--measure",
    "measures",
    multiple=True,
    metavar="NAME=X1,Y1:X2,Y2",
    help="Another distance: penalty_depth, penalty_width, goal_area_depth,"
    " goal_area_width, penalty_spot, circle_radius or goal_width (kept with --save), or"
    " any name.",
)
@click.option(
    "--click-error",
    type=float,
    default=1.0,
    show_default=True,
    help="How far a click may be off (pixels).",
)
@click.option("--save", "save_name", metavar="NAME", help="Save the size in the pitch library.")
@click.option("--note", help="A note kept with the saved pitch.")
def measure_cmd(
    scale: str | None,
    mpp: float | None,
    corners: tuple[str, ...],
    measures: tuple[str, ...],
    click_error: float,
    save_name: str | None,
    note: str | None,
) -> None:
    """Measure a pitch on a map picture (a satellite view with a scale bar).

    Read the pixels in any image viewer, or use Studio (Analysis > Measure pitch on a
    map), which does the clicking. Zoom the map in as far as the whole pitch still fits
    in the picture: the longer the scale bar in pixels, the better. Example:

      openpitch pitch measure --scale 1630,1012:1742,1012=20
        -c 212,180 -c 1402,166 -c 1418,948 -c 228,962 --save "home ground"
    """
    from openpitch.core.pitch.measure import MeasureError, Scale, measure_pitch

    try:
        if scale:
            segment, sep, meters = scale.rpartition("=")
            if not sep:
                raise click.BadParameter(f"--scale must be X1,Y1:X2,Y2=M: {scale!r}")
            a, b = _segment(segment, "--scale")
            the_scale = Scale.from_bar(a, b, float(meters))
        elif mpp:
            the_scale = Scale(meters_per_pixel=mpp)
        else:
            raise click.UsageError("give the scale: --scale X1,Y1:X2,Y2=M or --mpp")
        distances = []
        for text in measures:
            name, sep, segment = text.partition("=")
            if not sep:
                raise click.BadParameter(f"--measure must be NAME=X1,Y1:X2,Y2: {text!r}")
            distances.append((name, *_segment(segment, "--measure")))
        result = measure_pitch(
            [_pair(c, "--corner") for c in corners], the_scale, click_error, distances
        )
    except (MeasureError, ValueError) as e:
        raise click.ClickException(str(e)) from e
    click.echo(f"scale: {result.meters_per_pixel * 100:.2f} cm per pixel")
    click.echo(
        f"pitch: {result.length:.1f} x {result.width:.1f} m"
        f" (+-{result.length_error:.1f}, +-{result.width_error:.1f})"
    )
    click.echo("sides: " + ", ".join(f"{s:.1f}" for s in result.sides) + " m")
    click.echo("corners off square: " + ", ".join(f"{a:+.1f}" for a in result.corner_angles))
    for d in result.distances:
        click.echo(f"{d.name}: {d.meters:.2f} m (+-{d.error:.2f})")
    for warning in result.warnings():
        click.echo(f"warning: {warning}", err=True)
    if save_name:
        from openpitch.core.pitch.library import map_entry, save_pitch
        from openpitch.core.pitch.measure import MARKINGS, pitch_dims

        markings = {d.name: d.meters for d in result.distances if d.name in MARKINGS}
        try:
            dims = pitch_dims(result.length, result.width, markings)
        except ValueError as e:
            raise click.ClickException(f"pitch size: {_reason(e)}") from e
        path = save_pitch(map_entry(save_name, result, dims, note, tuple(markings)))
        click.echo(f"saved {save_name!r} in {path}")
        _echo_markings(dims, markings)


def _echo_markings(dims, measured: dict) -> None:
    from openpitch.core.pitch.measure import MARKINGS

    guessed = [n for n in MARKINGS if n not in measured]
    if guessed:
        click.echo(
            "not measured (full size, or scaled for a small pitch): "
            + ", ".join(f"{n} {getattr(dims, n):g}" for n in guessed)
        )


@pitch_cmd.group("library")
def library_cmd() -> None:
    """The pitch library: pitch sizes by name, for --pitch NAME (in the user data
    directory; never in the repository or with the footage)."""


@library_cmd.command("list")
def library_list_cmd() -> None:
    """List the pitches in the library."""
    from openpitch.core.pitch.library import LibraryError, library_path, load_library

    try:
        entries = load_library()
    except LibraryError as e:
        raise click.ClickException(str(e)) from e
    click.echo(f"library: {library_path()}")
    if not entries:
        click.echo("no pitches yet (openpitch pitch measure --save, or pitch library add)")
    for entry in entries.values():
        d = entry.dims
        how = entry.source
        if entry.measurement is not None:
            m = entry.measurement
            how += f", +-{m.length_error:.1f} x +-{m.width_error:.1f} m"
            if m.markings:
                how += ", markings fitted on the map: " + ", ".join(m.markings)
        click.echo(
            f"  {entry.name}: {d.length:g} x {d.width:g} m, penalty area"
            f" {d.penalty_depth:g} x {d.penalty_width:g}, goal area {d.goal_area_depth:g} x"
            f" {d.goal_area_width:g} ({how}, {entry.saved_at[:10]})"
            + (f"  {entry.note}" if entry.note else "")
        )


@library_cmd.command("add")
@click.argument("name")
@pitch_options
@click.option("--note", help="A note kept with the pitch.")
def library_add_cmd(name: str, note: str | None, **size) -> None:
    """Add a pitch of a known size (or change one: --pitch NAME and the new sizes)."""
    from openpitch.core.pitch.library import PitchEntry, save_pitch

    args = _size_args(size)
    if not any(v is not None for v in args):
        raise click.UsageError("give the size: --length and --width at least")
    dims = _dims(None, *args)
    path = save_pitch(PitchEntry(name=name, dims=dims, source="given", note=note))
    click.echo(f"saved {name!r} ({dims.length:g} x {dims.width:g} m) in {path}")


@library_cmd.command("remove")
@click.argument("name")
def library_remove_cmd(name: str) -> None:
    """Remove a pitch from the library."""
    from openpitch.core.pitch.library import LibraryError, remove_pitch

    try:
        remove_pitch(name)
    except LibraryError as e:
        raise click.ClickException(str(e)) from e
    click.echo(f"removed {name!r}")


@library_cmd.command("rename")
@click.argument("old")
@click.argument("new")
def library_rename_cmd(old: str, new: str) -> None:
    """Rename a pitch in the library."""
    from openpitch.core.pitch.library import LibraryError, find_pitch, update_pitch

    try:
        entry = find_pitch(old)
        update_pitch(old, entry.model_copy(update={"name": new.strip()}))
    except LibraryError as e:
        raise click.ClickException(str(e)) from e
    click.echo(f"renamed {entry.name!r} to {new.strip()!r}")
