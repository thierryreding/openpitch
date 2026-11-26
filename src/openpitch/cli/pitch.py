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


def _dims(base, length, width, box, six, spot, circle, goal):
    from openpitch.core.pitch.model import PitchDims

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
        raise click.ClickException(f"pitch size: {e}") from e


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
    if unknown_lens:
        lens = lenses.unknown_lens(info.width, info.height)
    else:
        lens = lenses.lens_for_video(video, info.width, info.height, profile=profile, focal=focal)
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
