# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch clip``: export clips by stream copy, keyframe-snapped."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import click

from openpitch.core.video import load_frame_index
from openpitch.core.video.clip import (
    EXTENSIONS,
    ClipResult,
    default_output,
    export_clip,
    parse_range,
    plan_clip,
    pts_at,
)


def _fmt_s(seconds: float) -> str:
    # Round to milliseconds first, so 299.9999 s shows as 5:00.000, not 4:60.000.
    m, ms = divmod(round(seconds * 1000), 60_000)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{ms / 1000:06.3f}" if h else f"{m}:{ms / 1000:06.3f}"


def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    raise AssertionError


def _summary(r: ClipResult, marked: tuple[float, float]) -> str:
    extra = ", +1 keyframe for open GOP" if r.extra_keyframe else ""
    return (
        f"{Path(r.output).name}: {_fmt_s(r.start_s)}-{_fmt_s(r.end_s)}"
        f" (marked {_fmt_s(marked[0])}-{_fmt_s(marked[1])}), {r.frames} frames{extra},"
        f" audio {r.audio}, {_fmt_bytes(r.output_bytes)}"
    )


@click.command("clip")
@click.argument(
    "video", required=False, type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.argument("ranges", nargs=-1)
@click.option(
    "--clip",
    "clip_names",
    multiple=True,
    help="A clip marked in Studio instead of a range: its title, number in time order or"
    " the start of its id. Repeat for several. A clip of a panorama with a camera path is"
    " rendered through it.",
)
@click.option(
    "--no-render",
    is_flag=True,
    help="Copy clips with a camera path like the others, the whole panorama.",
)
@click.option(
    "--size",
    default="1920x1080",
    show_default=True,
    help="Picture size WIDTHxHEIGHT of clips rendered through their camera path.",
)
@click.option(
    "-o",
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Output file (single range only). The extension picks the container: "
    + ", ".join(EXTENSIONS)
    + ".",
)
@click.option(
    "-d",
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    help="Directory for outputs (default: next to VIDEO).",
)
@click.option(
    "--period",
    "period_numbers",
    multiple=True,
    type=click.IntRange(min=1),
    help="Export playing time N (1, 2, ... in time order) instead of a range: a game of a"
    " tournament day's recording. Repeat for several.",
)
@click.option(
    "--no-carry",
    is_flag=True,
    help="Export the video alone. By default the recording's view, events, analyses,"
    " colour samples, labels and camera motion inside the range are copied onto it.",
)
@click.option(
    "--carry",
    "carry_onto",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Copy the data of the recording FILE was exported from onto FILE, which was"
    " exported earlier (also a recode of an export). The recording's files are looked for"
    " next to FILE, or next to VIDEO when given.",
)
@click.option("--no-audio", is_flag=True, help="Leave out the audio track.")
@click.option("-n", "--dry-run", is_flag=True, help="Only show the snapped ranges.")
@click.option(
    "-f",
    "--force",
    is_flag=True,
    help="Overwrite existing outputs, and the data carried onto them (a person's files,"
    " annotations and labels, are kept under another name).",
)
def clip_cmd(
    video: Path | None,
    ranges: tuple[str, ...],
    clip_names: tuple[str, ...],
    period_numbers: tuple[int, ...],
    no_carry: bool,
    carry_onto: Path | None,
    no_render: bool,
    size: str,
    output: Path | None,
    output_dir: Path | None,
    no_audio: bool,
    dry_run: bool,
    force: bool,
) -> None:
    """Export RANGES of VIDEO as clips, without re-encoding.

    Each range is START-END in seconds from the start of the video: SS, MM:SS or
    H:MM:SS, with optional decimals (e.g. 1:23-1:45.5). END is exclusive. Clips are
    stream copies, so they start at the keyframe at or before START and end at the
    keyframe at or after END: nothing marked is cut off, and a clip may be up to one
    keyframe interval longer on each side. Each output is named
    <video>_<HHMMSS>-<HHMMSS>.<ext> unless -o is given.

    With --clip, clips marked in Studio are exported. Those of a panorama with a camera
    path are rendered through it as a normal video (H.264, --size), over the same
    keyframe-snapped range. With --period, playing time is: one file per game.

    Each exported file gets the recording's data for its range, as its own files: the
    pitch area, calibration and field, the teams (named as in that playing time), the
    events and team marks, and the detections, tracks, colour samples, labels and
    camera motion, moved to its timeline. Nothing needs detecting again.
    """
    if carry_onto is not None:
        if ranges or clip_names or period_numbers:
            raise click.UsageError("--carry takes no ranges, --clip or --period")
        _carry(carry_onto, video, force=force)
        return
    if video is None:
        raise click.UsageError("missing argument VIDEO")
    given = sum(bool(x) for x in (ranges, clip_names, period_numbers))
    if given != 1:
        raise click.UsageError("give RANGES, --clip or --period (one of them)")
    if len(ranges) + len(clip_names) + len(period_numbers) > 1 and output is not None:
        raise click.UsageError("-o/--output works with a single range; use --output-dir")
    if clip_names:
        _export_marked(
            video,
            clip_names,
            output,
            output_dir,
            no_audio,
            dry_run,
            force,
            no_render,
            size,
            carry=not no_carry,
        )
        return
    if output is not None and len(ranges) > 1:
        raise click.UsageError("-o/--output works with a single range; use --output-dir")
    if output is not None and output_dir is not None:
        raise click.UsageError("use either -o/--output or --output-dir")
    try:
        index = load_frame_index(video)
    except (ValueError, OSError) as e:
        raise click.ClickException(str(e)) from e
    except Exception as e:  # PyAV/ffmpeg errors on unreadable files
        raise click.ClickException(f"{video}: {e}") from e

    if period_numbers:
        marked = _period_ranges(video, index, period_numbers)
    else:
        try:
            marked = [parse_range(r) for r in ranges]
        except ValueError as e:
            raise click.BadParameter(str(e), param_hint="RANGES") from e

    length = index.seconds(index.end_pts - index.pts_of(0))
    jobs = []
    for start, end in marked:
        if start >= length:
            raise click.ClickException(
                f"{_fmt_s(start)}-{_fmt_s(end)} starts after the end of the video"
                f" ({_fmt_s(length)})"
            )
        pts_in, pts_out = pts_at(index, start), pts_at(index, end)
        try:
            plan = plan_clip(index, pts_in, pts_out)
        except ValueError as e:
            raise click.ClickException(f"{_fmt_s(start)}-{_fmt_s(end)}: {e}") from e
        dst = output or default_output(video, start, end, output_dir)
        jobs.append((pts_in, pts_out, (float(start), float(end)), plan, dst))

    if dry_run:
        first = index.pts_of(0)
        for _, _, (start, end), plan, dst in jobs:
            a, b = index.seconds(plan.pts_in - first), index.seconds(plan.pts_out - first)
            click.echo(
                f"{dst.name}: {_fmt_s(a)}-{_fmt_s(b)} (marked {_fmt_s(start)}-{_fmt_s(end)}),"
                f" frames {plan.snapped.start}-{plan.snapped.end}"
            )
        return

    names = [dst for *_, dst in jobs]
    if len(set(names)) != len(names):
        raise click.UsageError(
            "two ranges give the same output name; export them one by one with -o"
        )
    existing = [str(dst) for dst in names if dst.exists()]
    if existing and not force:
        raise click.ClickException(
            "output exists (use --force to overwrite): " + ", ".join(existing)
        )
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    for pts_in, pts_out, marked_s, _, dst in jobs:
        with click.progressbar(length=1000, label=dst.name, file=None) as bar:
            done = [0]

            def progress(fraction: float, bar=bar, done=done) -> None:
                step = int(fraction * 1000)
                if step > done[0]:
                    bar.update(step - done[0])
                    done[0] = step

            try:
                result = export_clip(
                    video, dst, pts_in, pts_out, index=index, audio=not no_audio, progress=progress
                )
            except KeyboardInterrupt:
                click.echo()
                raise click.ClickException(f"cancelled, no output written for {dst.name}") from None
            except (ValueError, OSError) as e:
                raise click.ClickException(f"{dst.name}: {e}") from e
        click.echo(_summary(result, marked_s))
        if not no_carry:
            _carry(dst, video, force=force, source_hash=index.content_hash)


def _period_ranges(video: Path, index, numbers: tuple[int, ...]) -> list[tuple]:
    """Playing times ``numbers`` (1-based, time order) as ranges in seconds."""
    from openpitch.core.fingerprint import fingerprint
    from openpitch.core.schema.annotations import periods_of

    spans = periods_of(index.content_hash or fingerprint(video), video)
    if not spans:
        raise click.ClickException(f"{video.name} has no playing time marked")
    first = index.pts_of(0)
    out = []
    for n in numbers:
        if n > len(spans):
            raise click.ClickException(f"no playing time {n} ({len(spans)} marked)")
        start, end = spans[n - 1]
        out.append(
            (
                Fraction(index.seconds(start - first)).limit_denominator(1_000_000),
                Fraction(index.seconds(end - first)).limit_denominator(1_000_000),
            )
        )
    return out


def _carry(
    target: Path, video: Path | None, *, force: bool, source_hash: str | None = None
) -> None:
    """Copy the recording's data onto ``target`` and say what was written."""
    from openpitch.core.video.carry import CarryError, carry

    bar, progress = _progress_bar(f"{target.name}: carrying data")
    try:
        with bar:
            result = carry(target, video, source_hash=source_hash, force=force, progress=progress)
    except CarryError as e:
        raise click.ClickException(str(e)) from e
    except KeyboardInterrupt:
        click.echo()
        raise click.ClickException("cancelled; the data written so far is kept") from None
    for f in result.files:
        click.echo(f"  {f.kind}: {Path(f.path).name} ({f.summary})")
    for note in result.notes:
        click.echo(f"  {note}")
    if result.empty and not result.notes:
        click.echo("  no data of the recording found to carry")


def _progress_bar(label: str):
    bar = click.progressbar(length=1000, label=label, file=None)
    done = [0]

    def progress(fraction: float) -> None:
        step = int(fraction * 1000)
        if step > done[0]:
            bar.update(step - done[0])
            done[0] = step

    return bar, progress


def _export_marked(
    video: Path,
    names: tuple[str, ...],
    output: Path | None,
    output_dir: Path | None,
    no_audio: bool,
    dry_run: bool,
    force: bool,
    no_render: bool,
    size: str,
    carry: bool = True,
) -> None:
    """``--clip``: export clips from the video's annotations, rendering those with a
    camera path."""
    from openpitch.cli.view import _size
    from openpitch.core.fingerprint import fingerprint
    from openpitch.core.schema.annotations import Annotations, find_annotations, find_clip
    from openpitch.core.schema.annotations import clips as clip_events
    from openpitch.core.stitch.camerapath import fits
    from openpitch.core.stitch.render import RenderSettings, render_clip
    from openpitch.core.stitch.view import find_layout

    width, height = _size(size)
    index = load_frame_index(video)
    found = find_annotations(index.content_hash or fingerprint(video), video)
    if found is None:
        raise click.ClickException(f"{video.name} has no clips (no annotations file)")
    events = clip_events(Annotations.load(found))
    chosen = []
    for name in names:
        event = find_clip(events, name)
        if event is None:
            raise click.ClickException(f"no clip {name!r} ({len(events)} clips)")
        chosen.append(event)
    layout = find_layout(video) if not no_render else None
    first = index.pts_of(0)
    settings = RenderSettings(width=width, height=height, audio=not no_audio)
    for event in chosen:
        start, end = index.seconds(event.pts_start - first), index.seconds(event.pts_end - first)
        dst = output or default_output(video, start, end, output_dir)
        path = event.camera_path if layout is not None else None
        plan = plan_clip(index, event.pts_start, event.pts_end)
        a, b = index.seconds(plan.pts_in - first), index.seconds(plan.pts_out - first)
        how = "rendered through its camera path" if path is not None else "copied"
        if dry_run:
            click.echo(f"{dst.name}: {_fmt_s(a)}-{_fmt_s(b)}, {how}")
            continue
        if dst.exists() and not force:
            raise click.ClickException(f"output exists (use --force to overwrite): {dst}")
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
        if path is not None and fits(path, layout) is False:
            click.echo(
                f"{dst.name}: the camera path was made for another stitch of the panorama;"
                " it may look elsewhere than intended"
            )
        bar, progress = _progress_bar(dst.name)
        with bar:
            try:
                if path is None:
                    result = export_clip(
                        video,
                        dst,
                        event.pts_start,
                        event.pts_end,
                        index=index,
                        audio=not no_audio,
                        progress=progress,
                    )
                else:
                    result = render_clip(
                        video,
                        dst,
                        event.pts_start,
                        event.pts_end,
                        path,
                        settings,
                        layout=layout,
                        index=index,
                        progress=progress,
                    )
            except KeyboardInterrupt:
                click.echo()
                raise click.ClickException(f"cancelled, no output written for {dst.name}") from None
            except (ValueError, OSError) as e:
                raise click.ClickException(f"{dst.name}: {e}") from e
        if path is None:
            click.echo(_summary(result, (start, end)))
            if carry:
                _carry(dst, video, force=force, source_hash=index.content_hash)
        else:
            click.echo(
                f"{dst.name}: {_fmt_s(a)}-{_fmt_s(b)} rendered, {result.frames} frames"
                f" {result.width}x{result.height} at {result.fps:.1f} frames/s ({result.encoder},"
                f" maps {result.maps}), audio {result.audio}, {_fmt_bytes(result.output_bytes)}"
            )
