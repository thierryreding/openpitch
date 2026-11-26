# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch footage``: check a folder of recordings before analyzing them."""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

import click


def _when(posix: float | None) -> str:
    if posix is None:
        return "?"
    return _dt.datetime.fromtimestamp(posix).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    m, s = divmod(round(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _table(rows: list[list[str]]) -> list[str]:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in rows]


@click.command("footage")
@click.argument("paths", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--json", "as_json", is_flag=True, help="Print the full result as JSON.")
def footage_cmd(paths: tuple[Path, ...], as_json: bool) -> None:
    """Check the recordings in PATHS (files or folders, searched recursively).

    Shows per recording its mode (resolution, frame rate, codec, FOV and stabilization
    of DJI cameras), when it started and how long it is. Files of one camera that
    continue each other (a camera splits long recordings) are one recording. With two
    or more cameras, recordings are paired by time, and warnings name pairs recorded in
    different modes, recordings without a partner and settings without a lens profile.
    For a recording of several files, the `openpitch join` command that joins them is
    shown; a file made by `openpitch join` stands for its parts, which are not listed as
    recordings of their own. Nothing is written.
    """
    from openpitch.core.video.footage import check_footage, fov_name

    report = check_footage(paths)
    if as_json:
        click.echo(report.model_dump_json(indent=2))
        return
    if not report.files:
        click.echo("no videos found")
    by_path = {f.path: f for f in report.files}
    label = {c.id: c.label for c in report.cameras}
    for cam in report.cameras:
        what = " ".join(x for x in (cam.model, cam.serial and f"serial {cam.serial}") if x)
        click.echo(f"camera {cam.label}" + (f": {what}" if what else ""))
        rows = [["#", "recording", "start", "length", "mode", "codec", "FOV", "stab", "audio"]]
        for i, rec in enumerate(report.recordings):
            if rec.camera != cam.id:
                continue
            first = by_path[rec.files[0]]
            fps = f"{rec.fps:.2f}" if rec.fps else "?"
            stab = {True: "on", False: "off", None: "-"}[rec.stabilization]
            rows.append(
                [
                    str(i),
                    rec.name,
                    _when(rec.start),
                    _duration(rec.duration),
                    f"{rec.width}x{rec.height} {fps}",
                    f"{first.codec} {first.bit_depth or '?'}-bit",
                    fov_name(rec.fov),
                    stab,
                    "yes" if first.audio else "no",
                ]
            )
        for line in _table(rows):
            click.echo(f"  {line}")
        for rec in report.recordings:
            if rec.camera == cam.id and len(rec.files) > 1:
                parts = ", ".join(
                    f"{Path(p).name} ({_duration(by_path[p].duration)})" for p in rec.files
                )
                click.echo(f"  {rec.name}: continuing files {parts}")
                click.echo(f"    join them: {rec.join}")
            if rec.camera == cam.id and rec.parts:
                parts = ", ".join(
                    f"{Path(p).name} ({_duration(by_path[p].duration)})" for p in rec.parts
                )
                click.echo(f"  {rec.name}: joined from {parts} (already joined, not listed)")
        proxies = sum(1 for f in report.files if f.camera == cam.id and f.proxy)
        if proxies:
            click.echo(f"  {proxies} files have the camera's proxy (.LRF) next to them")
        click.echo()
    if report.pairs:
        click.echo("pairs (recordings of two cameras at the same time):")
        rows = [["a", "b", "overlap", "b starts", "from", "differs"]]
        for p in report.pairs:
            a, b = report.recordings[p.a], report.recordings[p.b]
            offset = "?" if p.offset is None else f"{p.offset:+.2f} s"
            rows.append(
                [
                    f"{label[a.camera]}/{a.name}",
                    f"{label[b.camera]}/{b.name}",
                    _duration(p.overlap),
                    offset,
                    p.offset_from or "-",
                    ", ".join(p.differs) or "-",
                ]
            )
        for line in _table(rows):
            click.echo(f"  {line}")
        click.echo()
    if report.warnings:
        click.echo("warnings:")
        for w in report.warnings:
            click.echo(f"  {w.kind}: {w.message}")
    else:
        click.echo("no warnings")
    for path, error in report.errors.items():
        click.echo(f"unreadable: {path}: {error}")
