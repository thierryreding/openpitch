# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch join``: join the files of a split recording into one, by stream copy."""

from __future__ import annotations

from pathlib import Path

import click


def _duration(seconds: float) -> str:
    m, s = divmod(round(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


@click.command("join")
@click.argument(
    "files", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option(
    "-o",
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Output file (default: <camera folder>-<YYYYMMDD-HHMM>.mp4 in the folder above"
    " the camera folder).",
)
@click.option("-f", "--force", is_flag=True, help="Join even if the files do not seem to continue.")
@click.option("--no-proxy", is_flag=True, help="Do not join the camera proxies (.LRF).")
@click.option(
    "--remove-parts",
    is_flag=True,
    help="Then delete the parts and their proxies, once the joined file is checked to hold"
    " all of them. Given a joined file alone: only that.",
)
@click.option("-y", "--yes", is_flag=True, help="Do not ask before deleting the parts.")
def join_cmd(
    files: tuple[Path, ...],
    output: Path | None,
    force: bool,
    no_proxy: bool,
    remove_parts: bool,
    yes: bool,
) -> None:
    """Join FILES, the parts of one recording that the camera split, into one file.

    FILES are given in order. A single file is joined with the files in its folder that
    continue its recording (see `openpitch footage`). Nothing is re-encoded: video and
    audio are copied, with the timestamps of each part moved to follow the previous
    one. The camera's data tracks (DJI: exposure, camera clock, debug data) go into a
    sidecar, <joined file>.camdata, which belongs to the archive and is not shared. The
    camera proxies (.LRF) are joined too when every part has one, and the parts'
    annotations (pitch area, events) are carried over. The joined file records its
    parts (its lineage), so times map back to them. An existing output is never
    overwritten.

    The joined file goes to the folder above the camera folder, named after it and the
    time the recording started: the parts in Links/ become Links-20261212-1628.mp4.
    With --remove-parts the joined file is the archive (docs/decisions/0036): the parts
    are deleted once their fingerprints match its lineage, it and its sidecar hold
    every packet joined from them and it reads to its end.
    """
    from openpitch.core.video.join import JoinError, find_parts, join

    parts = list(files)
    if len(parts) == 1 and remove_parts and _is_joined(parts[0]):
        _remove(parts[0], yes)
        return
    if len(parts) == 1:
        parts = find_parts(parts[0])
        if len(parts) == 1:
            raise click.ClickException(f"no file in its folder continues {files[0].name}")
    click.echo("joining " + ", ".join(p.name for p in parts))
    with click.progressbar(length=1000, label="join", show_eta=True) as bar:
        done = [0]

        def progress(fraction: float) -> None:
            step = int(fraction * 1000)
            if step > done[0]:
                bar.update(step - done[0])
                done[0] = step

        try:
            result = join(parts, output, force=force, proxy=not no_proxy, progress=progress)
        except KeyboardInterrupt:
            click.echo()
            raise click.ClickException("cancelled, no output written") from None
        except JoinError as e:
            click.echo()
            if e.problems:
                raise click.ClickException(
                    "the files do not continue each other (--force joins them anyway):\n  "
                    + "\n  ".join(e.problems)
                ) from e
            raise click.ClickException(str(e)) from e
        except (ValueError, OSError) as e:
            click.echo()
            raise click.ClickException(str(e)) from e
    for problem in result.forced:
        click.echo(f"forced: {problem}")
    for part in result.parts:
        click.echo(
            f"  {Path(part.path).name}: from {_duration(part.start_s)},"
            f" {_duration(part.duration_s)}, {part.frames} frames"
        )
    speed = result.output_bytes / 1e6 / max(result.seconds, 1e-9)
    click.echo(
        f"{result.output}: {_duration(result.duration_s)}, {result.frames} frames,"
        f" {result.output_bytes / 1e9:.2f} GB in {result.seconds:.0f} s ({speed:.0f} MB/s)"
    )
    click.echo(f"  copied: {', '.join(result.tracks)}")
    if result.dropped:
        click.echo(f"  left out: {', '.join(result.dropped)}")
    if result.proxy:
        click.echo(f"  proxy: {result.proxy}")
    elif result.proxy_note:
        click.echo(f"  no proxy: {result.proxy_note}")
    carried = result.annotations
    if carried is not None and carried.path:
        click.echo(
            f"  annotations: {carried.views} views and {carried.events} events from"
            f" {', '.join(Path(s).name for s in carried.sources)} -> {carried.path}"
        )
    elif carried is not None and carried.note:
        click.echo(f"  annotations: {carried.note}")
    if result.camdata:
        held = ", ".join(result.camdata_tracks) or "no data tracks, the parts' tags"
        click.echo(f"  camera data: {held} -> {result.camdata}")
    if remove_parts:
        _remove(Path(result.output), yes)


def _is_joined(path: Path) -> bool:
    from openpitch.core.video.probe import probe

    steps = probe(path).provenance
    return bool(steps) and steps[-1].op == "join"


def _remove(joined: Path, yes: bool) -> None:
    from openpitch.core.video.join import JoinError, delete_parts, remove_parts

    click.echo(f"checking {joined.name} against its parts")
    try:
        check = remove_parts(joined, dry_run=True)
    except JoinError as e:
        raise click.ClickException(f"parts kept: {e}") from e
    present = [p for p in check.parts if p.paths]
    if not present:
        click.echo("  the parts are gone already")
        return
    for p in check.parts:
        what = ", ".join(Path(f).name for f in p.paths) if p.paths else "gone already"
        click.echo(f"  {p.file_name}: {what}")
    size = f"{check.bytes / 1e9:.1f} GB"
    if not yes and not click.confirm(f"delete {len(present)} parts ({size})?", default=False):
        click.echo("parts kept")
        return
    try:
        done = delete_parts(check)
    except (JoinError, OSError) as e:
        raise click.ClickException(f"parts kept: {e}") from e
    click.echo(f"deleted {sum(len(p.paths) for p in done.parts)} files ({size})")
    for folder in done.folders:
        click.echo(f"  removed the empty folder {folder}")
