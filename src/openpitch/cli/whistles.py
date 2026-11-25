# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch whistles``: referee whistles in the audio, and the playing time."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click


def _clock(seconds: float) -> str:
    m, s = divmod(seconds, 60)
    return f"{int(m):02d}:{s:06.3f}"


@click.command("whistles")
@click.argument(
    "videos", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option(
    "--all", "show_all", is_flag=True, help="List every whistle-like sound, not only the referee's."
)
@click.option("--json", "as_json", is_flag=True, help="Print the results as JSON.")
@click.option(
    "--apply",
    is_flag=True,
    help="Save the suggested playing time to the videos' annotations as suggestions, which"
    " Studio shows to confirm, adjust or delete. Running it again replaces only"
    " suggestions nobody reviewed.",
)
def whistles_cmd(videos: tuple[Path, ...], show_all: bool, as_json: bool, apply: bool) -> None:
    """Find referee whistles in the audio of VIDEOS and suggest the playing time.

    Give all files of a match in order (a camera's split files and the halves): files
    that continue each other are joined by their creation time, and a gap between
    recordings is a break. Ends of halves (long whistles) are found more reliably than
    kick-offs; check the suggestion in Studio.

    Every video's whistles are saved to its whistles file (<video>.whistles.jsonl next
    to it, or in the user data directory), replacing an earlier one: Studio draws them
    on the timeline.
    """
    from openpitch.core.events.whistles import (
        apply_periods,
        referee_whistles,
        save_whistles,
        suggest_periods,
        whistles_in_video,
    )

    recordings = []
    for video in videos:
        with click.progressbar(length=1000, label=video.name, file=sys.stderr) as bar:
            done = [0]

            def progress(fraction: float, bar=bar, done=done) -> None:
                step = int(fraction * 1000)
                if step > done[0]:
                    bar.update(step - done[0])
                    done[0] = step

            try:
                recordings.append(whistles_in_video(video, progress=progress))
            except (ValueError, OSError) as e:
                raise click.ClickException(f"{video}: {e}") from e
    suggestions, pitch = suggest_periods(recordings)
    marked = [referee_whistles(r.whistles, pitch) for r in recordings]
    saved = []
    for r in recordings:
        try:
            saved.append(save_whistles(r, pitch))
        except OSError as e:
            raise click.ClickException(f"{r.path}: cannot write the whistles file: {e}") from e

    if as_json:
        click.echo(
            json.dumps(
                {
                    "referee_pitch": pitch,
                    "recordings": [
                        {
                            "path": r.path,
                            "duration": r.duration,
                            "whistles_file": str(path),
                            "whistles": [w.model_dump() for w in ws if show_all or w.referee],
                        }
                        for r, ws, path in zip(recordings, marked, saved, strict=True)
                    ],
                    "periods": [s.model_dump() for s in suggestions],
                },
                indent=2,
            )
        )
    else:
        click.echo(
            f"referee whistle pitch: {pitch:.0f} Hz" if pitch else "referee pitch: not found"
        )
        for r, ws, path in zip(recordings, marked, saved, strict=True):
            shown = [w for w in ws if show_all or w.referee]
            click.echo(f"{Path(r.path).name}: {len(shown)} whistles (saved to {path})")
            for w in shown:
                tag = "referee" if w.referee else "other"
                click.echo(
                    f"  {_clock(w.start)}  {w.seconds:4.2f} s  {w.kind:5s}  {w.pitch:5.0f} Hz"
                    f"  {w.peak:4.1f} dB  {tag}"
                )
        click.echo("suggested playing time:" if suggestions else "no playing time found")
        for s in suggestions:
            click.echo(
                f"  half {s.half + 1}: {Path(s.path).name} {_clock(s.start)} ({s.start_from})"
                f" to {_clock(s.end)} ({s.end_from}), confidence {s.confidence:.1f}"
            )
    if apply and suggestions:
        for path, seeded in apply_periods(suggestions):
            kept = seeded.kept_reviewed + seeded.kept_rejected
            click.echo(
                f"{path}: {seeded.added} suggested, {seeded.replaced} replaced,"
                f" {kept} left as reviewed",
                err=as_json,
            )
