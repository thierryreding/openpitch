# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch proxy``: make preview proxies for smooth playback in Studio."""

from __future__ import annotations

from pathlib import Path

import click

from openpitch.core.video import load_frame_index
from openpitch.core.video.proxy import PROXY_HEIGHT, find_proxy, make_proxy, proxy_cache_path
from openpitch.core.video.recode import ENCODERS


@click.command("proxy")
@click.argument(
    "videos", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option(
    "--height", default=PROXY_HEIGHT, show_default=True, help="Proxy height (never upscales)."
)
@click.option(
    "--encoder",
    type=click.Choice(ENCODERS),
    default="auto",
    show_default=True,
    help="H.264 encoder.",
)
@click.option(
    "-f", "--force", is_flag=True, help="Make a proxy even if a usable one exists (e.g. an LRF)."
)
def proxy_cmd(videos: tuple[Path, ...], height: int, encoder: str, force: bool) -> None:
    """Make preview proxies of VIDEOS for Studio.

    A proxy is a small H.264 copy (720p, a keyframe every 0.5 s, no audio) with the same
    timeline. Studio plays and scrubs it instead of the original, and still exports clips
    from the original. Proxies go to the cache, by content, so renamed or copied videos
    keep theirs. DJI .LRF files next to the video already are proxies: those videos are
    skipped unless --force is given.
    """
    for video in videos:
        index = load_frame_index(video)
        existing = find_proxy(video, index)
        if existing is not None and not force:
            click.echo(f"{video.name}: has a proxy ({existing.kind}): {existing.path}")
            continue
        with click.progressbar(length=1000, label=video.name, show_eta=True) as bar:
            done = [0]

            def progress(fraction: float, bar=bar, done=done) -> None:
                step = int(fraction * 1000)
                if step > done[0]:
                    bar.update(step - done[0])
                    done[0] = step

            try:
                path = make_proxy(
                    video,
                    output=proxy_cache_path(index.content_hash or ""),
                    height=height,
                    encoder=encoder,
                    progress=progress,
                )
            except KeyboardInterrupt:
                click.echo()
                raise click.ClickException(
                    f"cancelled, no proxy written for {video.name}"
                ) from None
            except (ValueError, OSError) as e:
                raise click.ClickException(f"{video.name}: {e}") from e
        click.echo(f"{video.name}: {path}")
