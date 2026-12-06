# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch detect``: detect players and the ball, write an analysis file."""

from __future__ import annotations

from pathlib import Path

import click

from openpitch.core.detect.base import DetectorSpec
from openpitch.core.detect.tiling import TileSpec


@click.command("detect")
@click.argument("video", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Analysis file (default: <video>.analysis.jsonl next to the video).",
)
@click.option(
    "--weights",
    default=DetectorSpec().weights,
    show_default=True,
    help="Model weights: the name of weights trained with `openpitch train`, a known"
    " model name (downloaded to the cache), or a file.",
)
@click.option("--imgsz", default=DetectorSpec().imgsz, show_default=True, help="Network size.")
@click.option(
    "--conf", default=DetectorSpec().conf, show_default=True, help="Min confidence of people."
)
@click.option(
    "--ball-conf",
    default=DetectorSpec().class_conf["ball"],
    show_default=True,
    help="Min confidence of the ball (low: 'openpitch track' picks the real one).",
)
@click.option(
    "--tile",
    "tile_size",
    default=TileSpec().size,
    show_default=True,
    help="Tile size in source pixels; 0 runs whole frames only (fast, misses small players).",
)
@click.option(
    "--overlap", default=TileSpec().overlap, show_default=True, help="Tile overlap in pixels."
)
@click.option("--stride", default=1, show_default=True, help="Analyze every n-th frame.")
@click.option("--start", default=0.0, help="Start time in seconds.")
@click.option("--duration", type=float, help="Seconds to analyze (default: to the end).")
@click.option("--device", default="auto", show_default=True, help="auto, cpu, cuda:0, ...")
@click.option("--batch", default=DetectorSpec().batch, show_default=True, help="Images per call.")
@click.option("--backend", default="ultralytics", show_default=True, help="Detector backend.")
@click.option(
    "--periods",
    type=click.Choice(["none", "auto"]),
    default="none",
    show_default=True,
    help="auto: only the playing time marked in Studio (Clips > Mark as playing time)."
    " Off by default, so that the same command always continues a run.",
)
@click.option(
    "--tile-area",
    type=click.Choice(["none", "auto"]),
    default="none",
    show_default=True,
    help="auto: tile only the pitch area drawn in Studio (far players), which on a wide"
    " view needs a third of the tiles. Off by default, so that the same command always"
    " continues a run.",
)
def detect_cmd(
    video: Path,
    output: Path | None,
    weights: str,
    imgsz: int,
    conf: float,
    ball_conf: float,
    tile_size: int,
    overlap: int,
    stride: int,
    start: float,
    duration: float | None,
    device: str,
    batch: int,
    backend: str,
    periods: str,
    tile_area: str,
) -> None:
    """Detect people and the ball in VIDEO and write them to an analysis file.

    Frames are decoded at full resolution and cut into overlapping tiles, so distant
    players are seen at full size. Each frame is written as soon as it is done: run the
    same command again to continue an interrupted run.
    """
    from openpitch.core.detect.run import detect_video
    from openpitch.core.schema.annotations import periods_of
    from openpitch.core.video import load_frame_index

    spec = DetectorSpec(
        backend=backend,
        weights=weights,
        imgsz=imgsz,
        conf=conf,
        class_conf={"ball": ball_conf},
        device=device,
        batch=batch,
    )
    index = load_frame_index(video)
    area = None
    if tile_area == "auto" and tile_size > 0:
        from openpitch.core.schema.annotations import pitch_area

        area = pitch_area(index.content_hash or "", video)
        click.echo(f"tiles over the pitch area ({len(area)} points)" if area else "no pitch area")
    tiles = (
        TileSpec(
            size=tile_size,
            overlap=overlap,
            area=tuple(tuple(p) for p in area) if area else None,
        )
        if tile_size > 0
        else None
    )
    first = index.frame_at(index.pts_of(0) + index.pts_from_seconds(start))
    end = None
    if duration is not None:
        t_end = index.pts_of(0) + index.pts_from_seconds(start + duration)
        end = len(index) if t_end >= index.end_pts else index.boundary(t_end)

    spans = periods_of(index.content_hash or "", video) if periods == "auto" else []
    if periods == "auto":
        click.echo(f"playing time: {len(spans)} periods" if spans else "no playing time marked")

    with click.progressbar(length=1000, label=video.name, show_eta=True) as bar:
        done = [0]

        def progress(fraction: float) -> None:
            step = int(fraction * 1000)
            if step > done[0]:
                bar.update(step - done[0])
                done[0] = step

        try:
            result = detect_video(
                video,
                output,
                detector=spec,
                tiles=tiles,
                stride=stride,
                start=first,
                end=end,
                periods=spans or None,
                progress=progress,
            )
        except KeyboardInterrupt:
            click.echo()
            raise click.ClickException("interrupted; run the same command to continue") from None
        except (ValueError, OSError, RuntimeError) as e:
            raise click.ClickException(str(e)) from e
    resumed = " (continued)" if result.resumed else ""
    click.echo(
        f"{result.output}: {result.frames} frames{resumed}, {result.detections} detections,"
        f" {result.seconds:.1f} s ({result.fps:.1f} frames/s)"
    )
