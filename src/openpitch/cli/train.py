# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch train``: fine-tune the detector on labeled and tracked recordings
(docs/decisions/0027)."""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

import click

_VIDEO = click.Path(exists=True, dir_okay=False, path_type=Path)


def _progress_bar(label: str):
    bar = click.progressbar(length=1000, label=label, file=None)
    done = [0]

    def progress(fraction: float) -> None:
        step = int(fraction * 1000)
        if step > done[0]:
            bar.update(step - done[0])
            done[0] = step

    return bar, progress


def _counts(counts: dict[str, int]) -> str:
    order = ("manual", "verified", "tracker", "no_ball", "rejected")
    parts = [f"{counts[k]} {k.replace('_', ' ')}" for k in order if counts.get(k)]
    return ", ".join(parts) or "nothing"


def _echo_summary(summary: dict, names: dict[str, str]) -> None:
    for v in summary["videos"]:
        cam = v["camera"]
        mode = " ".join(
            str(x)
            for x in (
                cam.get("model"),
                cam.get("fov"),
                "stab" if cam.get("stabilization") else None,
                f"{cam['width']}x{cam['height']}",
            )
            if x
        )
        role = "held out" if v["role"] == "hold_out" else "train"
        far = f", far ball {v['far_ball']:.0f} px" if v.get("far_ball") else ""
        click.echo(f"{names.get(v['content_hash'], v['content_hash'])} ({role}, {mode}{far}):")
        click.echo(f"  {_counts(v['counts'])}")
        for note in v.get("notes", []):
            click.echo(f"  {note}")
    click.echo(
        f"{summary['items']} tiles ({summary['train']} train, {summary['val']} validation,"
        f" {summary['shrunk']} scaled down): {summary['balls']} balls, {summary['people']} people"
    )


def _pct(x: float) -> str:
    return f"{x:.0%}"


def _echo_scores(scores, names: dict[str, str]) -> None:
    for s in scores:
        click.echo(f"held out {names.get(s.content_hash, s.content_hash)}:")
        for label, r in (("base", s.base), ("trained", s.trained)):
            click.echo(
                f"  {label:8s} ball among candidates {_pct(r['detector_recall'])},"
                f" most confident on it {_pct(r['top_recall'])},"
                f" confidence on it {r['mean_conf_on_ball']:.2f},"
                f" false alarms {r['false_alarms']}/{r['without_ball']}"
                f" ({r['frames']} frames)"
            )


@click.command("train")
@click.argument("videos", nargs=-1, required=True, type=_VIDEO)
@click.option(
    "--hold-out",
    "hold_out",
    multiple=True,
    type=_VIDEO,
    help="A recording to score on, not train on (repeat). Hold out whole recordings,"
    " e.g. a whole day or a camera, to see how the weights do on what they never saw.",
)
@click.option("--name", help="Name of the trained weights (default: ball-<date>-<time>).")
@click.option("--base", default="yolo26m.pt", show_default=True, help="Weights to start from.")
@click.option("--epochs", default=30, show_default=True, type=click.IntRange(min=1))
@click.option("--batch", default=8, show_default=True, type=click.IntRange(min=1))
@click.option("--device", default="auto", show_default=True)
@click.option(
    "--conf",
    default=0.35,
    show_default=True,
    type=click.FloatRange(0, 1),
    help="The tracker's chosen ball counts as a label from this confidence.",
)
@click.option(
    "--per-second",
    default=1.0,
    show_default=True,
    type=click.FloatRange(min=0),
    help="At most this many of the tracker's balls per second of play (0: none).",
)
@click.option(
    "--keep-images", is_flag=True, help="Keep the training pictures in the cache afterwards."
)
@click.option(
    "--dry-run", is_flag=True, help="Build the training set and say what is in it; train nothing."
)
@click.option("--json", "as_json", is_flag=True, help="Print the result as JSON.")
@click.option("-f", "--force", is_flag=True, help="Replace weights of the same name.")
def train_cmd(
    videos: tuple[Path, ...],
    hold_out: tuple[Path, ...],
    name: str | None,
    base: str,
    epochs: int,
    batch: int,
    device: str,
    conf: float,
    per_second: float,
    keep_images: bool,
    dry_run: bool,
    as_json: bool,
    force: bool,
) -> None:
    """Fine-tune the detector on VIDEOS: their hand labels, their tracker's confident
    balls, the frames labeled without a ball and the candidates rejected in the review
    (docs/decisions/0027).

    Each video needs a tracked analysis (Track players); labels are optional. Pictures
    are cut into the cache while training runs, and deleted afterwards. The weights go
    to the user data directory as NAME.pt, with a model card NAME.json, and are used
    with `openpitch detect --weights NAME`. Held-out recordings are detected with the
    base and the new weights on their labeled frames, and both are scored.

    Training needs the gpu extra and takes hours. Try --dry-run first: it says what the
    training set would hold, without a GPU.
    """
    from openpitch.core.train.manifest import SetError, SetSettings, build_set

    set_settings = SetSettings(conf=conf, per_second=per_second)
    names = {}
    from openpitch.core.video import load_frame_index

    for v in (*videos, *hold_out):
        names[load_frame_index(v).content_hash] = v.name

    if dry_run:
        bar, progress = _progress_bar("reading analyses")
        try:
            with bar:
                ts = build_set(list(videos), list(hold_out), set_settings, progress=progress)
        except SetError as e:
            raise click.ClickException(str(e)) from e
        summary = ts.summary()
        if as_json:
            click.echo(json.dumps(summary, indent=2))
        else:
            _echo_summary(summary, names)
        return

    from openpitch.core.train.run import TrainSettings, check_name, train_detector

    name = name or _dt.datetime.now().strftime("ball-%Y%m%d-%H%M")
    try:
        check_name(name)
    except ValueError as e:
        raise click.BadParameter(str(e), param_hint="--name") from e
    settings = TrainSettings(base=base, epochs=epochs, batch=batch, device=device)
    bar, progress = _progress_bar(f"training {name}")
    try:
        with bar:
            result = train_detector(
                [str(v) for v in videos],
                [str(v) for v in hold_out],
                name,
                set_settings=set_settings,
                settings=settings,
                keep_images=keep_images,
                force=force,
                progress=progress,
            )
    except (SetError, ValueError, FileExistsError, RuntimeError) as e:
        raise click.ClickException(str(e)) from e
    except KeyboardInterrupt:
        click.echo()
        raise click.ClickException("cancelled; no weights kept") from None
    if as_json:
        click.echo(result.model_dump_json(indent=2))
        return
    _echo_summary(result.summary, names)
    _echo_scores(result.scores, names)
    click.echo(f"weights: {result.weights}")
    click.echo(f"model card: {result.card}")
    if result.images:
        click.echo(f"pictures kept in {result.images}")
    click.echo(f"use them with: openpitch detect VIDEO --weights {result.name}")
