# SPDX-License-Identifier: GPL-3.0-or-later
"""Training the detector, scoring it on held-out recordings, and keeping the result
(docs/decisions/0027).

``train_detector`` is a job (``progress``, ``cancel``):

1. build the training set (``manifest``) and save its manifest in the user data
   directory, ``training/<name>.manifest.jsonl``;
2. cut its tiles into the cache (``tiles``);
3. fine-tune the base weights with the detector backend's trainer (0007: Ultralytics,
   imported only there);
4. detect the held-out recordings' labeled frames with the base weights and with the
   new ones, and score both (``openpitch.core.evaluate.score_candidates``);
5. keep the weights as ``models/<name>.pt`` in the user data directory, with a model
   card ``models/<name>.json``; delete the tiles unless kept.

``openpitch detect --weights NAME`` finds weights trained here by name.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from openpitch import __version__
from openpitch.core.train.manifest import (
    ExposureRange,
    SetSettings,
    TrainingSet,
    training_dir,
)

LICENSE = "AGPL-3.0"
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


def trained_dir() -> Path:
    """Where trained weights and their model cards live (user data, never the cache:
    they cannot be rebuilt without the footage)."""
    from openpitch.core.datadir import data_dir

    return data_dir() / "models"


def check_name(name: str) -> str:
    if not _NAME.match(name) or name.endswith(".pt") or name.endswith(".json"):
        raise ValueError(
            f"model name {name!r}: letters, digits, '.', '_' and '-', without an extension"
        )
    return name


def trained_weights(name: str) -> Path | None:
    """The weights trained here under ``name`` (``name`` or ``name.pt``), if any."""
    if not name or "/" in name or "\\" in name:
        return None
    folder = trained_dir()
    for candidate in (folder / name, folder / f"{name}.pt"):
        if candidate.suffix == ".pt" and candidate.is_file():
            return candidate
    return None


class TrainSettings(BaseModel):
    """How the detector is trained. Recorded in the model card."""

    model_config = ConfigDict(frozen=True)

    base: str = "yolo26m.pt"
    epochs: int = 30
    imgsz: int = 1280
    batch: int = 8
    device: str = "auto"


class HeldOut(BaseModel):
    """The scores of one held-out recording, base weights against trained ones."""

    content_hash: str
    base: dict
    trained: dict


class ModelCard(BaseModel):
    type: str = "model-card"
    name: str
    created_at: str = Field(default_factory=_now)
    openpitch_version: str = __version__
    #: The weights' file digest (as the analysis header names weights).
    version: str
    base: str
    license: str = LICENSE
    settings: TrainSettings
    set_settings: SetSettings
    #: The training set's manifest digest; counts of its items by split and reason.
    manifest_digest: str
    counts: dict[str, int]
    #: The camera models and modes the set came from (no serial numbers).
    cameras: list[dict]
    #: The exposure of the recordings trained on (DJI cameras): ranges, and the
    #: settings that changed in any of them.
    exposure: ExposureRange | None = None
    #: Recordings by fingerprint: trained on, held out.
    trained_on: list[str]
    held_out: list[str]
    scores: list[HeldOut] = []
    seconds: float = 0.0
    note: str = (
        "Derived from the base weights (AGPL-3.0). Made from footage that may show "
        "minors; sharing is the owner's decision (docs/decisions/0027)."
    )


def card_path(name: str) -> Path:
    return trained_dir() / f"{name}.json"


def model_card(
    name: str,
    weights: Path,
    ts: TrainingSet,
    settings: TrainSettings,
    scores: list[HeldOut],
    seconds: float,
) -> ModelCard:
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()[:16]
    cameras = []
    for v in ts.header.videos:
        cam = v.camera.model_dump()
        if cam not in cameras:
            cameras.append(cam)
    return ModelCard(
        name=name,
        version=f"sha256:{digest}",
        base=settings.base,
        settings=settings,
        set_settings=ts.header.settings,
        manifest_digest=ts.digest,
        counts=ts.counts(),
        cameras=cameras,
        exposure=ExposureRange.merge(
            [v.exposure for v in ts.header.videos if v.role == "train" and v.exposure]
        ),
        trained_on=[v.content_hash for v in ts.header.videos if v.role == "train"],
        held_out=[v.content_hash for v in ts.header.videos if v.role == "hold_out"],
        scores=scores,
        seconds=seconds,
    )


def list_models() -> list[tuple[Path, ModelCard | None]]:
    """Weights trained here, with their cards (None: no readable card)."""
    folder = trained_dir()
    out = []
    for path in sorted(folder.glob("*.pt")) if folder.is_dir() else []:
        card = None
        with contextlib.suppress(OSError, ValueError):
            card = ModelCard.model_validate_json(card_path(path.stem).read_text())
        out.append((path, card))
    return out


# -- held-out scores --------------------------------------------------------------------


def detect_labeled(
    video: str | os.PathLike[str],
    weights: str,
    *,
    device: str = "auto",
    progress: Callable[[float], None] | None = None,
) -> dict[int, list]:
    """Detect the frames of ``video`` done for the ball in its labels file, with
    ``weights``, as its tracked analysis's detection run did (same tiles and
    settings). Returns frame -> detections."""
    from openpitch.core.detect.base import DetectorSpec, make_detector
    from openpitch.core.detect.run import _records, detect_frame
    from openpitch.core.detect.tiling import TileSpec
    from openpitch.core.schema.analysis import read_header
    from openpitch.core.schema.labels import BALL, Labels, find_labels
    from openpitch.core.train.manifest import tracked_analysis
    from openpitch.core.video import VideoDecoder, load_frame_index

    video = Path(video)
    index = load_frame_index(video)
    labels_path = find_labels(index.content_hash, video)  # type: ignore[arg-type]
    if labels_path is None:
        return {}
    frames = Labels.load(labels_path).done_frames(BALL)
    header = read_header(tracked_analysis(video, index.content_hash))  # type: ignore[arg-type]
    assert header is not None
    params = (header.params.get("detections") or {}).get("params") or header.params
    detector_params = dict(params.get("detector") or {})
    detector_params.update(weights=weights, device=device)
    spec = DetectorSpec.model_validate(detector_params)
    tile_params = params.get("tiles")
    tiles = None
    if tile_params is not None:
        tile_params = dict(tile_params)
        if tile_params.get("area") is not None:
            tile_params["area"] = tuple(tuple(p) for p in tile_params["area"])
        tiles = TileSpec.model_validate(tile_params)
    detector = make_detector(spec)
    out: dict[int, list] = {}
    with VideoDecoder(video, index=index, format=f"{detector.channels}24") as decoder:
        for n, frame in enumerate(frames):
            image = decoder.decode_frame(frame).image
            out[frame] = _records(detect_frame(image, detector, tiles))
            if progress is not None:
                progress((n + 1) / len(frames))
    return out


def score_held_out(
    videos: list[str | os.PathLike[str]],
    base: str,
    trained: Path,
    *,
    device: str = "auto",
    progress: Callable[[float], None] | None = None,
) -> list[HeldOut]:
    from openpitch.core.evaluate import score_candidates
    from openpitch.core.schema.labels import Labels, find_labels
    from openpitch.core.video import load_frame_index

    scores: list[HeldOut] = []
    steps = max(1, 2 * len(videos))
    for n, video in enumerate(videos):
        index = load_frame_index(video)
        labels_path = find_labels(index.content_hash, video)  # type: ignore[arg-type]
        if labels_path is None:
            continue
        labels = Labels.load(labels_path)
        result = {}
        for k, weights in enumerate((base, str(trained))):
            step = 2 * n + k

            def part(f: float, step=step) -> None:
                if progress is not None:
                    progress((step + f) / steps)

            frames = detect_labeled(video, weights, device=device, progress=part)
            result[k] = score_candidates(frames, labels).model_dump()
        scores.append(
            HeldOut(content_hash=index.content_hash or "", base=result[0], trained=result[1])
        )
    return scores


# -- the job ----------------------------------------------------------------------------


class TrainResult(BaseModel):
    name: str
    weights: str
    card: str
    manifest: str
    summary: dict
    scores: list[HeldOut] = []
    images: str | None = None


def train_detector(
    videos: list[str],
    hold_out: list[str],
    name: str,
    *,
    set_settings: SetSettings | None = None,
    settings: TrainSettings | None = None,
    keep_images: bool = False,
    force: bool = False,
    progress: Callable[[float], None] | None = None,
    cancel=None,
) -> TrainResult:
    """Build the set, cut its tiles, train, score on ``hold_out``, keep the weights as
    ``name`` (see the module's docstring). A job."""
    import time

    from openpitch.core.detect.base import trainer
    from openpitch.core.jobs import checked_progress
    from openpitch.core.train.manifest import build_set, save_set
    from openpitch.core.train.tiles import cut_tiles, images_dir, remove_images
    from openpitch.core.video import load_frame_index

    check_name(name)
    settings = settings or TrainSettings()
    target = trained_dir() / f"{name}.pt"
    if target.exists() and not force:
        raise FileExistsError(f"a model named {name!r} exists (force replaces it)")
    report = checked_progress(progress, cancel)
    started = time.monotonic()

    def phase(a: float, b: float):
        return lambda f: report(a + (b - a) * f)

    ts = build_set(videos, hold_out, set_settings, progress=phase(0.0, 0.05), cancel=cancel)
    if not any(i.split == "train" and i.kind == "positive" for i in ts.items):
        raise ValueError("the training set has no ball to learn from")
    manifest = save_set(ts, training_dir() / f"{name}.manifest.jsonl")
    paths = {load_frame_index(v).content_hash: v for v in [*videos, *hold_out]}
    out = images_dir(ts)
    tiles = cut_tiles(ts, paths, out, hwaccel="auto", progress=phase(0.05, 0.2), cancel=cancel)
    try:
        last = trainer()(
            settings.base,
            tiles,
            out,
            epochs=settings.epochs,
            imgsz=settings.imgsz,
            batch=settings.batch,
            device=settings.device,
            progress=phase(0.2, 0.9),
            cancel=cancel,
        )
        trained_dir().mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".partial")
        shutil.copyfile(last, tmp)
        tmp.replace(target)
        scores = score_held_out(
            hold_out, settings.base, target, device=settings.device, progress=phase(0.9, 1.0)
        )
    finally:
        if not keep_images:
            remove_images(out)
    card = model_card(name, target, ts, settings, scores, time.monotonic() - started)
    card_file = card_path(name)
    card_file.write_text(card.model_dump_json(indent=2) + "\n")
    report(1.0)
    return TrainResult(
        name=name,
        weights=str(target),
        card=str(card_file),
        manifest=str(manifest),
        summary=ts.summary(),
        scores=scores,
        images=str(out) if keep_images else None,
    )


# -- what training keeps (docs/decisions/0018) ------------------------------------------


class TrainingFile(BaseModel):
    path: str
    #: ``manifest`` (user data), ``weights``, ``model-card`` (user data), ``pictures``
    #: (the cache: a set's tiles, made again from the videos when needed).
    kind: str
    size: int
    #: For weights: what the model card says (base, counts, held-out recordings).
    note: str | None = None


def _tree_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def pictures_root() -> Path:
    from openpitch.core.cache import cache_dir

    return cache_dir() / "training"


def training_files() -> list[TrainingFile]:
    """Training sets, trained weights and their cards, and kept training pictures."""
    out: list[TrainingFile] = []
    folder = training_dir()
    if folder.is_dir():
        for p in sorted(folder.glob("*.manifest.jsonl")):
            out.append(TrainingFile(path=str(p), kind="manifest", size=p.stat().st_size))
    for p, card in list_models():
        note = None
        if card is not None:
            items = sum(card.counts.values())
            note = f"from {card.base}, {items} tiles, {len(card.held_out)} held out"
        out.append(TrainingFile(path=str(p), kind="weights", size=p.stat().st_size, note=note))
        c = card_path(p.stem)
        if c.exists():
            out.append(TrainingFile(path=str(c), kind="model-card", size=c.stat().st_size))
    root = pictures_root()
    if root.is_dir():
        for p in sorted(root.iterdir()):
            if p.is_dir():
                out.append(TrainingFile(path=str(p), kind="pictures", size=_tree_size(p)))
    return out


def remove_pictures() -> int:
    """Delete every kept training picture (the cache's ``training``); returns bytes."""
    from openpitch.core.train.tiles import remove_images

    total = 0
    for f in training_files():
        if f.kind == "pictures":
            total += f.size
            remove_images(Path(f.path))
    return total
