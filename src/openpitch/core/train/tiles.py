# SPDX-License-Identifier: GPL-3.0-or-later
"""The pictures of a training set: tiles cut from the videos, in the cache
(docs/decisions/0027).

Each item of the manifest becomes a JPEG of its region, scaled to the tile size (never
up), and its boxes in that tile's pixels. Pictures are named by the video's fingerprint
and the frame, never by file name; one that exists already is not cut again, so the
set is rebuilt from the videos when the cache was cleared. They are deleted after
training unless kept.

Needs OpenCV (the ``cv`` extra, or ``gpu``, which brings it).
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from openpitch.core.train.manifest import Item, TrainingSet

JPEG_QUALITY = 95


@dataclass(frozen=True)
class Tile:
    image: Path
    split: str
    width: int
    height: int
    #: ``(cls, x1, y1, x2, y2)`` in the tile's pixels.
    boxes: tuple[tuple[str, float, float, float, float], ...]


def images_dir(ts: TrainingSet) -> Path:
    from openpitch.core.cache import cache_dir

    return cache_dir() / "training" / ts.digest


def _name(item: Item, n: int) -> str:
    digest = item.content_hash.partition(":")[2][:16]
    return f"{digest}_{item.frame:07d}_{n}.jpg"


def tile_boxes(item: Item, tile: int) -> tuple[int, int, float, tuple]:
    """The tile's size and scale, and the item's boxes in its pixels (clipped)."""
    x1, y1, x2, y2 = item.region
    scale = max(1.0, max(x2 - x1, y2 - y1) / tile)
    width, height = round((x2 - x1) / scale), round((y2 - y1) / scale)
    boxes = []
    for b in item.boxes:
        bx1, by1, bx2, by2 = b.bbox
        cx1 = min(max((bx1 - x1) / scale, 0.0), width)
        cy1 = min(max((by1 - y1) / scale, 0.0), height)
        cx2 = min(max((bx2 - x1) / scale, 0.0), width)
        cy2 = min(max((by2 - y1) / scale, 0.0), height)
        if cx2 - cx1 >= 1 and cy2 - cy1 >= 1:
            boxes.append((b.cls, cx1, cy1, cx2, cy2))
    return width, height, scale, tuple(boxes)


def cut_tiles(
    ts: TrainingSet,
    videos: dict[str, str | os.PathLike[str]],
    out: Path | None = None,
    *,
    hwaccel: str | None = None,
    progress: Callable[[float], None] | None = None,
    cancel=None,
) -> list[Tile]:
    """Cut the set's tiles from ``videos`` (fingerprint -> path) into ``out`` (default:
    the cache), ``images/<split>/``. A job: ``progress``, ``cancel``."""
    import cv2

    from openpitch.core.jobs import checked_progress
    from openpitch.core.video import VideoDecoder

    report = checked_progress(progress, cancel)
    out = out or images_dir(ts)
    tile = ts.header.settings.tile
    by_video: dict[str, list[tuple[int, Item]]] = {}
    for n, item in enumerate(ts.items):
        by_video.setdefault(item.content_hash, []).append((n, item))
    missing = [h for h in by_video if h not in videos]
    if missing:
        raise ValueError(f"no video given for {len(missing)} of the set's recordings")
    tiles: list[Tile] = []
    done = 0
    for content_hash, items in by_video.items():
        items.sort(key=lambda x: x[1].frame)
        decoder = None
        try:
            for n, item in items:
                width, height, scale, boxes = tile_boxes(item, tile)
                folder = out / "images" / item.split
                path = folder / _name(item, n)
                if not path.exists():
                    if decoder is None:
                        decoder = VideoDecoder(
                            videos[content_hash], format="bgr24", hwaccel=hwaccel
                        )
                        if decoder.index.content_hash not in (None, content_hash):
                            raise ValueError(f"{videos[content_hash]} is another video")
                    image = decoder.decode_frame(item.frame).image
                    x1, y1, x2, y2 = item.region
                    crop = image[y1:y2, x1:x2]
                    if scale > 1.0:
                        crop = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
                    folder.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_name(path.name + ".partial.jpg")
                    if not cv2.imwrite(str(tmp), crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
                        raise OSError(f"could not write {tmp}")
                    tmp.replace(path)
                tiles.append(Tile(path, item.split, width, height, boxes))
                done += 1
                report(done / len(ts.items))
        finally:
            if decoder is not None:
                decoder.close()
    return tiles


def write_dataset(tiles: list[Tile], out: Path, names: dict[int, str], ids: dict[str, int]) -> Path:
    """YOLO label files next to the tiles' images (``labels/<split>/``), and the dataset
    file naming the base model's classes (``names``, id -> name, so the model keeps its
    head) with ``ids`` mapping OpenPitch classes to them. Returns the dataset file."""
    for t in tiles:
        folder = out / "labels" / t.split
        folder.mkdir(parents=True, exist_ok=True)
        lines = []
        for cls, x1, y1, x2, y2 in t.boxes:
            if cls not in ids:
                continue
            cx, cy = (x1 + x2) / 2 / t.width, (y1 + y2) / 2 / t.height
            w, h = (x2 - x1) / t.width, (y2 - y1) / t.height
            lines.append(f"{ids[cls]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        (folder / (t.image.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
    splits = {t.split for t in tiles}
    val = "images/val" if "val" in splits else "images/train"
    text = [f"path: {out.as_posix()}", "train: images/train", f"val: {val}", "names:"]
    text += [f"  {i}: {_quote(n)}" for i, n in sorted(names.items())]
    dataset = out / "dataset.yaml"
    dataset.write_text("\n".join(text) + "\n")
    return dataset


def _quote(name: str) -> str:
    return '"' + name.replace("\\", "\\\\").replace('"', '\\"') + '"'


def remove_images(out: Path) -> None:
    """Delete a set's pictures (and labels); the manifest stays."""
    shutil.rmtree(out, ignore_errors=True)
