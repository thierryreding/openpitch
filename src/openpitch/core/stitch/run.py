# SPDX-License-Identifier: GPL-3.0-or-later
"""The stitch job: two cameras' recordings of one scene become one panorama video
(docs/decisions/0012, docs/design/panorama.md).

1. Synchronize the cameras by their audio (``sync``).
2. The rig geometry from a few simultaneous frame pairs (``geometry``), unless one is
   given (it is computed once per rig setup and reused).
3. Lay out the cylinder and precompute the remap grids (``panorama``).
4. Decode both videos (each on its own thread), pair every left frame with the nearest
   right frame by the sync, warp and blend, encode HEVC (H.264 stops at 4096 px wide).

A job (``openpitch.core.jobs``): ``progress`` and ``cancel`` keywords, resumable. The
video is encoded in parts of ``part_seconds`` into ``<output>.parts/``, each renamed into
place when it is complete; an interrupted run with the same inputs and settings
continues after the last complete part. At the end the parts and the left camera's
audio are joined into the output (by stream copy), and the parts are removed.

Next to the output, ``<output>.stitch.json`` (a ``StitchFile``) holds the geometry, the
sync, the layout and the gains; ``--geometry`` takes it (or a plain geometry file) to
stitch another recording of the same rig setup.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
from fractions import Fraction
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from openpitch.core.stitch.geometry import GeometrySpec, StitchGeometry, estimate_geometry, lens_for
from openpitch.core.stitch.panorama import (
    PanoramaLayout,
    PanoramaMaps,
    PanoramaSpec,
    build_maps,
    make_layout,
    measure_gains,
)
from openpitch.core.stitch.sync import SyncResult, nearest_frames, sync_videos

STITCH_VERSION = 1
SUFFIX = ".stitch.json"


class StitchSettings(BaseModel):
    """Everything that shapes the output besides the inputs and the geometry."""

    model_config = ConfigDict(frozen=True)

    panorama: PanoramaSpec = PanoramaSpec()
    #: Left camera seconds (stream time) to start at, and how long; None: the overlap.
    start: float | None = None
    duration: float | None = None
    #: Focal lengths (px) instead of the lens profile.
    focal_left: float | None = None
    focal_right: float | None = None
    #: Match the cameras' exposure in the overlap (per-channel gains).
    gains: bool = True
    #: "auto" (torch on a CUDA GPU when available, else OpenCV), "cv2" or "torch".
    warp: Literal["auto", "cv2", "torch"] = "auto"
    #: Encoder (see ``openpitch.core.video.recode``): "auto", "software" or "nvenc".
    encoder: str = "auto"
    profile: str = "normal"
    quality: int | None = None
    preset: str | None = None
    keyframe_seconds: float = 5.0
    #: Hardware decoding: a device type, "auto" or None.
    hwaccel: str | None = "auto"
    audio: bool = True
    #: Resumable parts (seconds of video each).
    part_seconds: float = 30.0


class StitchFile(BaseModel):
    """``<output>.stitch.json``: how a panorama was made from two recordings."""

    kind: Literal["stitch"] = "stitch"
    version: int = STITCH_VERSION
    left: str
    right: str
    left_hash: str
    right_hash: str
    geometry: StitchGeometry
    sync: SyncResult
    panorama: PanoramaSpec
    layout: PanoramaLayout
    gain_left: tuple[float, float, float] = (1.0, 1.0, 1.0)
    gain_right: tuple[float, float, float] = (1.0, 1.0, 1.0)
    #: Left camera frames ``[first, end)`` of the output (a still: one frame).
    frames: tuple[int, int] = (0, 0)
    warnings: list[str] = []

    def save(self, path: str | os.PathLike[str]) -> None:
        Path(path).write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> StitchFile:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class StitchSources(BaseModel):
    """The part of a stitch file that says which recordings it was made from and how
    they are synchronized (Studio's second camera reads only this, so a stitch file of
    another version still gives its sync)."""

    kind: Literal["stitch"] = "stitch"
    left: str
    right: str
    left_hash: str
    right_hash: str
    sync: SyncResult

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> StitchSources:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class StitchResult(BaseModel):
    output: str
    stitch_file: str
    width: int
    height: int
    #: Frames written by this run (a resumed run counts only its own).
    frames: int
    #: Frames of the whole output.
    total_frames: int
    duration_s: float
    encoder: str
    warp: str
    decoder: str
    audio: str
    resumed: bool
    seconds: float
    #: Seconds spent before the first frame (sync, geometry, maps).
    setup_seconds: float
    geometry: StitchGeometry
    sync: SyncResult
    warnings: list[str] = []

    @property
    def fps(self) -> float:
        busy = self.seconds - self.setup_seconds
        return self.frames / busy if busy > 0 else 0.0


def joined_parts(info) -> list[str] | None:
    """The fingerprints of the pieces a recording (its ``probe`` result) was joined from,
    or None when it was not joined (docs/decisions/0036)."""
    steps = getattr(info, "provenance", None) or []
    if steps and steps[-1].op == "join" and steps[-1].inputs:
        return [i.source.content_hash for i in steps[-1].inputs]
    return None


def stitch_file_path(output: str | os.PathLike[str]) -> Path:
    output = Path(output)
    return output.with_name(output.name + SUFFIX)


def load_geometry_source(path: str | os.PathLike[str]) -> tuple[StitchGeometry, StitchFile | None]:
    """A geometry file, or a stitch file (then also returned, for its sync and spec)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and data.get("kind") == "stitch":
        stitch = StitchFile.model_validate(data)
        return stitch.geometry, stitch
    return StitchGeometry.model_validate(data), None


#: The profile of new stitches (docs/decisions/0035).
DEFAULT_PROFILE = "strict"


def panorama_spec(
    geometry: str | os.PathLike[str] | None = None, **overrides: float | str | None
) -> PanoramaSpec:
    """The panorama spec of a stitch file given as ``geometry`` (default spec for a plain
    geometry file or none), with the ``overrides`` that are not None. A new stitch gets
    the ``DEFAULT_PROFILE`` unless the stitch file chose one."""
    base = PanoramaSpec()
    if geometry is not None:
        _, stitch = load_geometry_source(geometry)
        if stitch is not None:
            base = stitch.panorama
    if "profile" not in base.model_fields_set:
        # No choice made (a stitch file from before profiles is normal, but a new
        # stitch from it gets the default).
        base = base.model_copy(update={"profile": DEFAULT_PROFILE})
    return base.model_copy(update={k: v for k, v in overrides.items() if v is not None})


# -- setup ---------------------------------------------------------------------------------


class _Setup:
    """What both a still and a video need: indexes, sync, geometry, layout, maps."""

    def __init__(
        self,
        left: Path,
        right: Path,
        settings: StitchSettings,
        geometry: str | os.PathLike[str] | StitchGeometry | StitchFile | None,
        report,
        cancel,
        spec: GeometrySpec | None = None,
    ) -> None:
        from openpitch.core.fingerprint import fingerprint
        from openpitch.core.video import load_frame_index, probe

        self.left, self.right = left, right
        self.warnings: list[str] = []
        self.left_hash, self.right_hash = fingerprint(left), fingerprint(right)
        self.li = load_frame_index(left)
        self.ri = load_frame_index(right)
        self.info_l, self.info_r = probe(left), probe(right)
        report(0.01)

        source: StitchFile | None = None
        given: StitchGeometry | None = None
        if isinstance(geometry, StitchGeometry):
            given = geometry
        elif isinstance(geometry, StitchFile):
            given, source = geometry.geometry, geometry
        elif geometry is not None:
            given, source = load_geometry_source(geometry)

        # Sync: reused from a stitch file of the same two recordings.
        if (
            source is not None
            and source.left_hash == self.left_hash
            and source.right_hash == self.right_hash
        ):
            self.sync = source.sync
        else:
            self.sync = sync_videos(
                left, right, progress=lambda f: report(0.01 + 0.09 * f), cancel=cancel
            )
        if not self.sync.confident:
            self.warnings.append(
                f"uncertain audio sync ({self.sync.windows_used} of"
                f" {self.sync.windows_total} windows agree); check the seam"
            )
        report(0.1)
        self.match = nearest_frames(self.sync, self.li, self.ri)

        size_l = (self.info_l.width, self.info_l.height)
        size_r = (self.info_r.width, self.info_r.height)
        if given is not None and spec is not None and spec.model != given.model:
            # Another model than the given geometry's: fitted again (docs/decisions/0037),
            # with its lenses; the given file still gives the sync and the panorama spec.
            for name, lens, size in (("left", given.left, size_l), ("right", given.right, size_r)):
                if (lens.width, lens.height) != size:
                    raise ValueError(
                        f"the geometry is for a {lens.width}x{lens.height} {name} camera,"
                        f" this one is {size[0]}x{size[1]}"
                    )
            self.geometry = self._estimate(given.left, given.right, spec, settings, report)
        elif given is not None:
            for name, lens, size in (("left", given.left, size_l), ("right", given.right, size_r)):
                if (lens.width, lens.height) != size:
                    raise ValueError(
                        f"the geometry is for a {lens.width}x{lens.height} {name} camera,"
                        f" this one is {size[0]}x{size[1]}"
                    )
            self.geometry = given
        else:
            lens_l, warn_l = lens_for(left, *size_l, focal=settings.focal_left)
            lens_r, warn_r = lens_for(right, *size_r, focal=settings.focal_right)
            self.warnings += [w for w in (warn_l, warn_r) if w]
            self.geometry = self._estimate(lens_l, lens_r, spec or GeometrySpec(), settings, report)
        if self.geometry.fallback:
            self.warnings.append(f"geometry model ground: {self.geometry.fallback}")
        g = self.geometry
        if g.offset_m is not None and not 0.02 <= float(np.linalg.norm(g.offset_m)) <= 0.5:
            self.warnings.append(
                f"the lenses come out {g.offset_cm:.0f} cm apart: check the height given and"
                " the seam (a rig's lenses are a few centimetres apart)"
            )
        if size_l[0] * size_l[1] != size_r[0] * size_r[1]:
            self.warnings.append(
                f"the cameras record different sizes ({size_l[0]}x{size_l[1]} and"
                f" {size_r[0]}x{size_r[1]}): the panorama has the finer one's resolution"
            )
        report(0.14)

    def _estimate(self, lens_l, lens_r, spec: GeometrySpec, settings, report) -> StitchGeometry:
        from openpitch.core.video import VideoDecoder

        ok = np.flatnonzero(self.match >= 0)
        if len(ok) == 0:
            raise ValueError("the two recordings do not overlap in time")
        n = max(1, spec.pairs)
        picks = [int(ok[int(round((k + 1) / (n + 1) * (len(ok) - 1)))]) for k in range(n)]
        pairs, frames, times = [], [], []
        hw = settings.hwaccel
        with (
            VideoDecoder(self.left, index=self.li, hwaccel=hw) as dl,
            VideoDecoder(self.right, index=self.ri, hwaccel=hw) as dr,
        ):
            for k, i in enumerate(picks):
                j = int(self.match[i])
                pairs.append((dl.decode_frame(i).image, dr.decode_frame(j).image))
                frames.append((i, j))
                times.append(self.li.seconds(self.li.pts_of(i)))
                report(0.1 + 0.03 * (k + 1) / n)
        geometry = estimate_geometry(pairs, lens_l, lens_r, spec)
        self.pairs = pairs
        return geometry.model_copy(
            update={
                "frames": frames,
                "times": times,
                "left_file": self.left.name,
                "right_file": self.right.name,
            }
        )

    def maps(self, spec: PanoramaSpec) -> PanoramaMaps:
        layout = make_layout(self.geometry, spec)
        return build_maps(self.geometry, layout, spec)

    def stitch_file(self, spec: PanoramaSpec, maps: PanoramaMaps, frames) -> StitchFile:
        return StitchFile(
            left=self.left.name,
            right=self.right.name,
            left_hash=self.left_hash,
            right_hash=self.right_hash,
            geometry=self.geometry,
            sync=self.sync,
            panorama=spec,
            layout=maps.layout,
            gain_left=maps.gain_left,
            gain_right=maps.gain_right,
            frames=frames,
            warnings=self.warnings,
        )


def _frame_range(setup: _Setup, start: float | None, duration: float | None) -> tuple[int, int]:
    """Left frames ``[first, end)`` in the time range that both cameras cover."""
    li = setup.li
    t = (li.pts.astype(np.float64) - (li.pts[0] if len(li.pts) else 0)) * float(li.time_base)
    t0 = float(li.pts[0] * li.time_base) if len(li.pts) else 0.0
    t = t + t0  # stream seconds of each left frame
    ok = setup.match >= 0
    if start is not None:
        ok &= t >= start - 1e-6
        if duration is not None:
            ok &= t < start + duration - 1e-6
    elif duration is not None:
        first_ok = np.flatnonzero(ok)
        if len(first_ok):
            ok &= t < t[first_ok[0]] + duration - 1e-6
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        raise ValueError("no frames in that time range are seen by both cameras")
    return int(idx[0]), int(idx[-1]) + 1


def _gains(setup: _Setup, maps: PanoramaMaps, settings: StitchSettings, first: int) -> None:
    """Gains measured on the geometry's frame pairs, or on the first pair of the run."""
    if not settings.gains:
        return
    pairs = getattr(setup, "pairs", None)
    if not pairs:
        from openpitch.core.video import VideoDecoder

        with (
            VideoDecoder(setup.left, index=setup.li, hwaccel=settings.hwaccel) as dl,
            VideoDecoder(setup.right, index=setup.ri, hwaccel=settings.hwaccel) as dr,
        ):
            pairs = [(dl.decode_frame(first).image, dr.decode_frame(int(setup.match[first])).image)]
    gl, gr = [], []
    for a, b in pairs:
        x, y = measure_gains(maps, a, b)
        gl.append(x)
        gr.append(y)
    maps.gain_left = tuple(float(v) for v in np.median(gl, axis=0))  # type: ignore[assignment]
    maps.gain_right = tuple(float(v) for v in np.median(gr, axis=0))  # type: ignore[assignment]


def _warper(maps: PanoramaMaps, mode: str):
    """(name, warp to RGB, warp to an encoder frame)."""
    from openpitch.core.stitch.panorama import TorchWarper, torch_available, warp

    use_torch = mode == "torch" or (mode == "auto" and torch_available())
    if mode == "torch" and not torch_available():
        raise ValueError("the torch warp needs torch with a CUDA GPU (the gpu extra)")
    if use_torch:
        tw = TorchWarper(maps)

        def to_frame(a, b):
            return _yuv_frame(tw.warp_yuv420(a, b))

        return "torch", tw.warp, to_frame

    def to_frame_cv(a, b):
        return _rgb_frame(warp(maps, a, b))

    return "cv2", lambda a, b: warp(maps, a, b), to_frame_cv


def _rgb_frame(rgb: np.ndarray):
    import av
    from av.video.reformatter import ColorRange, Colorspace, Interpolation

    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
    return frame.reformat(
        format="yuv420p",
        dst_colorspace=Colorspace.ITU709,
        dst_color_range=ColorRange.MPEG,
        interpolation=Interpolation.BILINEAR,
    )


def _yuv_frame(i420: np.ndarray):
    import av

    return av.VideoFrame.from_ndarray(i420, format="yuv420p")


# -- still ---------------------------------------------------------------------------------


def stitch_still(
    left: str | os.PathLike[str],
    right: str | os.PathLike[str],
    output: str | os.PathLike[str],
    at: float,
    settings: StitchSettings | None = None,
    *,
    geometry: str | os.PathLike[str] | StitchGeometry | None = None,
    geometry_spec: GeometrySpec | None = None,
    progress=None,
    cancel=None,
) -> StitchResult:
    """One panorama frame (the left frame at stream second ``at``) written as an image
    (by its extension, e.g. ``.jpg`` or ``.png``), and ``<output>.stitch.json``."""
    import cv2

    from openpitch.core.jobs import checked_progress
    from openpitch.core.video import VideoDecoder

    settings = settings or StitchSettings()
    report = checked_progress(progress, cancel)
    started = time.perf_counter()
    report(0.0)
    left, right, output = Path(left), Path(right), Path(output)
    setup = _Setup(left, right, settings, geometry, report, cancel, geometry_spec)
    first, _ = _frame_range(setup, at, None)
    spec = settings.panorama
    maps = setup.maps(spec)
    _gains(setup, maps, settings, first)
    report(0.5)
    with (
        VideoDecoder(left, index=setup.li, hwaccel=settings.hwaccel) as dl,
        VideoDecoder(right, index=setup.ri, hwaccel=settings.hwaccel) as dr,
    ):
        a = dl.decode_frame(first).image
        b = dr.decode_frame(int(setup.match[first])).image
    name, warp_rgb, _ = _warper(maps, settings.warp)
    image = warp_rgb(a, b)
    if not cv2.imwrite(str(output), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise ValueError(f"could not write {output} (unknown image type?)")
    stitch = setup.stitch_file(spec, maps, (first, first + 1))
    stitch_path = stitch_file_path(output)
    stitch.save(stitch_path)
    report(1.0)
    seconds = time.perf_counter() - started
    return StitchResult(
        output=str(output),
        stitch_file=str(stitch_path),
        width=maps.layout.width,
        height=maps.layout.height,
        frames=1,
        total_frames=1,
        duration_s=0.0,
        encoder="image",
        warp=name,
        decoder=settings.hwaccel or "software",
        audio="none",
        resumed=False,
        seconds=seconds,
        setup_seconds=seconds,
        geometry=setup.geometry,
        sync=setup.sync,
        warnings=setup.warnings,
    )


# -- video ---------------------------------------------------------------------------------


class _Manifest(BaseModel):
    """``<output>.parts/manifest.json``: what the parts were made with."""

    key: str
    stitch: StitchFile
    encoder: str
    family: str
    quality: int
    preset: str
    #: Left frames of each part: ``[first, end)``.
    parts: list[tuple[int, int]]


def _request_key(
    left: Path, right: Path, hashes, settings: StitchSettings, geometry, geometry_spec=None
) -> str:
    if isinstance(geometry, StitchGeometry):
        g = geometry.model_dump_json()
    elif geometry is not None:
        g = Path(geometry).read_text(encoding="utf-8")
    else:
        g = ""
    parts = [hashes, settings.model_dump(mode="json", exclude={"part_seconds"}), g]
    if geometry_spec is not None:
        parts.append(geometry_spec.model_dump(mode="json"))
    text = json.dumps(parts, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def stitch_videos(
    left: str | os.PathLike[str],
    right: str | os.PathLike[str],
    output: str | os.PathLike[str],
    settings: StitchSettings | None = None,
    *,
    geometry: str | os.PathLike[str] | StitchGeometry | None = None,
    geometry_spec: GeometrySpec | None = None,
    progress=None,
    cancel=None,
) -> StitchResult:
    """Stitch two recordings of one scene into a panorama video at ``output`` (MP4,
    HEVC). See the module docstring."""
    from openpitch.core.fingerprint import fingerprint
    from openpitch.core.jobs import checked_progress
    from openpitch.core.video.recode import (
        DEFAULT_PRESET,
        PROFILES,
        resolve_encoder,
    )

    settings = settings or StitchSettings()
    if settings.profile not in PROFILES:
        raise ValueError(f"unknown profile {settings.profile!r}, use one of {list(PROFILES)}")
    if not settings.keyframe_seconds > 0 or not settings.part_seconds > 0:
        raise ValueError("keyframe and part intervals must be positive")
    report = checked_progress(progress, cancel)
    started = time.perf_counter()
    report(0.0)
    left, right, output = Path(left), Path(right), Path(output)
    if output.resolve() in (left.resolve(), right.resolve()):
        raise ValueError("output would overwrite an input")
    parts_dir = output.with_name(output.name + ".parts")
    manifest_path = parts_dir / "manifest.json"
    key = _request_key(
        left, right, (fingerprint(left), fingerprint(right)), settings, geometry, geometry_spec
    )

    manifest: _Manifest | None = None
    if manifest_path.exists():
        try:
            manifest = _Manifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        except ValueError:
            manifest = None
        if manifest is not None and manifest.key != key:
            manifest = None
        if manifest is None:
            shutil.rmtree(parts_dir)

    if manifest is not None:
        # Resume: the same geometry, sync, layout and gains as the parts already made.
        stitch = manifest.stitch
        setup = _Setup(left, right, settings, stitch, report, cancel)
        maps = build_maps(stitch.geometry, stitch.layout, stitch.panorama)
        maps.gain_left, maps.gain_right = stitch.gain_left, stitch.gain_right
        encoder, family = manifest.encoder, manifest.family
        quality, preset = manifest.quality, manifest.preset
    else:
        setup = _Setup(left, right, settings, geometry, report, cancel, geometry_spec)
        first, end = _frame_range(setup, settings.start, settings.duration)
        spec = settings.panorama
        maps = setup.maps(spec)
        _gains(setup, maps, settings, first)
        stitch = setup.stitch_file(spec, maps, (first, end))
        encoder, family = resolve_encoder("hevc", settings.encoder, maps.size)
        quality = settings.quality
        if quality is None:
            quality = PROFILES[settings.profile][family]
        preset = settings.preset or DEFAULT_PRESET[family]
        rate = setup.info_l.fps_nominal or Fraction(30)
        per_part = max(1, int(round(float(rate) * settings.part_seconds)))
        bounds = list(range(first, end, per_part)) + [end]
        manifest = _Manifest(
            key=key,
            stitch=stitch,
            encoder=encoder,
            family=family,
            quality=quality,
            preset=preset,
            parts=list(zip(bounds[:-1], bounds[1:], strict=True)),
        )
        parts_dir.mkdir(parents=True, exist_ok=True)
        tmp = manifest_path.with_suffix(".partial")
        tmp.write_text(manifest.model_dump_json(), encoding="utf-8")
        os.replace(tmp, manifest_path)
    stitch_path = stitch_file_path(output)
    stitch.save(stitch_path)
    setup_seconds = time.perf_counter() - started
    report(0.15)

    part_files = [parts_dir / f"{k:04d}.mp4" for k in range(len(manifest.parts))]
    todo = [k for k, p in enumerate(part_files) if not p.exists()]
    resumed = len(todo) < len(part_files)
    first, end = stitch.frames
    total = max(1, end - first)
    done_before = sum(b - a for k, (a, b) in enumerate(manifest.parts) if k not in todo)
    written = 0
    warp_name = "none"
    hw = settings.hwaccel
    decoder_name = "software"
    if todo:
        warp_name, _, to_frame = _warper(maps, settings.warp)

        def frame_done(n: int) -> None:
            report(min(0.95, 0.15 + 0.8 * (done_before + n) / total))

        written, decoder_name = _encode_parts(
            setup,
            manifest,
            todo,
            part_files,
            to_frame,
            encoder,
            family,
            quality,
            preset,
            settings,
            hw,
            frame_done,
        )
    report(0.95)
    frames, duration, audio = _join(setup, stitch, manifest.parts, part_files, output, settings)
    shutil.rmtree(parts_dir, ignore_errors=True)
    report(1.0)
    return StitchResult(
        output=str(output),
        stitch_file=str(stitch_path),
        width=maps.layout.width,
        height=maps.layout.height,
        frames=written,
        total_frames=frames,
        duration_s=duration,
        encoder=encoder,
        warp=warp_name,
        decoder=decoder_name,
        audio=audio,
        resumed=resumed,
        seconds=time.perf_counter() - started,
        setup_seconds=setup_seconds,
        geometry=stitch.geometry,
        sync=stitch.sync,
        warnings=stitch.warnings,
    )


def _encode_parts(
    setup: _Setup,
    manifest: _Manifest,
    todo: list[int],
    part_files: list[Path],
    to_frame,
    encoder: str,
    family: str,
    quality: int,
    preset: str,
    settings: StitchSettings,
    hwaccel: str | None,
    frame_done,
) -> tuple[int, str]:
    """Encode the parts ``todo`` (all after the first one to do are done in one pass of
    the decoders). Returns the frames written and the decoder in use."""
    import av
    from av.video.frame import PictureType

    from openpitch.core.video import VideoDecoder
    from openpitch.core.video.decode import decode_ahead
    from openpitch.core.video.recode import encoder_options

    li = setup.li
    first = manifest.parts[todo[0]][0]
    end = manifest.parts[todo[-1]][1]
    rate = setup.info_l.fps_nominal or Fraction(30)
    match = setup.match
    right_first = int(match[first])
    right_end = int(match[first:end].max()) + 1
    written = 0
    stop = threading.Event()
    with (
        VideoDecoder(setup.left, index=li, hwaccel=hwaccel) as dl,
        VideoDecoder(setup.right, index=setup.ri, hwaccel=hwaccel) as dr,
    ):
        decoder_name = dl.hwaccel or "software"
        lefts = decode_ahead(dl, [(first, end)], 1, stop, name="openpitch-stitch-left")
        rights = decode_ahead(
            dr, [(right_first, right_end)], 1, stop, name="openpitch-stitch-right"
        )
        current = None
        try:
            for k in todo:
                a, b = manifest.parts[k]
                tmp = part_files[k].with_suffix(".partial")
                part_origin = int(li.pts_of(a))
                with av.open(str(tmp), "w", format="mp4") as out:
                    stream = out.add_stream(encoder, rate=rate)
                    width, height = manifest.stitch.layout.width, manifest.stitch.layout.height
                    stream.width, stream.height = width, height
                    stream.pix_fmt = "yuv420p"
                    stream.time_base = li.time_base
                    cc = stream.codec_context
                    cc.time_base = li.time_base
                    cc.color_range, cc.colorspace, cc.color_primaries, cc.color_trc = 1, 1, 1, 1
                    stream.options = encoder_options(family, quality, preset)
                    cc.gop_size = max(1, round(float(rate) * settings.keyframe_seconds))
                    cc.codec_tag = "hvc1"
                    encode = _EncodeThread(stream, out)
                    try:
                        for decoded in lefts:
                            if decoded.frame < a:
                                continue
                            j = int(match[decoded.frame])
                            while current is None or current.frame < j:
                                nxt = next(rights, None)
                                if nxt is None:
                                    break
                                current = nxt
                            image_r = current.image if current is not None else None
                            frame = to_frame(decoded.image, image_r)
                            # Each part starts at 0; the join adds the part's offset.
                            frame.pts = int(decoded.pts) - part_origin
                            frame.time_base = li.time_base
                            frame.pict_type = PictureType.NONE
                            frame.color_range = 1
                            frame.colorspace = 1
                            encode.put(frame)
                            written += 1
                            frame_done(written)
                            if decoded.frame + 1 >= b:
                                break
                    except BaseException:
                        encode.abort()
                        raise
                    encode.finish()
                os.replace(tmp, part_files[k])
        finally:
            stop.set()
            lefts.close()
            rights.close()
            for k in todo:
                part_files[k].with_suffix(".partial").unlink(missing_ok=True)
    return written, decoder_name


class _EncodeThread:
    """Encodes and muxes frames on a thread of its own, so encoding overlaps the warp
    of the next frame (PyAV releases the GIL while it encodes)."""

    def __init__(self, stream, out, ahead: int = 4) -> None:
        import queue

        self._queue: queue.Queue = queue.Queue(maxsize=ahead)
        self._error: BaseException | None = None
        self._stream, self._out = stream, out
        self._thread = threading.Thread(target=self._run, name="openpitch-stitch-encode")
        self._thread.start()

    def _run(self) -> None:
        try:
            while True:
                frame = self._queue.get()
                for packet in self._stream.encode(frame):
                    self._out.mux(packet)
                if frame is None:
                    return
        except BaseException as exc:  # handed to the producer
            self._error = exc
            while self._queue.get() is not None:  # drain until the producer stops
                pass

    def put(self, frame) -> None:
        if self._error is not None:
            raise self._error
        self._queue.put(frame)

    def finish(self) -> None:
        """Flush the encoder and wait for the thread."""
        self._queue.put(None)
        self._thread.join()
        if self._error is not None:
            raise self._error

    def abort(self) -> None:
        if self._thread.is_alive():
            self._queue.put(None)
            self._thread.join()


def _join(
    setup: _Setup,
    stitch: StitchFile,
    bounds: list[tuple[int, int]],
    part_files: list[Path],
    output: Path,
    settings: StitchSettings,
) -> tuple[int, float, str]:
    """Join the parts and the left camera's audio (same time span, stream copy) into
    ``output``, with the provenance tag. Returns frames, duration and the audio mode."""
    import av

    from openpitch.core.video.provenance import (
        SourceRef,
        StitchInput,
        add_step,
        make_step,
    )
    from openpitch.core.video.recode import _CONTAINERS

    li = setup.li
    first, end = stitch.frames
    origin = int(li.pts_of(first))
    origin_s = float(origin * li.time_base)
    end_pts = li.end_pts if end >= len(li) else li.pts_of(end)
    end_s = float(end_pts * li.time_base)
    tmp = output.with_name(f".{output.name}.partial")
    muxer, options, _ = _CONTAINERS["mp4"]
    frames = 0
    audio_mode = "none"
    try:
        with (
            av.open(str(setup.left)) as src,
            av.open(str(tmp), "w", format=muxer, options=dict(options)) as out,
        ):
            vin = src.streams.video[0]
            from openpitch.core.video.metadata import recording_tags

            for key, value in recording_tags(src.metadata).items():
                out.metadata[key] = value
            step = make_step(
                "stitch",
                setup.left,
                setup.left_hash,
                setup.info_l.width,
                setup.info_l.height,
                Fraction(vin.time_base),
                origin,
            )
            tb_r = setup.ri.time_base
            step = step.model_copy(
                update={
                    "inputs": [
                        StitchInput(source=step.source, parts=joined_parts(setup.info_l)),
                        StitchInput(
                            parts=joined_parts(setup.info_r),
                            source=SourceRef(
                                content_hash=setup.right_hash,
                                file_name=setup.right.name,
                                width=setup.info_r.width,
                                height=setup.info_r.height,
                                time_base=f"{tb_r.numerator}/{tb_r.denominator}",
                            ),
                            offset=stitch.sync.offset,
                            drift_ppm=stitch.sync.drift_ppm,
                        ),
                    ],
                    "geometry": json.loads(
                        stitch.model_copy(
                            update={"sync": stitch.sync.model_copy(update={"windows": []})}
                        ).model_dump_json(exclude={"warnings"})
                    ),
                }
            )
            add_step(src.metadata, out.metadata, step)

            parts = [av.open(str(p)) for p in part_files]
            try:
                vout = out.add_stream_from_template(parts[0].streams.video[0])
                vout.codec_context.codec_tag = "hvc1"
                ain = src.streams.audio[0] if settings.audio and src.streams.audio else None
                aout = None
                if ain is not None:
                    aout = out.add_stream_from_template(ain)
                    audio_mode = "copied"
                audio = _audio_packets(src, ain, origin_s, end_s) if ain is not None else iter(())
                pending = next(audio, None)
                for k, part in enumerate(parts):
                    a = bounds[k][0]
                    shift = int(li.pts_of(a)) - origin
                    vstream = part.streams.video[0]
                    shift_v = round(Fraction(shift) * li.time_base / vstream.time_base)
                    for packet in part.demux(vstream):
                        if packet.dts is None:
                            continue
                        packet.pts += shift_v
                        packet.dts += shift_v
                        now = float(packet.dts * vstream.time_base)
                        while pending is not None and aout is not None and pending[0] <= now:
                            pending[1].stream = aout
                            out.mux(pending[1])
                            pending = next(audio, None)
                        packet.stream = vout
                        out.mux(packet)
                        frames += 1
                while pending is not None and aout is not None:
                    pending[1].stream = aout
                    out.mux(pending[1])
                    pending = next(audio, None)
            finally:
                for part in parts:
                    part.close()
        os.replace(tmp, output)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return frames, end_s - origin_s, audio_mode


def _audio_packets(src, ain, start_s: float, end_s: float):
    """Audio packets of ``ain`` whose time falls in ``[start_s, end_s)``, shifted so that
    ``start_s`` is 0, as ``(seconds, packet)``."""
    tb = ain.time_base
    shift = round(Fraction(start_s) / tb)
    src.seek(max(0, round(Fraction(start_s - 1) / tb)), stream=ain, backward=True)
    for packet in src.demux(ain):
        if packet.pts is None or packet.dts is None:
            continue
        t = float(packet.pts * tb)
        if t < start_s - 1e-6:
            continue
        if t >= end_s:
            break
        packet.pts -= shift
        packet.dts -= shift
        yield float(packet.dts * tb), packet
