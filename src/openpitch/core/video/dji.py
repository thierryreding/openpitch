# SPDX-License-Identifier: GPL-3.0-or-later
"""DJI recording metadata: the "CAM meta" data track of e.g. Osmo Action 6 files.

The track holds one protobuf message per frame (``dvtm_<model>.proto``, schema not
published). The first message starts with a header that records the camera and its
settings. Field numbers were worked out on Osmo Action 6 recordings (docs/design/video.md,
"Footage facts"; ``tools/dji_metadata.py`` inspects the rest).
"""

from __future__ import annotations

import os
from fractions import Fraction
from pathlib import Path

import av
from pydantic import BaseModel, ConfigDict

#: Header field 2.5.1, measured on the Osmo Action 6.
FOV_SETTINGS = {1: "wide", 2: "standard", 3: "ultra_wide", 6: "natural_wide"}

META_TRACK = "CAM meta"
#: Container metadata key with the header as JSON, for files that lost the ``CAM meta``
#: track (``openpitch join`` cannot copy it). Read case-insensitively (Matroska).
HEADER_KEY = "org.openpitch.dji"


class DjiHeader(BaseModel):
    model_config = ConfigDict(frozen=True)

    #: e.g. "DJI OsmoAction6".
    model: str | None = None
    serial: str | None = None
    firmware: str | None = None
    #: "wide", "standard" (Standard (Dewarp)), "ultra_wide", "natural_wide", or
    #: "unknown:<n>" for a value not seen yet.
    fov: str | None = None
    stabilization: bool | None = None


# -- protobuf wire format ---------------------------------------------------------------


def _varint(b: bytes, i: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        c = b[i]
        i += 1
        value |= (c & 0x7F) << shift
        shift += 7
        if c < 0x80:
            return value, i


def parse_message(b: bytes) -> list[tuple[int, int, int | bytes]] | None:
    """``(field, wire type, value)`` of a protobuf message, or None if ``b`` is not one.

    Varints come back as ints, everything else as raw bytes.
    """
    out: list[tuple[int, int, int | bytes]] = []
    i = 0
    try:
        while i < len(b):
            key, i = _varint(b, i)
            field, wire = key >> 3, key & 7
            if field == 0:
                return None
            if wire == 0:
                value, i = _varint(b, i)
            elif wire == 1:
                value, i = b[i : i + 8], i + 8
            elif wire == 5:
                value, i = b[i : i + 4], i + 4
            elif wire == 2:
                n, i = _varint(b, i)
                value, i = b[i : i + n], i + n
            else:
                return None
            if i > len(b):
                return None
            out.append((field, wire, value))
    except IndexError:
        return None
    return out


def _get(b: bytes, *path: int) -> int | bytes | None:
    """First value at a field number path, e.g. ``_get(msg, 2, 5, 1)``."""
    value: int | bytes | None = b
    for field in path:
        if not isinstance(value, bytes):
            return None
        found = next((v for f, _, v in parse_message(value) or [] if f == field), None)
        if found is None:
            return None
        value = found
    return value


def _text(value: int | bytes | None) -> str | None:
    if isinstance(value, bytes) and value and all(32 <= c < 127 for c in value):
        return value.decode("ascii")
    return None


def parse_header(packet: bytes) -> DjiHeader:
    """Decode the header from the first ``CAM meta`` packet. Unknown layouts give
    empty fields, never an error."""
    fov = _get(packet, 2, 5, 1)
    stabilization = _get(packet, 1, 9, 1)
    has_header = _get(packet, 1, 1) is not None
    return DjiHeader(
        model=_text(_get(packet, 1, 1, 10)),
        serial=_text(_get(packet, 1, 1, 5)),
        firmware=_text(_get(packet, 1, 1, 2)),
        fov=FOV_SETTINGS.get(fov, f"unknown:{fov}") if isinstance(fov, int) else None,
        # The flag is present (1) when stabilization is on and absent when it is off.
        stabilization=(stabilization == 1) if has_header else None,
    )


def read_header(path: str | os.PathLike[str]) -> DjiHeader | None:
    """Header of a DJI recording, or None if the file has no ``CAM meta`` track (nor a
    ``HEADER_KEY`` tag)."""
    with av.open(str(path)) as container:
        streams = [s for s in container.streams if s.metadata.get("handler_name") == META_TRACK]
        if not streams:
            return _tagged_header(dict(container.metadata))
        for packet in container.demux(streams[0]):
            if packet.size:
                return parse_header(bytes(packet))
    return None


def _tagged_header(metadata: dict[str, str]) -> DjiHeader | None:
    raw = next((v for k, v in metadata.items() if k.lower() == HEADER_KEY), None)
    if not raw:
        return None
    try:
        return DjiHeader.model_validate_json(raw)
    except ValueError:
        return None


def header_tags(path: str | os.PathLike[str]) -> dict[str, str]:
    """The tag that keeps a DJI recording's header on a file made from it (a clip, a
    recode), whose CAM meta track is not copied: so its FOV and stabilization, and with
    them its camera profile, stay known. Empty for other files."""
    try:
        header = read_header(path)
    except Exception:  # unreadable metadata is no metadata
        return {}
    return {} if header is None else {HEADER_KEY: header_tag(header)}


def header_tag(header: DjiHeader) -> str:
    """The ``HEADER_KEY`` tag value for ``header``."""
    return header.model_dump_json(exclude_none=True)


def camera_clocks(path: str | os.PathLike[str]) -> tuple[int, int, int] | None:
    """The camera clock (µs since power-on, ``CAM meta`` field 3.1.2) at the first and
    the last frame of a DJI recording, and the frame interval in µs; None if the file
    has no ``CAM meta`` track or no clock. Reads only the start and the last second."""
    from fractions import Fraction

    with av.open(str(path)) as container:
        streams = [s for s in container.streams if s.metadata.get("handler_name") == META_TRACK]
        video = container.streams.video[0] if container.streams.video else None
        if not streams or video is None or not video.duration or not video.average_rate:
            return None
        meta = streams[0]
        rate = Fraction(video.average_rate)

        def clocks(limit: int | None) -> list[int]:
            out: list[int] = []
            for packet in container.demux(meta):
                if packet.size:
                    clock = _get(bytes(packet), 3, 1, 2)
                    if isinstance(clock, int):
                        out.append(clock)
                    if limit is not None and len(out) >= limit:
                        break
            return out

        first = clocks(1)
        second = round(1 / video.time_base)  # one second in video pts
        start = video.start_time or 0
        container.seek(max(start, start + video.duration - second), stream=video, backward=True)
        last = clocks(None)
    if not first or not last:
        return None
    interval = round(Fraction(1_000_000) / rate)
    return first[0], last[-1], interval


# -- exposure ---------------------------------------------------------------------------

#: A shutter slower than this (seconds) smears a moving ball, at 50 fps and more; at a
#: lower frame rate, slower than half the frame interval.
SLOW_SHUTTER = Fraction(1, 100)
#: An ISO from this up makes the picture noisy enough to hide a small ball.
HIGH_ISO = 3200.0
#: Seconds between the frames read for the exposure (each is a seek).
EXPOSURE_STEP = 2.0


class Exposure(BaseModel):
    """A frame's exposure, from ``CAM meta``: ISO (``3.2.3``, a float), shutter
    (``3.2.4``: two varints, numerator and denominator) and white balance in kelvin
    (``3.2.6``). A field the frame lacks is None."""

    model_config = ConfigDict(frozen=True)

    iso: float | None = None
    #: Exposure time in seconds, as ``"1/100"``.
    shutter: str | None = None
    wb_kelvin: int | None = None

    @property
    def shutter_s(self) -> Fraction | None:
        return Fraction(self.shutter) if self.shutter else None


def parse_exposure(packet: bytes) -> Exposure:
    """The exposure of one ``CAM meta`` packet. Unknown layouts give None fields."""
    import struct

    iso = _get(packet, 3, 2, 3, 1)
    if isinstance(iso, bytes) and len(iso) == 4:
        iso_value: float | None = round(struct.unpack("<f", iso)[0], 1)
    elif isinstance(iso, int):
        iso_value = float(iso)
    else:
        iso_value = None
    shutter = None
    raw = _get(packet, 3, 2, 4, 1)
    if isinstance(raw, bytes) and raw:
        try:
            num, i = _varint(raw, 0)
            den, i = _varint(raw, i)
        except IndexError:
            num = den = 0
        if num > 0 and den > 0:
            shutter = f"{num}/{den}"
    wb = _get(packet, 3, 2, 6, 1)
    return Exposure(
        iso=iso_value, shutter=shutter, wb_kelvin=wb if isinstance(wb, int) and wb else None
    )


class ExposureSample(BaseModel):
    model_config = ConfigDict(frozen=True)

    #: Seconds on the video's timeline: its pts times its time base (the joined
    #: timeline for a joined file).
    seconds: float
    exposure: Exposure


class Stretch(BaseModel):
    """A stretch of the video, in seconds and in pts of its video stream."""

    start_s: float
    end_s: float
    start_pts: int
    end_pts: int
    #: The worst value in it: the slowest shutter or the highest ISO.
    worst: str


class ExposureSummary(BaseModel):
    """How a recording was exposed, from frames read every ``step`` seconds."""

    samples: int
    step: float
    iso: tuple[float, float] | None = None
    #: Fastest and slowest shutter, as ``"1/n"``.
    shutter: tuple[str, str] | None = None
    wb_kelvin: tuple[int, int] | None = None
    #: Settings that changed during the recording (auto): of ``iso``, ``shutter``, ``wb``.
    changing: list[str] = []
    #: The shutter limit used (``SLOW_SHUTTER``, or half the frame interval).
    slow_limit: str
    slow_shutter: list[Stretch] = []
    high_iso: list[Stretch] = []

    @property
    def fixed(self) -> bool:
        return not self.changing

    def warnings(self) -> list[str]:
        out = []
        # The shutter never faster than the limit: the light allowed no lower ISO
        # (floodlights at dusk), and a darker picture would be no less noisy.
        light_limited = self.shutter is not None and Fraction(self.shutter[0]) >= Fraction(
            self.slow_limit
        )
        if self.changing:
            out.append(
                f"exposure changed during the recording ({', '.join(self.changing)}):"
                " set ISO, shutter and white balance by hand for steady pictures"
            )
        for name, stretches, what, effect in (
            (
                "shutter slower than " + self.slow_limit,
                self.slow_shutter,
                "slowest",
                "a moving ball smears",
            ),
            (
                f"ISO {HIGH_ISO:g} or more",
                self.high_iso,
                "highest",
                "a small ball drowns in noise"
                + (
                    f"; with the shutter at {self.slow_limit} already, only more light lowers it"
                    if light_limited
                    else ""
                ),
            ),
        ):
            if stretches:
                total = sum(s.end_s - s.start_s for s in stretches)
                worst = max(
                    (s.worst for s in stretches),
                    key=(lambda v: Fraction(v)) if what == "slowest" else float,
                )
                out.append(
                    f"{name} for {total:.0f} s in {len(stretches)} stretch(es)"
                    f" ({what} {worst}): {effect}"
                )
        return out


def _slow_limit(fps: float | None) -> Fraction:
    if fps and fps < 50:
        return max(SLOW_SHUTTER, Fraction(1) / (2 * Fraction(fps).limit_denominator(1001)))
    return SLOW_SHUTTER


def summarize_exposure(
    samples: list[ExposureSample],
    *,
    fps: float | None,
    time_base: Fraction,
    start_pts: int = 0,
    step: float = EXPOSURE_STEP,
) -> ExposureSummary | None:
    """Ranges, the settings that changed, and stretches with a slow shutter or a high
    ISO. A sample stands for the time until the next one. None without samples."""
    samples = sorted(samples, key=lambda s: s.seconds)
    if not samples:
        return None
    limit = _slow_limit(fps)
    isos = [s.exposure.iso for s in samples if s.exposure.iso is not None]
    shutters = [s.exposure.shutter_s for s in samples if s.exposure.shutter_s is not None]
    wbs = [s.exposure.wb_kelvin for s in samples if s.exposure.wb_kelvin is not None]
    changing = [
        name
        for name, values in (("iso", isos), ("shutter", shutters), ("wb", wbs))
        if len(set(values)) > 1
    ]

    def frac(f: Fraction) -> str:
        return f"{f.numerator}/{f.denominator}"

    def pts(seconds: float) -> int:
        return start_pts + round(Fraction(seconds) / time_base)

    def stretches(bad) -> list[Stretch]:
        out: list[Stretch] = []
        run: list[int] = []
        for i, s in enumerate(samples + [None]):  # type: ignore[operator]
            if s is not None and bad(s.exposure) is not None:
                run.append(i)
                continue
            if run:
                a, b = samples[run[0]], samples[run[-1]]
                end = samples[run[-1] + 1].seconds if run[-1] + 1 < len(samples) else b.seconds
                end = max(end, b.seconds + (0 if run[-1] + 1 < len(samples) else step))
                values = [bad(samples[k].exposure) for k in run]
                out.append(
                    Stretch(
                        start_s=a.seconds,
                        end_s=end,
                        start_pts=pts(a.seconds),
                        end_pts=pts(end),
                        worst=max(values, key=lambda v: v[0])[1],
                    )
                )
                run = []
        return out

    def slow(e: Exposure):
        t = e.shutter_s
        return (t, frac(t)) if t is not None and t > limit else None

    def high(e: Exposure):
        return (e.iso, f"{e.iso:g}") if e.iso is not None and e.iso >= HIGH_ISO else None

    return ExposureSummary(
        samples=len(samples),
        step=step,
        iso=(min(isos), max(isos)) if isos else None,
        shutter=(frac(min(shutters)), frac(max(shutters))) if shutters else None,
        wb_kelvin=(min(wbs), max(wbs)) if wbs else None,
        changing=changing,
        slow_limit=frac(limit),
        slow_shutter=stretches(slow),
        high_iso=stretches(high),
    )


def _read_samples(path: Path, step: float, offset: float = 0.0) -> list[ExposureSample] | None:
    """Exposure every ``step`` seconds of one file with a ``CAM meta`` track (a seek
    each), at ``offset`` + its own seconds; None without the track. Seeking every few
    seconds reads a 30-minute 4K part in about a second, against 15 to 20 s for every
    packet (the track is interleaved with the video)."""
    with av.open(str(path)) as container:
        streams = [s for s in container.streams if s.metadata.get("handler_name") == META_TRACK]
        if not streams or not container.streams.video:
            return None
        meta, video = streams[0], container.streams.video[0]
        if video.duration:
            duration = float(Fraction(video.duration) * Fraction(video.time_base))
        else:
            duration = float(container.duration or 0) / av.time_base
        out: list[ExposureSample] = []
        seen: set[int] = set()
        t = 0.0
        while t < max(duration, step / 2):
            container.seek(round(Fraction(t) / Fraction(video.time_base)), stream=video)
            for packet in container.demux(meta):
                if packet.size and packet.pts is not None:
                    if packet.pts not in seen:
                        seen.add(packet.pts)
                        seconds = Fraction(packet.pts) * Fraction(meta.time_base)
                        out.append(
                            ExposureSample(
                                seconds=offset + float(seconds),
                                exposure=parse_exposure(bytes(packet)),
                            )
                        )
                    break
            t += step
    return out


def _sidecar_samples(path: Path, step: float) -> list[ExposureSample] | None:
    """Exposure every ``step`` seconds from the camera data sidecar of a joined file
    (docs/decisions/0036); None without one."""
    from openpitch.core.fingerprint import fingerprint
    from openpitch.core.video.camdata import CamDataError, camdata_path, open_camdata

    if not camdata_path(path).is_file():
        return None
    try:
        data = open_camdata(path, fingerprint(path))
    except CamDataError:
        return None
    if data is None:
        return None
    with data:
        track = data.track(META_TRACK)
        if track is None:
            return None
        tb = Fraction(track.time_base)
        out: list[ExposureSample] = []
        due = None
        for pts, payload in data.packets(META_TRACK):
            seconds = float(pts * tb)
            if due is None or seconds >= due:
                out.append(ExposureSample(seconds=seconds, exposure=parse_exposure(payload)))
                due = (due if due is not None else seconds) + step
                while due <= seconds:
                    due += step
    return out


def read_exposure(
    path: str | os.PathLike[str], step: float = EXPOSURE_STEP
) -> list[ExposureSample] | None:
    """The exposure of a DJI recording every ``step`` seconds, on its timeline. A file
    joined from parts (``openpitch join``, which cannot copy ``CAM meta`` into the video)
    is read from its camera data sidecar (docs/decisions/0036), or for older joins from
    its parts, found next to it by name and fingerprint. None when none has the
    track."""
    path = Path(path)
    samples = _read_samples(path, step)
    if samples is not None:
        return samples
    samples = _sidecar_samples(path, step)
    if samples is not None:
        return samples
    from openpitch.core.fingerprint import fingerprint
    from openpitch.core.video.probe import probe

    steps = probe(path).provenance
    if not steps or steps[-1].op != "join" or not steps[-1].inputs:
        return None
    join = steps[-1]
    tb = Fraction(join.source.time_base)
    out: list[ExposureSample] = []
    for part in join.inputs:
        file = path.parent / part.source.file_name
        if not file.is_file() or fingerprint(file) != part.source.content_hash:
            continue
        offset = float((part.start or 0) * tb) - float(
            part.part_start * Fraction(part.source.time_base)
        )
        out.extend(_read_samples(file, step, offset) or [])
    return out or None


def exposure_summary(
    path: str | os.PathLike[str], step: float = EXPOSURE_STEP
) -> ExposureSummary | None:
    """``read_exposure`` summarized for ``path``'s video stream; None if not DJI."""
    from openpitch.core.video.probe import probe

    samples = read_exposure(path, step)
    if not samples:
        return None
    info = probe(path)
    fps = info.fps_avg or info.fps_nominal
    return summarize_exposure(
        samples,
        fps=float(fps) if fps else None,
        time_base=Fraction(info.time_base),
        start_pts=0,
        step=step,
    )
