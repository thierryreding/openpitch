# SPDX-License-Identifier: GPL-3.0-or-later
"""Join the files of a split recording into one, by stream copy (docs/decisions/0015).

Action cameras split long recordings (the Osmo Action 6 at 16 GiB, about 28 minutes at
4K60). The split is frame-exact, but each file's timestamps restart at 0. ``join``
copies the parts into one file, with each part's timestamps shifted by the length of
the parts before it, so the timeline is continuous: no gap and no pts twice.

- Video: every packet of every part, unchanged. A part ends at its video duration (the
  container's stream duration), and the next part's first frame starts there.
- Audio: each part's audio keeps its position relative to its own video, so audio and
  video stay as in sync as in the part played on its own. Audio packets that start at
  or after the end of a part's video (the cameras write up to about one AAC packet
  more audio than video) are dropped, and so is audio before a later part's first frame
  (encoder priming), so the audio has no overlap at a join.
- Other tracks are dropped: the MP4 muxer cannot carry DJI's data tracks (``CAM meta``,
  ``CAM dbgi``: unknown codecs) by stream copy, PyAV does not write a timecode track,
  and the MJPEG cover image is not needed. The DJI header (camera, serial, FOV,
  stabilization) of the first part is kept in a container tag (``dji.HEADER_KEY``),
  which ``dji.read_header`` reads.
- The joined file carries its lineage (docs/decisions/0010): a ``join`` step whose
  ``inputs`` are the parts, with where each starts (``ProvenanceStep.part_at``).
- Proxies: when every part has a camera proxy (DJI ``.LRF``), they are joined the same
  way into the joined file's proxy, cut at each part's video end so that the proxy
  follows the joined timeline exactly.
- Annotations of the parts (pitch area views and events, events shifted by their part's
  start) are carried over when the joined file has none yet. Analyses are not: they
  are made again on the joined file.

The output is written to a temporary name and renamed when complete, so a failed or
cancelled join leaves no half file. It is not ``faststart`` (that would rewrite the
whole file once more): the joined file is a working copy, not for streaming.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
from pydantic import BaseModel

from openpitch.core.video import dji
from openpitch.core.video.clip import output_format
from openpitch.core.video.metadata import recording_tags
from openpitch.core.video.provenance import ProvenanceStep

#: Data tracks the MP4 muxer cannot carry by stream copy, by handler name.
DROPPED_TRACKS = ("CAM meta", "CAM dbgi")
#: The camera clock of the next part must follow the last frame of the previous one
#: within this many frame intervals (it steps by exactly one at a split).
CLOCK_TOLERANCE = 0.5


class JoinError(ValueError):
    """The files do not continue each other (``problems``), or cannot be joined."""

    def __init__(self, message: str, problems: list[str] | None = None) -> None:
        super().__init__(message)
        self.problems = problems or []


class JoinedPart(BaseModel):
    path: str
    content_hash: str
    #: Where its first frame is on the joined timeline, in seconds and in pts of the
    #: joined file's video time base.
    start_s: float
    start_pts: int
    duration_s: float
    frames: int


class CarriedAnnotations(BaseModel):
    #: The joined file's annotations file, if one was written.
    path: str | None = None
    #: Annotations files of parts read.
    sources: list[str] = []
    views: int = 0
    events: int = 0
    #: Why nothing was carried, e.g. the joined file already has annotations.
    note: str | None = None


class JoinResult(BaseModel):
    output: str
    output_bytes: int
    parts: list[JoinedPart]
    duration_s: float
    frames: int
    #: "copied" or "none".
    audio: str
    #: Tracks written ("video", "audio") and tracks left out.
    tracks: list[str]
    dropped: list[str]
    #: Problems found by the continuity check and overridden with ``force``.
    forced: list[str] = []
    #: The joined proxy, or why there is none.
    proxy: str | None = None
    proxy_note: str | None = None
    annotations: CarriedAnnotations | None = None
    seconds: float


def default_output(first: str | os.PathLike[str]) -> Path:
    """``<first part's stem>_joined<ext>`` next to the first part."""
    first = Path(first)
    return first.with_name(f"{first.stem}_joined{first.suffix}")


def find_parts(path: str | os.PathLike[str]) -> list[Path]:
    """``path`` and the files in its folder that continue its recording after it
    (``openpitch.core.video.footage``), also when they are joined already."""
    from openpitch.core.video.footage import check_footage

    path = Path(path)
    report = check_footage([path.parent])
    for rec in report.recordings:
        # Already joined: the parts as they were joined, so that joining again finds
        # the output in the way.
        files = [Path(f) for f in rec.parts or rec.files]
        for i, f in enumerate(files):
            if f.resolve() == path.resolve():
                return files[i:]
    return [path]


# -- checking ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Info:
    path: Path
    codec: str
    extradata: bytes
    size: tuple[int, int]
    pix_fmt: str | None
    time_base: Fraction
    fps: Fraction | None
    #: Video pts of the first frame and the video duration (pts).
    start: int
    duration: int
    frames: int
    #: codec, rate, layout, extradata of the first audio stream, or None.
    audio: tuple[str, int, str, bytes] | None
    audio_time_base: Fraction | None
    metadata: dict[str, str]
    other: list[str]


def _info(path: Path) -> _Info:
    try:
        with av.open(str(path)) as c:
            if not c.streams.video:
                raise JoinError(f"{path}: no video stream")
            v = c.streams.video[0]
            cc = v.codec_context
            duration = v.duration
            if not duration and c.duration:
                duration = round(Fraction(c.duration, 1_000_000) / v.time_base)
            if not duration:
                raise JoinError(f"{path}: the video stream has no duration")
            a = c.streams.audio[0] if c.streams.audio else None
            audio = None
            if a is not None:
                ac = a.codec_context
                audio = (ac.name, ac.sample_rate, ac.layout.name, bytes(ac.extradata or b""))
            other = []
            for s in c.streams:
                if s is v or s is a:
                    continue
                name = s.metadata.get("handler_name")
                if s.type == "video":
                    other.append("cover image" if s.codec_context.name == "mjpeg" else "video")
                elif name == "TimeCodeHandler":
                    other.append("timecode")
                elif name:
                    other.append(name)
                elif s.type == "audio":
                    other.append("audio")
            return _Info(
                path=path,
                codec=cc.name,
                extradata=bytes(cc.extradata or b""),
                size=(cc.width, cc.height),
                pix_fmt=cc.pix_fmt,
                time_base=Fraction(v.time_base),
                fps=Fraction(v.average_rate) if v.average_rate else None,
                start=v.start_time or 0,
                duration=int(duration),
                frames=v.frames,
                audio=audio,
                audio_time_base=Fraction(a.time_base) if a is not None else None,
                metadata=dict(c.metadata),
                other=other,
            )
    except av.error.FFmpegError as e:
        raise JoinError(f"{path}: {e}") from e


def _stream_problems(a: _Info, b: _Info) -> list[str]:
    """Differences that make a stream copy of ``b`` after ``a`` fail or play wrong."""
    x, y = a.path.name, b.path.name
    out = []
    if (a.codec, a.size, a.pix_fmt) != (b.codec, b.size, b.pix_fmt):
        out.append(
            f"{y} is {b.codec} {b.size[0]}x{b.size[1]} {b.pix_fmt}, {x} {a.codec}"
            f" {a.size[0]}x{a.size[1]} {a.pix_fmt}"
        )
    elif a.extradata != b.extradata:
        out.append(f"{y} has other codec parameters (SPS/PPS) than {x}")
    if a.fps is not None and b.fps is not None and a.fps != b.fps:
        out.append(f"{y} has {float(b.fps):.3f} fps, {x} {float(a.fps):.3f}")
    if (a.audio is None) != (b.audio is None):
        out.append(f"{y if b.audio is None else x} has no audio")
    elif a.audio is not None and a.audio != b.audio:
        out.append(f"{y} has other audio ({b.audio[0]} {b.audio[1]} Hz {b.audio[2]}) than {x}")
    return out


#: ``_clock_problem`` when a file has no camera clock.
_NO_CLOCK = "no camera clock"


def _clock_problem(a: Path, b: Path) -> str | None:
    """For DJI files: why the camera clock does not step by one frame from ``a`` to
    ``b`` (None: it does), or ``_NO_CLOCK``."""
    from openpitch.core.video.dji import camera_clocks

    ca, cb = camera_clocks(a), camera_clocks(b)
    if ca is None or cb is None:
        return _NO_CLOCK
    step = cb[0] - ca[1]
    interval = ca[2]
    if abs(step - interval) > CLOCK_TOLERANCE * interval:
        return (
            f"the camera clock jumps {step / 1e6:+.3f} s from the last frame of {a.name}"
            f" to the first of {b.name} (one frame is {interval / 1e6:.4f} s)"
        )
    return None


def check_parts(paths: list[Path]) -> list[str]:
    """Why ``paths`` (in order) are not one recording split into files; empty if they
    are. Checks the streams (codec and its parameters, size, frame rate, audio), that
    each file starts where the previous one ends (``footage.continuation_problem``) and,
    for DJI files, the camera clock."""
    from openpitch.core.video.footage import continuation_problem, read_file

    infos = [_info(p) for p in paths]
    problems: list[str] = []
    files = []
    for p in paths:
        try:
            files.append(read_file(p))
        except (ValueError, OSError) as e:
            raise JoinError(str(e)) from e
    for i in range(1, len(paths)):
        problems += _stream_problems(infos[i - 1], infos[i])
        # The camera clock, where there is one, is exact; else the files' times count.
        clock = _clock_problem(paths[i - 1], paths[i])
        if clock is not None and clock is not _NO_CLOCK:
            problems.append(clock)
        why = continuation_problem(files[i - 1], files[i], times=clock is _NO_CLOCK)
        if why is not None:
            problems.append(why)
    return problems


# -- copying ----------------------------------------------------------------------------


@dataclass(frozen=True)
class _Part:
    info: _Info
    #: Where its first frame goes on the joined timeline (seconds).
    start: Fraction
    #: Video packets at or after this (seconds from the part's first frame) are left
    #: out; None keeps all.
    cut: Fraction | None
    #: Audio packets starting at or after this (seconds from the part's first frame)
    #: are left out; None keeps all.
    audio_end: Fraction | None


def _concat(
    parts: list[_Part],
    tmp: Path,
    muxer: str,
    options: dict[str, str],
    *,
    audio: bool,
    metadata: dict[str, str],
    report,
) -> tuple[int, list[int]]:
    """Copy the parts into ``tmp``. Returns the frames written and the frames per part."""
    total = sum(max(1, p.info.path.stat().st_size) for p in parts)
    done_bytes = 0
    frames = 0
    per_part: list[int] = []
    first = parts[0].info
    vtb = first.time_base
    with av.open(str(tmp), "w", format=muxer, options=options) as out:
        for key, value in metadata.items():
            out.metadata[key] = value
        vout = aout = None
        atb: Fraction | None = None
        last_vdts: int | None = None
        last_adts: int | None = None
        for k, part in enumerate(parts):
            info = part.info
            with av.open(str(info.path)) as inp:
                vin = inp.streams.video[0]
                ain = inp.streams.audio[0] if audio and inp.streams.audio else None
                if k == 0:
                    vout = out.add_stream_from_template(vin)
                    if vin.codec_context.name == "hevc" and muxer in ("mp4", "mov"):
                        vout.codec_context.codec_tag = "hvc1"
                    if ain is not None:
                        aout = out.add_stream_from_template(ain)
                        atb = Fraction(ain.time_base)
                in_vtb = Fraction(vin.time_base)
                v_zero = info.start  # part pts of its first frame
                v_shift = round(part.start / vtb)
                v_cut = None if part.cut is None else v_zero + part.cut / in_vtb
                dropped_video = False
                if ain is not None and aout is not None:
                    in_atb = Fraction(ain.time_base)
                    a_zero = v_zero * in_vtb  # seconds of the first frame in the part
                    a_shift = round(part.start / atb)  # type: ignore[operator]
                    a_end = None if part.audio_end is None else a_zero + part.audio_end
                streams = [s for s in (vin, ain) if s is not None]
                count = 0
                for packet in inp.demux(*streams):
                    count += 1
                    if count % 256 == 0 and packet.pos is not None and packet.pos >= 0:
                        report(min(0.999, (done_bytes + packet.pos) / total))
                    if packet.dts is None or packet.pts is None:
                        continue
                    if packet.stream is vin:
                        if v_cut is not None and packet.pts >= v_cut:
                            dropped_video = True
                            continue
                        if dropped_video:
                            raise JoinError(
                                f"{info.path}: a frame after the cut at"
                                f" {float(part.cut):.3f} s is needed to decode one before it"
                            )
                        duration = packet.duration
                        pts = v_shift + _rescale(packet.pts - v_zero, in_vtb, vtb)
                        dts = v_shift + _rescale(packet.dts - v_zero, in_vtb, vtb)
                        if last_vdts is not None and dts <= last_vdts:
                            raise JoinError(
                                f"{info.path}: video timestamps overlap the previous part"
                                " (its duration in the container is wrong?)"
                            )
                        packet.time_base = vtb
                        packet.pts, packet.dts = pts, dts
                        if duration:
                            packet.duration = _rescale(duration, in_vtb, vtb)
                        last_vdts = dts
                        packet.stream = vout
                        out.mux(packet)
                        frames += 1
                    else:
                        t = packet.pts * in_atb
                        if k > 0 and t < a_zero:
                            continue  # priming before the part's first frame
                        if a_end is not None and t >= a_end:
                            continue  # after the part's video
                        duration = packet.duration
                        pts = a_shift + _rescale(packet.pts, in_atb, atb) - round(a_zero / atb)
                        dts = a_shift + _rescale(packet.dts, in_atb, atb) - round(a_zero / atb)
                        if last_adts is not None and dts <= last_adts:
                            continue  # would overlap the previous part's audio
                        packet.time_base = atb
                        packet.pts, packet.dts = pts, dts
                        if duration:
                            packet.duration = _rescale(duration, in_atb, atb)
                        last_adts = dts
                        packet.stream = aout
                        out.mux(packet)
            per_part.append(frames - sum(per_part))
            done_bytes += max(1, info.path.stat().st_size)
            report(min(0.999, done_bytes / total))
    return frames, per_part


def _rescale(value: int, src: Fraction, dst: Fraction | None) -> int:
    if dst is None or src == dst:
        return value
    return round(value * src / dst)


def _write(parts, output: Path, muxer, options, *, audio, metadata, report):
    tmp = output.with_name(f".{output.name}.partial")
    try:
        result = _concat(parts, tmp, muxer, options, audio=audio, metadata=metadata, report=report)
        os.replace(tmp, output)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return result


def _step(infos: list[_Info], hashes: list[str], starts: list[int]) -> ProvenanceStep:
    from openpitch.core.video.provenance import SourceRef, StepInput, make_step

    first = infos[0]
    step = make_step(
        "join", first.path, hashes[0], first.size[0], first.size[1], first.time_base, 0
    )

    def ref(info: _Info, content_hash: str) -> SourceRef:
        tb = info.time_base
        return SourceRef(
            content_hash=content_hash,
            file_name=info.path.name,
            width=info.size[0],
            height=info.size[1],
            time_base=f"{tb.numerator}/{tb.denominator}",
        )

    inputs = [
        StepInput(source=ref(info, h), start=start, part_start=info.start)
        for info, h, start in zip(infos, hashes, starts, strict=True)
    ]
    return step.model_copy(update={"inputs": inputs})


def join(
    paths: list[str | os.PathLike[str]],
    output: str | os.PathLike[str] | None = None,
    *,
    force: bool = False,
    proxy: bool = True,
    annotations: bool = True,
    audio: bool = True,
    progress=None,
    cancel=None,
) -> JoinResult:
    """Join ``paths`` (the parts of one recording, in order) into ``output`` (a job,
    see ``openpitch.core.jobs``). Default output: ``default_output``.

    Raises ``JoinError`` if the parts do not continue each other (unless ``force``) or
    the output exists. See the module docstring for what is copied.
    """
    from openpitch.core.fingerprint import fingerprint
    from openpitch.core.jobs import checked_progress
    from openpitch.core.video.provenance import add_step

    started = time.perf_counter()
    parts_in = [Path(p) for p in paths]
    if len(parts_in) < 2:
        raise JoinError("joining needs at least two files")
    if len({p.resolve() for p in parts_in}) != len(parts_in):
        raise JoinError("a file is given twice")
    out_path = Path(output) if output is not None else default_output(parts_in[0])
    muxer, options = output_format(out_path)
    if "movflags" in options:
        options["movflags"] = options["movflags"].replace("+faststart", "")
    if out_path.exists():
        raise JoinError(f"{out_path} exists, not overwriting it")
    if any(out_path.resolve() == p.resolve() for p in parts_in):
        raise JoinError("the output would overwrite a part")
    report = checked_progress(progress, cancel)
    report(0.0)

    problems = check_parts(parts_in)
    if problems and not force:
        raise JoinError("the files do not continue each other: " + "; ".join(problems), problems)
    infos = [_info(p) for p in parts_in]
    if any(i.time_base != infos[0].time_base for i in infos) and not force:
        raise JoinError("the parts' video time bases differ")
    hashes = [fingerprint(p) for p in parts_in]

    # Where each part starts on the joined timeline: after the video of the ones before.
    vtb = infos[0].time_base
    starts_s: list[Fraction] = []
    t = infos[0].start * vtb
    for info in infos:
        starts_s.append(t)
        t += info.duration * info.time_base
    starts = [round(s / vtb) for s in starts_s]
    last = len(infos) - 1
    plan = [
        _Part(
            info,
            start,
            cut=None,
            audio_end=None if k == last else info.duration * info.time_base,
        )
        for k, (info, start) in enumerate(zip(infos, starts_s, strict=True))
    ]
    step = _step(infos, hashes, starts)
    first_meta = infos[0].metadata
    metadata = recording_tags(first_meta)

    add_step(first_meta, metadata, step)
    # The DJI header lives in the CAM meta track, which cannot be copied: keep it as a
    # tag, so the FOV and stabilization of the joined file stay known.
    header = dji.read_header(parts_in[0])
    if header is not None:
        metadata[dji.HEADER_KEY] = dji.header_tag(header)

    # The proxy first (about a tenth of the size), so that a failed or cancelled join
    # leaves neither file.
    proxies = _proxy_paths(parts_in, out_path) if proxy else None
    weight = 0.0 if not proxies else 0.08
    proxy_path = proxy_note = None
    if not proxy:
        proxy_note = "not wanted"
    elif proxies is None:
        proxy_note = _no_proxy_reason(parts_in, out_path)
    else:
        try:
            proxy_path = _join_proxies(proxies[0], proxies[1], plan, lambda f: report(f * weight))
        except JoinError as e:
            proxy_note = str(e)
    try:
        frames, per_part = _write(
            plan,
            out_path,
            muxer,
            options,
            audio=audio,
            metadata=metadata,
            report=lambda f: report(weight + f * (1 - weight)),
        )
    except BaseException:
        if proxy_path is not None:
            proxy_path.unlink(missing_ok=True)
        raise
    has_audio = audio and infos[0].audio is not None
    tracks = ["video"]
    if has_audio:
        tracks.append("audio")
    dropped = sorted({o for i in infos for o in i.other})
    if infos[0].audio is not None and not audio:
        dropped.insert(0, "audio")

    carried = None
    if annotations:
        carried = carry_annotations(parts_in, hashes, out_path, step)
    report(1.0)
    total_s = float(sum(i.duration * i.time_base for i in infos))
    return JoinResult(
        output=str(out_path),
        output_bytes=out_path.stat().st_size,
        parts=[
            JoinedPart(
                path=str(info.path),
                content_hash=h,
                start_s=float(s),
                start_pts=pts,
                duration_s=float(info.duration * info.time_base),
                frames=n,
            )
            for info, h, s, pts, n in zip(infos, hashes, starts_s, starts, per_part, strict=True)
        ],
        duration_s=total_s,
        frames=frames,
        audio="copied" if has_audio else "none",
        tracks=tracks,
        dropped=dropped,
        forced=problems,
        proxy=None if proxy_path is None else str(proxy_path),
        proxy_note=proxy_note,
        annotations=carried,
        seconds=time.perf_counter() - started,
    )


# -- proxies ----------------------------------------------------------------------------


def _proxy_paths(parts: list[Path], output: Path) -> tuple[list[Path], Path] | None:
    """The parts' camera proxies and where the joined one goes, or None."""
    from openpitch.core.video.proxy import camera_proxy

    if output.suffix.lower() != ".mp4":
        return None
    found = [camera_proxy(p) for p in parts]
    if any(f is None for f in found):
        return None
    suffix = found[0].suffix  # type: ignore[union-attr]
    target = output.with_suffix(suffix)
    if target.exists():
        return None
    return found, target  # type: ignore[return-value]


def _no_proxy_reason(parts: list[Path], output: Path) -> str:
    from openpitch.core.video.proxy import camera_proxy

    if output.suffix.lower() != ".mp4":
        return "camera proxies are found only next to .mp4 files"
    missing = [p.name for p in parts if camera_proxy(p) is None]
    if missing:
        return "no camera proxy (.LRF) for " + ", ".join(missing)
    return f"{output.with_suffix('.LRF').name} exists, not overwriting it"


def _join_proxies(proxies: list[Path], target: Path, plan: list[_Part], report) -> Path:
    """Join the camera proxies on the joined file's timeline: each starts where its part
    starts and is cut at its part's video end (an LRF runs up to one frame longer)."""
    infos = [_info(p) for p in proxies]
    for i in range(1, len(infos)):
        problems = _stream_problems(infos[i - 1], infos[i])
        # The proxy's audio is not copied: only the video matters.
        problems = [p for p in problems if "audio" not in p]
        if problems:
            raise JoinError("proxies not joined: " + "; ".join(problems))
    last = len(plan) - 1
    parts = [
        _Part(
            info,
            part.start,
            cut=None if k == last else part.info.duration * part.info.time_base,
            audio_end=None,
        )
        for k, (info, part) in enumerate(zip(infos, plan, strict=True))
    ]
    _write(parts, target, "mp4", {}, audio=False, metadata={}, report=report)
    return target


# -- annotations ------------------------------------------------------------------------


def carry_annotations(
    parts: list[Path], hashes: list[str], output: Path, step: ProvenanceStep
) -> CarriedAnnotations:
    """Copy the parts' views (pitch area) and events to the joined file's annotations,
    events shifted by their part's start. Only when the joined file has none yet; a
    view of a later part is taken only if no earlier part had one with its id. Deleted
    or rejected events are not carried."""
    from openpitch.core.fingerprint import fingerprint
    from openpitch.core.schema.annotations import (
        Annotations,
        AnnotationsError,
        VideoRef,
        find_annotations,
        locate,
    )

    content_hash = fingerprint(output)
    if find_annotations(content_hash, output) is not None:
        return CarriedAnnotations(note="the joined file already has annotations")
    tb = Fraction(step.source.time_base)
    loaded = []
    for k, (path, h) in enumerate(zip(parts, hashes, strict=True)):
        found = find_annotations(h, path)
        if found is None:
            continue
        try:
            ann = Annotations.load(found)
        except (AnnotationsError, OSError):
            continue
        if ann.header.video.content_hash != h:
            continue
        loaded.append((k, found, ann))
    if not loaded:
        return CarriedAnnotations(note="no part has annotations")
    target = locate(output, content_hash)
    ref = VideoRef(content_hash=content_hash, path_hint=output.name, time_base=str(tb))
    from openpitch.core.video.probe import probe

    joined = Annotations.open(target, ref, derived_from=probe(output).provenance)
    result = CarriedAnnotations(path=str(target), sources=[str(f) for _, f, _ in loaded])
    assert step.inputs is not None
    for k, _, ann in loaded:
        part = step.inputs[k]
        part_tb = Fraction(ann.header.video.time_base)

        def shift(pts: int | None, part=part, part_tb=part_tb) -> int | None:
            if pts is None:
                return None
            return (part.start or 0) + round((pts - part.part_start) * part_tb / tb)

        for view in ann.views:
            if joined.view(view.id) is None:
                joined.put_view(view)
                result.views += 1
        for event in ann.events:
            joined.put(
                event.model_copy(
                    update={
                        "pts": shift(event.pts),
                        "pts_start": shift(event.pts_start),
                        "pts_end": shift(event.pts_end),
                    }
                )
            )
            result.events += 1
    return result
