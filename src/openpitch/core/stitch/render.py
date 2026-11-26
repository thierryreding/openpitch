# SPDX-License-Identifier: GPL-3.0-or-later
"""Render a clip of a panorama through its camera path as a normal video
(docs/decisions/0016, docs/design/panorama.md, "Rendering clips").

The clip covers the same frames a stream-copy export would (keyframe-snapped,
docs/decisions/0006), so Studio's preview matches it. Every frame is decoded from the
panorama, seen through the path's view at its pts (``PathCurve``, clamped to the
panorama like Studio's view) and encoded, 1920x1080 H.264 by default with the recode
encoders (NVENC when it works here). Per frame the view changes, so its maps are made
per frame:

- ``torch`` (a CUDA GPU): the view's rays and their panorama positions are computed on
  the GPU for every pixel, sampled with ``grid_sample`` and converted to yuv420p there.
- ``coarse`` (CPU): the maps every 8th pixel, interpolated (``coarse_view_maps``,
  under a hundredth of a pixel off), and OpenCV's ``remap``.

Audio is copied. The output's lineage gets a ``view`` step (docs/decisions/0010) that
records the camera path, so it can be told apart from the panorama and mapped back.

Rendering from the cameras' originals through the stitch geometry is not done yet.
"""

from __future__ import annotations

import os
import threading
import time
from fractions import Fraction
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from openpitch.core.schema.annotations import CameraPath
from openpitch.core.stitch.camerapath import PathCurve, fits
from openpitch.core.stitch.panorama import PanoramaLayout
from openpitch.core.stitch.view import View, clamp_view, coarse_view_maps, find_layout

Maps = Literal["auto", "torch", "coarse"]


class RenderSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    width: int = 1920
    height: int = 1080
    codec: str = "h264"
    #: "auto" (NVENC if it works here, else software), "software" or "nvenc".
    encoder: str = "auto"
    profile: str = "normal"
    quality: int | None = None
    preset: str | None = None
    #: Hardware decoding of the panorama: a device type, "auto" or None.
    hwaccel: str | None = "auto"
    audio: bool = True
    #: How the per-frame view is made: "torch" (GPU), "coarse" (CPU) or "auto".
    maps: Maps = "auto"
    #: Pixels between the coarse map's samples.
    coarse_step: int = 8
    keyframe_seconds: float = 5.0


class RenderResult(BaseModel):
    input: str
    output: str
    output_bytes: int
    #: The rendered range on the source timeline (keyframe-snapped, Out exclusive).
    pts_in: int
    pts_out: int
    frames: int
    width: int
    height: int
    encoder: str
    decoder: str
    maps: str
    audio: str
    #: False: the path was made for another layout of the panorama (a re-stitch).
    fits: bool | None
    seconds: float

    @property
    def fps(self) -> float:
        return self.frames / self.seconds if self.seconds > 0 else 0.0


def torch_maps_available() -> bool:
    from openpitch.core.stitch.panorama import torch_available

    return torch_available()


class TorchViews:
    """Views of panorama frames on a CUDA GPU: per frame, the rays of the view, their
    panorama positions and ``grid_sample``, then yuv420p on the GPU."""

    def __init__(self, layout: PanoramaLayout, width: int, height: int, device: str = "cuda"):
        import torch

        self.torch = torch
        self.layout = layout
        self.device = torch.device(device)
        self.width, self.height = width, height
        u = torch.arange(width, device=self.device, dtype=torch.float32) + 0.5
        v = torch.arange(height, device=self.device, dtype=torch.float32) + 0.5
        self.x = (u - width / 2)[None, :]
        self.y = (v - height / 2)[:, None]

    def grid(self, view: View, size: tuple[int, int]):
        """The ``grid_sample`` grid ``(1, H, W, 2)`` of ``view`` on an image of ``size``."""
        from openpitch.core.stitch.view import _rotation

        torch = self.torch
        f = view.focal
        m = _rotation(view).tolist()
        x, y = self.x / f, self.y / f
        dx = m[0][0] * x + m[0][1] * y + m[0][2]
        dy = m[1][0] * x + m[1][1] * y + m[1][2]
        dz = m[2][0] * x + m[2][1] * y + m[2][2]
        theta = torch.atan2(dx, dz)
        h = dy / torch.hypot(dx, dz)
        lay = self.layout
        px = (theta - lay.theta0) * (lay.focal * size[0] / lay.width)
        py = (h - lay.h0) * (lay.focal * size[1] / lay.height)
        gx = px * (2.0 / size[0]) - 1
        gy = py * (2.0 / size[1]) - 1
        return torch.stack([gx, gy], dim=-1)[None]

    def render_yuv420(self, image: np.ndarray, view: View) -> np.ndarray:
        from openpitch.core.stitch.panorama import tensor_yuv420

        torch = self.torch
        t = torch.from_numpy(image).to(self.device, non_blocking=True)
        t = t.permute(2, 0, 1)[None].float()
        grid = self.grid(view, (image.shape[1], image.shape[0]))
        out = torch.nn.functional.grid_sample(
            t, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        return tensor_yuv420(out[0])


def _frame_maker(layout: PanoramaLayout, settings: RenderSettings):
    """(name, function(image, view) -> an encoder frame)."""
    from openpitch.core.stitch.run import _rgb_frame, _yuv_frame
    from openpitch.core.stitch.view import remap

    mode = settings.maps
    if mode == "torch" and not torch_maps_available():
        raise ValueError("rendering on the GPU needs torch with a CUDA GPU (the gpu extra)")
    if mode == "torch" or (mode == "auto" and torch_maps_available()):
        views = TorchViews(layout, settings.width, settings.height)

        def on_gpu(image: np.ndarray, view: View):
            return _yuv_frame(views.render_yuv420(image, view))

        return "torch", on_gpu

    def on_cpu(image: np.ndarray, view: View):
        size = (image.shape[1], image.shape[0])
        maps = coarse_view_maps(layout, view, size, settings.coarse_step)
        return _rgb_frame(remap(image, maps))

    return "coarse", on_cpu


def _views(layout: PanoramaLayout, path: CameraPath, settings: RenderSettings):
    curve = PathCurve(path)

    def at(pts: int) -> View:
        yaw, pitch, fov = curve.at(pts)
        view = View(yaw=yaw, pitch=pitch, fov=fov, width=settings.width, height=settings.height)
        return clamp_view(layout, view)

    return at


def render_clip(
    src: str | os.PathLike[str],
    dst: str | os.PathLike[str],
    pts_in: int,
    pts_out: int,
    path: CameraPath,
    settings: RenderSettings | None = None,
    *,
    layout: PanoramaLayout | None = None,
    index=None,
    progress=None,
) -> RenderResult:
    """Render the markers ``[pts_in, pts_out)`` of the panorama ``src`` through ``path``
    to ``dst`` (MP4, MOV or MKV by its extension). Writes to a temporary name and
    renames it on success, so an interrupted render leaves nothing behind."""
    from openpitch.core.video import load_frame_index
    from openpitch.core.video.clip import output_format, plan_clip

    src, dst = Path(src), Path(dst)
    settings = settings or RenderSettings()
    if settings.width % 2 or settings.height % 2:
        raise ValueError("the picture size must be even")
    muxer, mux_options = output_format(dst)
    if src.resolve() == dst.resolve():
        raise ValueError("output would overwrite the input")
    layout = layout or find_layout(src)
    if layout is None:
        raise ValueError(f"{src.name} is not a panorama (no layout found)")
    index = index or load_frame_index(src)
    snapped = plan_clip(index, pts_in, pts_out)
    tmp = dst.with_name(f".{dst.name}.partial")
    started = time.perf_counter()
    try:
        out = _render(
            src, tmp, muxer, mux_options, index, snapped, layout, path, settings, progress
        )
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    frames, encoder, decoder, maps, audio = out
    return RenderResult(
        input=str(src),
        output=str(dst),
        output_bytes=dst.stat().st_size,
        pts_in=snapped.pts_in,
        pts_out=snapped.pts_out,
        frames=frames,
        width=settings.width,
        height=settings.height,
        encoder=encoder,
        decoder=decoder,
        maps=maps,
        audio=audio,
        fits=fits(path, layout),
        seconds=time.perf_counter() - started,
    )


def _render(src, tmp, muxer, mux_options, index, snapped, layout, path, settings, progress):
    import av
    from av.video.frame import PictureType

    from openpitch.core.fingerprint import fingerprint
    from openpitch.core.video import VideoDecoder
    from openpitch.core.video.decode import decode_ahead
    from openpitch.core.video.metadata import recording_tags
    from openpitch.core.video.provenance import add_step, make_step
    from openpitch.core.video.recode import (
        DEFAULT_PRESET,
        PROFILES,
        encoder_options,
        resolve_encoder,
    )

    size = (settings.width, settings.height)
    encoder, family = resolve_encoder(settings.codec, settings.encoder, size)
    quality = settings.quality or PROFILES[settings.profile][family]
    preset = settings.preset or DEFAULT_PRESET[family]
    maps_name, make_frame = _frame_maker(layout, settings)
    view_at = _views(layout, path, settings)
    first, end = snapped.snapped.start, snapped.snapped.end
    k_in = snapped.pts_in
    tb = index.time_base
    total = max(1, end - first)
    with (
        av.open(str(src)) as inp,
        av.open(str(tmp), "w", format=muxer, options=dict(mux_options)) as out,
        VideoDecoder(src, index=index, hwaccel=settings.hwaccel) as decoder,
    ):
        vin = inp.streams[index.stream_index]
        ain = inp.streams.audio[0] if inp.streams.audio and settings.audio else None
        start_s = float((k_in - index.pts_of(0)) * tb)
        for key, value in recording_tags(inp.metadata, start_s).items():
            out.metadata[key] = value
        step = make_step(
            "view",
            src,
            index.content_hash or fingerprint(src),
            vin.codec_context.width,
            vin.codec_context.height,
            tb,
            k_in,
        ).model_copy(
            update={
                "view": {
                    "width": settings.width,
                    "height": settings.height,
                    "projection": "rectilinear",
                    "camera_path": path.model_dump(mode="json", exclude_none=True),
                }
            }
        )
        add_step(inp.metadata, out.metadata, step)

        rate = vin.average_rate or vin.base_rate or Fraction(30)
        stream = out.add_stream(encoder, rate=rate)
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.time_base = tb
        cc = stream.codec_context
        cc.time_base = tb
        cc.color_range, cc.colorspace, cc.color_primaries, cc.color_trc = 1, 1, 1, 1
        stream.options = encoder_options(family, quality, preset)
        cc.gop_size = max(1, round(float(rate) * settings.keyframe_seconds))

        audio_mode = "none"
        aout = None
        if ain is not None:
            from openpitch.core.video.clip import _MP4_AUDIO

            if muxer == "matroska" or ain.codec_context.name in _MP4_AUDIO:
                aout = out.add_stream_from_template(ain)
                audio_mode = "copied"
            else:
                audio_mode = "dropped"
        end_pts = snapped.pts_out
        audio = (
            _audio_packets(inp, ain, aout, float(k_in * tb), float(end_pts * tb))
            if aout is not None
            else iter(())
        )
        pending = next(audio, None)

        stop = threading.Event()
        frames = decode_ahead(decoder, [(first, end)], 1, stop, name="openpitch-render")
        written = 0
        # Encoded and muxed on this thread, interleaved with the audio; decoding runs
        # ahead on a thread of its own.
        try:
            for decoded in frames:
                frame = make_frame(decoded.image, view_at(int(decoded.pts)))
                frame.pts = int(decoded.pts) - k_in
                frame.time_base = tb
                frame.pict_type = PictureType.NONE
                frame.color_range = 1
                frame.colorspace = 1
                for packet in stream.encode(frame):
                    out.mux(packet)
                written += 1
                t = float((decoded.pts - k_in) * tb)
                while pending is not None and pending[0] <= t:
                    out.mux(pending[1])
                    pending = next(audio, None)
                if progress is not None:
                    progress(min(0.999, written / total))
        finally:
            stop.set()
            frames.close()
        for packet in stream.encode(None):
            out.mux(packet)
        while pending is not None:
            out.mux(pending[1])
            pending = next(audio, None)
    if progress is not None:
        progress(1.0)
    return written, encoder, decoder.hwaccel or "software", maps_name, audio_mode


def _audio_packets(inp, ain, aout, start_s: float, end_s: float):
    """Audio packets in ``[start_s, end_s)`` (seconds of the source timeline), shifted
    so ``start_s`` is 0 and moved to ``aout``, as ``(seconds, packet)``. Read by a demuxer
    of its own, so the video decoder is not disturbed."""
    tb = ain.time_base
    shift = round(Fraction(start_s) / tb)
    inp.seek(max(0, round(Fraction(max(0.0, start_s - 1)) / tb)), stream=ain, backward=True)
    for packet in inp.demux(ain):
        if packet.pts is None or packet.dts is None:
            continue
        t = float(packet.pts * tb)
        if t + float((packet.duration or 0) * tb) <= start_s:
            continue
        if t >= end_s:
            break
        packet.pts -= shift
        packet.dts -= shift
        packet.stream = aout
        yield max(0.0, float(packet.dts * tb)), packet


class RenderRequest(BaseModel):
    """One clip to render: markers ``[pts_in, pts_out)``, its path and the output."""

    model_config = ConfigDict(frozen=True)

    dst: str
    pts_in: int
    pts_out: int
    path: CameraPath


def render_clips(
    src: str | os.PathLike[str],
    requests: list[RenderRequest],
    settings: RenderSettings | None = None,
    *,
    progress=None,
    cancel=None,
) -> list[RenderResult]:
    """Render several clips of one panorama in turn (a job, ``openpitch.core.jobs``)."""
    from openpitch.core.jobs import checked_progress
    from openpitch.core.video import load_frame_index
    from openpitch.core.video.clip import plan_clip

    index = load_frame_index(src)
    layout = find_layout(src)
    report = checked_progress(progress, cancel)
    report(0.0)
    sizes = [max(1, len(plan_clip(index, r.pts_in, r.pts_out).snapped)) for r in requests]
    total, done, results = sum(sizes), 0, []
    for request, n in zip(requests, sizes, strict=True):

        def step(fraction: float, done=done, n=n) -> None:
            report((done + fraction * n) / total)

        results.append(
            render_clip(
                src,
                request.dst,
                request.pts_in,
                request.pts_out,
                request.path,
                settings,
                layout=layout,
                index=index,
                progress=step,
            )
        )
        done += n
    report(1.0)
    return results
