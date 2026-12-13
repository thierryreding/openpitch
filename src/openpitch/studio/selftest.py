# SPDX-License-Identifier: GPL-3.0-or-later
"""Studio's self-test: write a small generated panorama, open it, show it through the
virtual camera and the overview, quit. The installer builds run it (docs/decisions/0033)
to catch a module or a library the build left out; anyone can run it on a laptop to see
whether Studio works there."""

import json
import math
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from pathlib import Path

import numpy as np

#: Size of the generated panorama: small enough to write and open in a second.
WIDTH, HEIGHT, FRAMES = 640, 256, 10


def write_panorama(directory: Path) -> Path:
    """A short H.264 panorama (a gradient with moving bars) and its ``.stitch.json``,
    covering 180 degrees of azimuth, 30 up to 40 down. Returns the video's path."""
    import av

    from openpitch.core.stitch.panorama import PanoramaLayout

    focal = WIDTH / math.pi
    h0 = -math.tan(math.radians(30))
    layout = PanoramaLayout(
        width=WIDTH,
        height=HEIGHT,
        focal=focal,
        theta0=-math.pi / 2,
        h0=h0,
        basis=np.eye(3).tolist(),
        top_deg=30.0,
        bottom_deg=-math.degrees(math.atan(h0 + HEIGHT / focal)),
        azimuth_deg=180.0,
    )
    video = directory / "selftest-panorama.mp4"
    x = np.arange(WIDTH)[None, :]
    y = np.arange(HEIGHT)[:, None]
    with av.open(str(video), "w") as out:
        stream = out.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        for i in range(FRAMES):
            image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
            image[..., 0] = (x * 255 // WIDTH).astype(np.uint8)
            image[..., 1] = (y * 255 // HEIGHT).astype(np.uint8)
            image[..., 2] = np.where(((x + 8 * i) // 32) % 2 == 0, 200, 40).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = i
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    stitch = {"kind": "stitch", "version": 1, "layout": layout.model_dump()}
    Path(f"{video}.stitch.json").write_text(json.dumps(stitch), encoding="utf-8")
    return video


def run(directory: Path | None = None, hwaccel: str | None = "auto") -> int:
    """Run the self-test; 0 if Studio works. The generated panorama is kept in
    ``directory`` if given (for checking the ``openpitch`` command on it), else written to
    a temporary folder. Writes what it did to ``selftest.log`` beside the panorama."""
    if directory is None:
        with tempfile.TemporaryDirectory(prefix="openpitch-selftest-") as tmp:
            return _run(Path(tmp), hwaccel)
    directory.mkdir(parents=True, exist_ok=True)
    return _run(directory, hwaccel)


def _run(directory: Path, hwaccel: str | None) -> int:
    log: list[str] = []

    def say(text: str) -> None:
        log.append(text)
        if sys.stderr is not None:  # None in a windowed build
            print(text, file=sys.stderr)

    try:
        _steps(directory, hwaccel, say)
        say("self-test passed")
        status = 0
    except Exception:
        say(traceback.format_exc().rstrip())
        say("self-test FAILED")
        status = 1
    (directory / "selftest.log").write_text("\n".join(log) + "\n", encoding="utf-8")
    return status


def _steps(directory: Path, hwaccel: str | None, say: Callable[[str], None]) -> None:
    import os

    from PySide6.QtWidgets import QApplication

    from openpitch import __version__

    say(f"OpenPitch Studio {__version__}, Python {sys.version.split()[0]}, {sys.platform}")
    import av
    import cv2

    say(f"PyAV {av.__version__} (FFmpeg {av.ffmpeg_version_info}), OpenCV {cv2.__version__}")
    video = write_panorama(directory)
    say(f"wrote {video.name}")

    from openpitch.core.jobs import Job

    outcome = Job(_frame_count, video).start().wait(timeout=120)
    if outcome is None or outcome.kind != "done" or outcome.value != FRAMES:
        raise RuntimeError(f"worker process: {outcome}")
    say(f"a worker process read {outcome.value} frames")

    from openpitch.studio.virtual import VIEW_SIZE
    from openpitch.studio.window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    say(f"Qt platform {app.platformName()}")
    previous = os.environ.get("OPENPITCH_DATA_DIR")
    os.environ["OPENPITCH_DATA_DIR"] = str(directory / "data")  # leave the user's alone
    window = MainWindow(hwaccel=hwaccel)
    try:
        window.resize(1200, 700)
        window.show()
        window.open(video)
        _until(app, lambda: window.video is not None and window.view.image is not None)
        image = window.view.image
        say(f"opened the panorama: {image.width()}x{image.height()}")
        if window.virtual is None:
            raise RuntimeError(f"no virtual camera: {window.virtual_reason or 'no layout'}")

        window.toggle_virtual()
        _until(app, lambda: window.virtual_on and window.view.image is not None)
        image = window.view.image
        if (image.width(), image.height()) != VIEW_SIZE:
            raise RuntimeError(f"virtual camera picture is {image.width()}x{image.height()}")
        say(f"virtual camera: {image.width()}x{image.height()}")

        window.toggle_panini()
        _until(app, lambda: window.virtual is not None and window.virtual.panini)
        say("overview shown")
    finally:
        window.close()
        app.processEvents()
        if previous is None:
            os.environ.pop("OPENPITCH_DATA_DIR", None)
        else:
            os.environ["OPENPITCH_DATA_DIR"] = previous


def _frame_count(path: Path, *, progress=None, cancel=None) -> int:
    """A job for the worker process check: decode the video, count its frames."""
    import av

    with av.open(str(path)) as container:
        return sum(1 for _ in container.decode(video=0))


def _until(app, condition: Callable[[], bool], timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError("Studio did not get there in time")
        app.processEvents()
        time.sleep(0.01)
