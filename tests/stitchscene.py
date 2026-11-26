# SPDX-License-Identifier: GPL-3.0-or-later
"""A synthetic scene for the stitch tests: a random texture on the sphere around the
rig (an equirectangular image), seen by pinhole cameras with a known rotation."""

from __future__ import annotations

import math

import numpy as np

from openpitch.core.stitch.geometry import Lens, rotation_matrix

#: 480x360 at about 100 degrees horizontal FOV, like the rig's cameras.
LENS = Lens(width=480, height=360, focal=200.0, cx=240.0, cy=180.0)
#: Texture size: 360 degrees x 180 degrees.
TEX_W, TEX_H = 2048, 1024


def scene_texture(seed: int) -> np.ndarray:
    """Colored noise at several scales: plenty of corners and blobs for SIFT."""
    import cv2

    rng = np.random.default_rng(seed)
    out = np.zeros((TEX_H, TEX_W, 3), np.float32)
    for size, weight in ((8, 1.0), (32, 1.0), (128, 0.7)):
        small = rng.uniform(0, 1, (TEX_H // size, TEX_W // size, 3)).astype(np.float32)
        out += weight * cv2.resize(small, (TEX_W, TEX_H), interpolation=cv2.INTER_CUBIC)
    out = (out - out.min()) / (out.max() - out.min())
    return (30 + 200 * out).astype(np.uint8)


def _sample(texture: np.ndarray, d: np.ndarray) -> np.ndarray:
    """The texture along world directions ``d`` (..., 3), x right, y down, z forward."""
    import cv2

    lon = np.arctan2(d[..., 0], d[..., 2])
    lat = np.arctan2(d[..., 1], np.hypot(d[..., 0], d[..., 2]))
    mx = ((lon / (2 * math.pi) + 0.5) * TEX_W - 0.5).astype(np.float32)
    my = ((lat / math.pi + 0.5) * TEX_H - 0.5).astype(np.float32)
    return cv2.remap(texture, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def camera_rotation(yaw: float, pitch: float = 0.0) -> np.ndarray:
    """Camera to world: turned right by ``yaw``, then the rig looks down by ``pitch``."""
    down = rotation_matrix(np.array([-math.radians(pitch), 0.0, 0.0]))
    return down @ rotation_matrix(np.array([0.0, math.radians(yaw), 0.0]))


def render_view(texture: np.ndarray, yaw: float, pitch: float = 0.0, lens: Lens = LENS):
    """What a pinhole camera turned by ``yaw`` (and the rig by ``pitch``) sees."""
    u, v = np.meshgrid(np.arange(lens.width) + 0.5, np.arange(lens.height) + 0.5)
    d = np.stack([(u - lens.cx) / lens.focal, (v - lens.cy) / lens.focal, np.ones_like(u)], -1)
    return _sample(texture, d @ camera_rotation(yaw, pitch).T)


def world_panorama(texture: np.ndarray, layout) -> np.ndarray:
    """The scene as a level panorama with ``layout`` would show it (cylinder axis = the
    world's vertical, azimuth 0 straight ahead)."""
    theta = layout.theta0 + (np.arange(layout.width) + 0.5) / layout.focal
    h = layout.h0 + (np.arange(layout.height) + 0.5) / layout.focal
    t, hh = np.meshgrid(theta, h)
    d = np.stack([np.sin(t), hh, np.cos(t)], -1)
    return _sample(texture, d)


def level_layout(focal: float = 300.0, left: float = -95.0, right: float = 90.0):
    """A level panorama layout from ``left`` to ``right`` degrees of azimuth, 30
    degrees up to 40 down, ``focal`` px per radian."""
    from openpitch.core.stitch.panorama import PanoramaLayout

    t0, t1 = math.radians(left), math.radians(right)
    h0, h1 = -math.tan(math.radians(30)), math.tan(math.radians(40))
    return PanoramaLayout(
        width=int(round((t1 - t0) * focal / 2)) * 2,
        height=int(round((h1 - h0) * focal / 2)) * 2,
        focal=focal,
        theta0=t0,
        h0=h0,
        basis=np.eye(3).tolist(),
        top_deg=30.0,
        bottom_deg=-40.0,
        azimuth_deg=right - left,
    )


def write_video(path, frames, fps=10):
    """An H.264 video of ``frames`` (RGB arrays), encoded with PyAV."""
    import av

    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=fps)
        stream.height, stream.width = frames[0].shape[:2]
        stream.pix_fmt = "yuv420p"
        for i, image in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(image, format="rgb24")
            vf.pts = i
            for packet in stream.encode(vf):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return path
