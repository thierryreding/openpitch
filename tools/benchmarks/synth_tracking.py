# SPDX-License-Identifier: GPL-3.0-or-later
"""Tracking and ball selection on synthetic matches with exact ground truth.

Simulates scenes (openpitch.core.sim), writes their detections with the noise of a real
detector, runs ``track_analysis`` and scores it. Prints one row per scenario, averaged
over seeds. Results are recorded in docs/design/pipeline.md ("Synthetic benchmark").

    uv run python tools/benchmarks/synth_tracking.py [--seeds 3] [--duration 60]
"""

from __future__ import annotations

import argparse
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from openpitch.core.motion import rotation_homography, write_motion
from openpitch.core.schema.analysis import Analysis
from openpitch.core.sim import (
    Camera,
    NoiseSpec,
    SceneSpec,
    SwaySpec,
    ball_metrics,
    simulate,
    synthesize,
    tracking_metrics,
)
from openpitch.core.sim.detect import TIME_BASE
from openpitch.core.track.run import track_analysis


@dataclass
class Scenario:
    name: str
    scene: SceneSpec
    mast: float = 6.0
    behind: float = 5.0
    noise: NoiseSpec = field(default_factory=NoiseSpec)
    stride: int = 1
    area: bool = True
    area_margin: float | None = None
    sway: SwaySpec | None = None
    #: With sway: "none" (no compensation), "exact" (the true motion) or "estimated"
    #: (the true motion plus errors of the size the estimator showed on real footage).
    motion: str = "none"


def scenarios(duration: float) -> list[Scenario]:
    nine = SceneSpec(duration=duration)
    eleven = SceneSpec(length=105, width=68, per_team=11, duration=duration)
    clean = NoiseSpec(leaves=0, lights=0, spare_ball=False, boots=0.0, false_rate=0.0)
    return [
        Scenario("9v9, no pitch area", nine, area=False),
        Scenario("9v9, pitch area", nine),
        Scenario("9v9, pitch area, margin 0.3 (old default)", nine, area_margin=0.3),
        Scenario("9v9, pitch area, every 2nd frame", nine, stride=2),
        Scenario("9v9, no false ball candidates", nine, noise=clean),
        Scenario("9v9, ball never dead", replace(nine, dead_balls=False)),
        Scenario("11v11, pitch area", eleven, mast=8.0, behind=6.0),
        Scenario("9v9, swaying camera, not compensated", nine, sway=SwaySpec()),
        Scenario("9v9, swaying camera, exact motion", nine, sway=SwaySpec(), motion="exact"),
        Scenario(
            "9v9, swaying camera, estimated motion", nine, sway=SwaySpec(), motion="estimated"
        ),
        Scenario("9v9, strong sway and a knock, not compensated", nine, sway=STRONG),
        Scenario(
            "9v9, strong sway and a knock, estimated motion", nine, sway=STRONG, motion="estimated"
        ),
    ]


#: Up to a degree of swing, and a knock of 1.5 degrees half-way.
STRONG = SwaySpec(yaw=1.0, pitch=0.6, roll=0.3, knock_at=30.0)
#: The estimator's errors on real footage (docs/design/pipeline.md, "Camera sway"): about
#: half a 4K pixel, as a small random rotation (degrees) per frame.
ESTIMATE_NOISE = (0.02, 0.02, 0.01)


def _motion_file(s: Scenario, seed: int, det: Path, truth, camera: Camera) -> Path | None:
    if s.sway is None or s.motion == "none":
        return None
    rng = np.random.default_rng(seed + 77)
    matrices = truth.motion
    if s.motion == "estimated":
        center = (camera.width / 2, camera.height / 2)
        matrices = [
            rotation_homography(*rng.normal(0, ESTIMATE_NOISE), camera.focal, center) @ m
            for m in matrices
        ]
    step = int(round(TIME_BASE / s.scene.fps))
    pts = [int(f) * step for f in truth.frames]
    video = Analysis.load(det).header.video
    out = det.with_name("synthetic.mp4.motion.jsonl")
    write_motion(out, video, truth.frames, pts, matrices)
    return out


def run(s: Scenario, seed: int, work: Path) -> dict[str, float]:
    scene = simulate(replace(s.scene, seed=seed))
    camera = Camera.for_pitch(s.scene.length, s.scene.width, mast=s.mast, behind=s.behind)
    det = work / f"s{seed}.analysis.jsonl"
    truth = synthesize(scene, camera, det, noise=s.noise, stride=s.stride, sway=s.sway)
    area = truth.area if s.area else None
    motion = _motion_file(s, seed, det, truth, camera)
    started = time.perf_counter()
    result = track_analysis(
        det, work / f"s{seed}.tracks.jsonl", area=area, area_margin=s.area_margin, motion=motion
    )
    seconds = time.perf_counter() - started
    analysis = Analysis.load(result.output)
    t = tracking_metrics(analysis, truth)
    b = ball_metrics(analysis, truth)
    minutes = s.scene.duration / 60
    return {
        "MOTA": t.mota,
        "IDF1": t.idf1,
        "switches/min": t.id_switches / minutes,
        "tracks/person": t.tracks / max(1, t.people),
        "spectator boxes %": 100 * t.on_spectators / max(1, t.gt),
        "ball prec": b.precision,
        "ball recall": b.recall,
        "in play": b.recall_in_play,
        "of found": b.selection_recall,
        "segments/min": b.segments / minutes,
        "track s": seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--duration", type=float, default=60.0)
    args = parser.parse_args()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, s in enumerate(scenarios(args.duration)):
            # A directory per scenario: a tracked file with the same header would be
            # resumed instead of tracked again.
            work = Path(tmp) / str(i)
            work.mkdir()
            runs = [run(s, seed, work) for seed in range(args.seeds)]
            rows.append((s.name, {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}))
            print(f"{s.name}: done", flush=True)
    keys = list(rows[0][1])
    print()
    print("| scenario | " + " | ".join(keys) + " |")
    print("|---" * (len(keys) + 1) + "|")
    for name, values in rows:
        cells = [f"{values[k]:.2f}" for k in keys]
        print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
