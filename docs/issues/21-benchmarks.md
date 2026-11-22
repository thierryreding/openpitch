---
title: Benchmark detectors and stage 2 on real footage
labels: task,pipeline
---

Tracking and ball selection have a synthetic benchmark with ground truth
(`tools/benchmarks/synth_tracking.py`, design/pipeline.md "Synthetic benchmark"); this issue
is about the detector and stage 2 on real footage, which it cannot replace.

On 4K Falcon and wide-angle Osmo recordings of small-sided and 11v11 games, measure small-player recall (native vs tiled inference), tracking identity switches, speed, and CPU speed of homography propagation (stage 2). Start with Ultralytics (ADR 0007), then compare the candidates in docs/design/models.md.
