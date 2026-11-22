---
title: Schema: ball handling
labels: question,schema
---

Single ball track vs a list of candidates? Interpolation of missed detections: stored, or derived on load?

Decided (design/pipeline.md, "Ball"): the detection run keeps all candidates, the
tracked run marks the chosen ball with a track id per segment, and gaps are
interpolated on load. Still open: a football-trained ball model, the ball on panning
cameras, and interpolation in Studio.
