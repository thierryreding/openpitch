# Models and references to evaluate

Starting detector: Ultralytics YOLO
([0007](../decisions/0007-ultralytics-as-baseline-detector.md)). Everything else here is
still under evaluation. Check the license of every model, weight file and dataset before
adopting it. Never commit weights to the repo.

- **Ultralytics YOLO (+ ByteTrack, supervision)**: the common baseline in community
  football projects: detect and track players, referees and the ball, KMeans on shirt
  colors for teams, optical flow for camera motion, a perspective transform. AGPL-3.0
  code and weights, kept behind the detector backend as part of the `gpu` extra.
- **Permissively licensed detectors** (RT-DETR family, RF-DETR, D-FINE style): the
  alternatives if the AGPL dependency becomes a problem.
- **SoccerNet** (soccer-net.org, github.com/SoccerNet): a dataset and benchmark platform
  for broadcast soccer video: action spotting, ball action spotting, tracking (with
  jersey numbers and teams), camera calibration, re-identification. Of interest: the
  released calibration network (distilled from a commercial tool, trained on 500
  broadcast games) as an auto-calibration candidate, and action spotting to auto-suggest
  clips (long term). Caveat: broadcast footage looks very different from sideline or
  fixed cameras, so transfer must be tested.
- **NVIDIA TAO models on NGC** (PeopleNet, PeopleNet-Transformer, pose, action
  recognition, re-identification): optimized for TensorRT/DeepStream and Jetson (Orin NX
  supported), so candidates for the live phase. Caveats:
  - The model cards say they can only be used with TAO/DeepStream/TensorRT.
  - PeopleNet-Transformer is not trained on fish-eye or moving cameras.
  - They detect people only (no ball, no team/referee), so fine-tuning would need labeled
    football data.
  - The NVIDIA Open Model License has an acceptable-use addendum and may be updated. GPL
    compatibility is unclear.
- **Deep point trackers** (CoTracker, TAPIR): an alternative for PTZ homography
  propagation, but heavier.

Benchmark every candidate on real footage (4K Falcon, wide-angle Osmo, small-sided and 11v11 games)
for small-player recall, tracking identity switches and speed.

## Training the ball detector: what the data says
Not built; proposed in [0027](../decisions/0027-fine-tuning-the-detector-locally.md)
(where training images live, since they show minors and stay on the computer that made
them, and that fine-tuned weights are derived from AGPL weights, 0007, and are never
committed). Measured on two
recordings of the same camera model (4K, 50 fps), a full-size match filmed from about
5 m and small-sided games on fields across a full-size pitch filmed from about 4 m:
- **The ball is equally hard in both.** The tracker's chosen ball is a median 12 px
  across, 42 to 43% of the time under 12 px, and the detector's confidence in it is a
  median 0.21 to 0.26. The small-sided footage is the same problem as the full-pitch
  footage, not an easier one, so what a model learns on it applies to both.
- **The tracker's choice is a good label above a confidence.** On 233 hand-labeled
  frames of the full-size match, the chosen ball was right in 99% of frames at
  confidence 0.5 and up, 95% at 0.35 to 0.5, 78% at 0.2 to 0.35 and 55% below 0.2.
  The length of its segment hardly tells right from wrong (segments are long either
  way).
- **Automatic labels are plentiful but easy.** In the small-sided footage, 39% of the
  chosen balls reach 0.35, in about 70% of the seconds of play: some 5,000 seconds with
  a reliable ball over a tournament day's two recordings. But only 22% of them are under
  12 px (42% of all chosen balls): they teach what the model already finds.
- So a first training set would be: automatic labels from confidence 0.35, at most one
  or two frames a second; the hard cases (small, blurred, half hidden) from the chosen
  balls below that, checked by a person with Studio's Review the chosen ball, whose
  verdicts are labels (0013); negatives from rejected candidates and frames labeled
  "no ball" (lens flares, the fence, spare balls); and scale augmentation, larger balls
  shrunk to the far side's size. Held out: the hand-labeled full-size match, scored
  with `openpitch eval`, never trained on.
