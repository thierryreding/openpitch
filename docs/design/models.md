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
Built as a first version under [0027](../decisions/0027-fine-tuning-the-detector-locally.md)
(where training images live, since they show minors and stay on the computer that made
them, and that fine-tuned weights are derived from AGPL weights, 0007, and are never
committed); see "Fine-tuning, first version" below. Measured on two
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

### Fine-tuning, first version
`openpitch train` (`openpitch.core.train`):
- **The set** (`manifest.py`) is built in one pass over each recording's tracked
  analysis. Positives: hand labels of frames done for the ball, and the chosen ball from
  `conf` (0.35), not interpolated, inside the playing time, the first of each
  `1 / per_second` second slot (frames with hand labels take no slot). Negatives: frames
  done without a ball (a tile around the ball the tracker or detector saw there) and
  rejected candidates. Spare balls (`spare_ball` labels) are positives: a ball not in
  play is still a ball for the detector; choosing it is ball selection's error. People: the analysis's person detections from 0.5, which are
  the base model's. Tiles are squares of the detector's tile size (1280) placed at a
  random offset (seeded by fingerprint and frame, so a set is the same when built
  again) around the ball; a box cut by the tile's edge is kept when a quarter of it is
  inside. Held-out recordings give only their hand-labeled frames, as the validation
  split.
- **Scale**: half the tracker's positives whose ball is over 1.5 times the far side's
  size (the lower quartile of the recording's chosen balls) are cut from a larger
  region and scaled down so that the ball comes out at that size, as far as the frame
  allows.
- **Pictures** (`tiles.py`): JPEG (quality 95) in `<cache>/training/<set digest>/`,
  named by fingerprint and frame, decoded with the hardware decoder where there is one,
  cut again only when missing; YOLO label files and a dataset file naming the base
  model's 80 classes, so the head is fine-tuned rather than replaced (person and ball
  boxes only).
- **Training** (`ultralytics_backend.train`): Ultralytics' trainer from the base
  weights, its default augmentation, the last epoch kept (the held-out score decides,
  not the validation split, which only reports). Progress per epoch, cancel per batch.
- **Score** (`run.py`, `evaluate.score_candidates`): the held-out recordings' frames
  done for the ball, detected with the detection run's own tiles and settings, once
  with the base weights and once with the new ones: the ball among the candidates, the
  most confident candidate on it, its confidence, and confident candidates (0.35) on
  frames without a ball. Tracking is not run again: that is `openpitch detect --weights`
  and `track` on the held-out recording, scored with `openpitch eval`.
- **Kept**: `<data>/models/NAME.pt` and `NAME.json` (the model card), the manifest in
  `<data>/training/NAME.manifest.jsonl`. `DetectorSpec.weights` names trained weights
  by NAME; they win over a known model of the same name.

A label on a frame the analysis skipped (a detection stride) takes its people from the
analyzed frame next to it, one frame away, so they are off by a few pixels at most; a
label with no analyzed neighbour is left out.

Simplified in this version: negatives other than labeled
frames and rejected candidates (such as the tracker's low-confidence choices a person
did not check) are not used; augmentation is Ultralytics' default; there is no Studio
command yet.
