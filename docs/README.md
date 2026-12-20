# OpenPitch documentation

- [guide/](guide/): for users. [install.md](guide/install.md): installing the coach build;
  [studio.md](guide/studio.md): using Studio;
  [stitch.md](guide/stitch.md): stitching the two-camera rig into one panorama;
  [commands.md](guide/commands.md): checks on the command line;
  [camera.md](guide/camera.md): calibrating a camera's lens, and sharing the profile;
  [recording.md](guide/recording.md): camera settings for a game, and checking them at the
  pitch.
- [decisions/](decisions/): decision records for hard-to-reverse choices. These are never
  rewritten. A change is a new record that supersedes the old one.
- [design/](design/): living design docs, edited in place as the design evolves.
  - [overview.md](design/overview.md): goals, users, scope, roadmap
  - [architecture.md](design/architecture.md): packages, job API, backends, distribution
  - [video.md](design/video.md): decoding, keyframes, seeking, proxies, footage facts
  - [camera.md](design/camera.md): camera calibration (lens, field of view), camera profiles
  - [pipeline.md](design/pipeline.md): extraction stages, calibration, homography, teams
  - [calibration.md](design/calibration.md): pitch calibration, pitch model, positions
  - [workflows.md](design/workflows.md): ingest pass and coach pass
  - [studio.md](design/studio.md): the Studio window, decoding, proxies, playback
  - [panorama.md](design/panorama.md): the two-camera rig stitched into one panorama video
  - [sharing.md](design/sharing.md): uploading footage for coaches, destinations, privacy
  - [schema.md](design/schema.md): JSONL schema draft (replaced by generated docs later)
  - [data.md](design/data.md): the files of a video, tidying them up (`openpitch data`)
  - [models.md](design/models.md): models and references to evaluate
- [ideas.md](ideas.md): ideas being explored, before anything is decided.
- Open questions and tasks are GitHub issues, labeled `question`, `decision-needed`,
  `task`, etc. [issues/](issues/) holds drafts until they are filed.

Update a doc in the same commit as the code that changes what it describes.

[PLANNING.md](PLANNING.md) is the original planning log, kept for reference. It has been
split into the documents above, which take precedence where they differ.
