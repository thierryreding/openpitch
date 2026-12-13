# Video handling

## Decoding
- Decoding and playback use PyAV (ffmpeg bindings), chosen because of the author's
  extensive ffmpeg experience and its reliability. Concern: performance on coach laptops.
- `VideoDecoder` (`openpitch.core.video.decode`) gives full-range RGB (`rgb24`, `bgr24`,
  or `rgb48le` for 10-bit input), optionally scaled in the same pass:
  - `decode_keyframe(n)`: the keyframe at or before `n`, decoded with non-key frames
    skipped, then the decoder is drained (fast scrubbing). Without draining, a
    frame-threaded decoder returns a frame only once its threads are full, so one
    keyframe costs up to one keyframe decode per thread.
  - `decode_frame(n)`: exactly frame `n`. Seeks to the keyframe at or before it and decodes
    forward. Forward stepping continues without a seek. A byte-bounded LRU cache
    (default 256 MiB, about 10 frames at 4K) keeps the frames decoded on the way, so
    stepping back is free within the cache.
  - `iter_frames(start, end, stride)`: sequential reading for extraction, one seek.
  - Decoded frames are matched to the frame index by pts with tolerance. If a seek lands
    after the wanted keyframe, it retries from earlier keyframes. Leading frames of an
    open GOP (before the keyframe) are dropped, never cached.
- Color (`openpitch.core.video.color`): the source matrix and range are always passed to
  swscale explicitly. Untagged frames otherwise get BT.601 limited range, which renders
  full-range BT.709 up to 24 code values off. Where range and matrix come from, in
  order (`stream_color`): the bitstream (H.264/HEVC VUI) when it signals them; else the
  container (MP4 `colr`); else player conventions (`yuvj*` is full range, otherwise
  limited; BT.709 from 1280x720 up, BT.601 below; flagged as guessed). The container
  step matters: ffmpeg's HEVC decoder tags frames as limited range whenever the
  bitstream signals no range, overriding the container. Falcon footage is exactly that
  case, and trusting the frames rendered it with crushed shadows and clipped highlights
  (and made `recode` write full-range levels labelled as limited). `openpitch probe`
  shows the color source. Overrides exist for mis-tagged streams.
  8-bit output is within one code value of reference BT.709/BT.601 math (full and
  limited range, 8- and 10-bit input); `rgb48le` within 0.6/1.1 code values. Transfer
  functions are not converted: HDR or log footage (HLG, PQ, D-Log) is shown as encoded.
- Hardware decoding (`hwaccel=` on `VideoDecoder`, `openpitch.core.capabilities`):
  optional, per platform in order of preference (Linux: cuda, vaapi, qsv; Windows:
  d3d11va, cuda, qsv; macOS: videotoolbox). `"auto"` takes the first device that really
  decodes the file: the first frame must come out in device memory, because a configured
  hardware context falls back to software silently (unsupported codec, profile, or frames
  below the minimum size, e.g. 144x144 for NVDEC HEVC). Frames are copied back to system
  memory and converted like software frames. NVDEC output is bit-identical to the
  software decoder (HEVC 8 and 10 bit, full and limited range).
  CUDA decoding uses a CUDA context of its own (`hw_accel`, ffmpeg's `primary_ctx=0`):
  with the default, the GPU's primary context, it fails once PyTorch has activated that
  context in the same process, and decoding falls back to software without an error.
  VideoToolbox works in the PyAV wheels on macOS (GitHub's Apple Silicon runners decode
  HEVC with it, down to 128x16 frames, with correct colors). D3D11VA on Windows is still
  untested on real hardware.
- Threading: frame threads for everything. Slice threads only parallelize inside a frame,
  which needs HEVC wavefronts (WPP) or several slices. The Falcon writes one slice
  per frame without WPP or tiles, and there slice threads are single-threaded (random
  access 415 ms instead of 152 ms). `openpitch probe` shows the structure
  (`openpitch.core.video.structure`). On WPP streams, slice threads could cut CPU
  scrubbing further (37 ms instead of about 100 ms on x265 WPP streams).
- Tiles do not help: ffmpeg's HEVC decoder decodes them one after the other, and they
  also throttle frame threading. The Osmo Action 6 writes tiles, and its 4K software
  decoding uses only 1.7 cores (see the footage facts below).
- Measured with `openpitch bench-decode` on a Falcon-like stand-in (4K HEVC Main, 38 Mb/s,
  1 s GOPs, 3 B-frames, single slice, no WPP), RTX 3080 laptop, 16 threads. Latencies are
  medians from a reset decoder:

  | mode | decode fps (cores) | +RGB fps | scrub | random | step |
  |---|---|---|---|---|---|
  | software, 16 threads | 271 (12.1) | 113 | 121 ms | 118 ms | 8.8 ms |
  | software, 4 threads | 136 (3.4) | 83 | 96 ms | 161 ms | 15.9 ms |
  | NVDEC (cuda) | 245 (0.4) | 111 | 20 ms | 60 ms | 12.8 ms |

  Before draining, software scrubbing took about 184 ms. (An earlier figure of 65 ms
  for `decode_keyframe` was wrong: that run hit the frame cache.) At 4K the RGB
  conversion on the CPU caps sequential output at about 110 fps whatever the decoder;
  converting at the working or display resolution is much cheaper (720p: about 146 fps
  with software decoding). Coach laptops will be several times slower in software, which
  makes their hardware decoders (D3D11VA, VideoToolbox, QSV) the important lever. They
  are untested so far.
- The JSONL header `video` block stores `pix_fmt`, `color_range` and `color_space`.

## Time and seeking
- pts is the source of truth for time, not the frame count, since footage may be variable
  frame rate. JSONL records store both the frame index and pts. Frames are matched to pts
  with a tolerance, never by exact equality.
- Frame-accurate seeking is needed for clipping and for overlay lookup in Studio. It is
  not needed for extraction, which decodes sequentially.
- Frame index (`openpitch.core.video`): pts and keyframe flag of every frame, built per
  file by demuxing packets (no decoding) and never assumed. It drives pts <-> frame
  mapping and marker snapping ([0006](../decisions/0006-clip-markers-snap-to-keyframes.md)).
  Container indexes are not used: MP4 sample tables hold DTS, and with B-frames a
  keyframe's DTS is not its PTS. A full demux reads the whole file (3.1 s for 9 GB on
  NVMe, cold), so the index is cached on disk by content fingerprint
  ([0009](../decisions/0009-frame-index-disk-cache.md)).
- Frame positions are 0 .. n-1 in presentation order. Position n is the end of the
  stream, so ranges are half-open `[in, out)` and Out is exclusive.
- Tolerance: the default is half a frame interval (median frame delta), so any pts
  closer to a frame start than to its neighbours maps to that frame. `find_frame`
  matches a frame start, `frame_at` gives the frame on screen at a time, and `boundary`
  places a range marker. `openpitch probe` reports the largest deviation from a
  constant-rate timeline: small values are jitter, large ones mean VFR.

## Scrubbing
Implemented by `decode_keyframe` and `decode_frame` (above); how Studio uses them is in
[studio.md](studio.md).
- Fast mode shows keyframes only: seek to a keyframe and decode just that frame. PyAV can
  also skip non-key frames in the codec context. Since markers snap to keyframes, clip
  editing never needs more precision than this.
- Precise mode (frame-by-frame stepping) decodes forward from the previous keyframe (at
  most one GOP), with a small frame cache. It is needed mainly for viewing analysis
  overlays.
- The Studio use case picks fast or precise mode, not the file.
- Two `VideoDecoder` options, off by default, tune `decode_frame` for previews:
  `keep_before` limits how many frames before the requested one are converted and
  cached on the way (at preview size the cache holds a whole GOP, and converting all of
  it on every random access is wasted), and `forward_slack` lets it decode on across a
  keyframe instead of seeking when that decodes at most that many frames more
  (playback asks for frames in order but skips some).

## Proxies
8K and high-bitrate HEVC will not decode in real time on weak laptops, and the tiled
Osmo 4K60 footage not even on the dev laptop in software (about 20 frames/s). A proxy is
a low-resolution copy with the same timeline (`openpitch.core.video.proxy`). Studio
plays and scrubs it, while the timeline, markers and export use the original
([0006](../decisions/0006-clip-markers-snap-to-keyframes.md)).
- Sources, in order (`find_proxy`): a proxy made by `openpitch proxy` (`make_proxy`),
  stored in the cache by the original's fingerprint since it can be made again; then
  a camera's own, DJI's `.LRF` next to the `.MP4`.
- `openpitch proxy` makes 720p H.264 (never upscaled) with a keyframe every 0.5 s, no
  audio, timestamps kept (it is a `recode`), NVENC when it works. It skips videos that
  already have a usable proxy unless `--force` is given.
- A proxy is used only if its duration matches the original's (within 50 ms plus a frame
  of each). Frames map through the time from each file's first frame, since frame rates
  and time bases may differ (the LRF of 59.94 fps footage has 29.97 fps).

## Multi-segment recordings
The Osmo Action 6 splits a recording into 16 GiB files (about 28 minutes at 4K60), so a
30 minute half arrives as two files. Each file's timestamps restart at 0, and the next
file continues at the next frame. `openpitch join` (`openpitch.core.video.join`,
[0015](../decisions/0015-split-recordings-are-joined-into-one-file.md)) joins them into
one file by stream copy before anything else works on it. The joined file, with its
camera data sidecar, is the archive and the parts can be deleted
([0036](../decisions/0036-joined-recordings-are-the-archive.md)).
- Named `<camera folder>-<YYYYMMDD-HHMM>.mp4` in the folder above the camera folder
  (`default_output`): the first part's creation time in local time, else its
  modification time. `openpitch footage` and `openpitch data` count such a file as the
  camera folder's (`footage.camera_folder`) and find its parts in it.
- Check first (`check_parts`; `--force` overrides): the same codec, codec parameters
  (SPS/PPS), size, pixel format and frame rate, the same audio (codec, rate, layout),
  and that each file starts where the previous one ends. For DJI files that is the
  camera clock in `CAM meta` (below): it must step by one frame interval (±0.5) from
  the last frame of one file to the first of the next, which reading the start and
  the last second of each file shows in about 0.1 s. Without a camera clock, the
  files' times must agree within 5 s as in `openpitch footage` (below,
  `continuation_problem`).
- Video: every packet is copied, each part's timestamps shifted so its first frame
  follows the previous part's video duration (the container's stream duration). The
  first part keeps its timestamps, so a time in it is the same in the joined file.
- Audio keeps its position relative to its part's video, so audio and video are as in
  sync as in the part played alone. The Osmo writes up to about one AAC packet more
  audio than video into a file that is split (the first part's audio is 23.5 ms longer
  than its video); audio packets starting at or after the end of the part's video are
  dropped, and so is audio before a later part's first frame (encoder priming, in files
  that have it). The last kept packet may overlap the next part by up to one packet
  (2 ms on the real join); the muxer shortens it.
- Data tracks go to the sidecar `<joined file name>.camdata` (`core/video/camdata.py`).
  The MP4 muxer cannot write DJI's data tracks (`CAM meta`, `CAM dbgi`) by stream
  copy ("could not find tag for codec none"), Matroska takes only audio, video and
  subtitles, and the MOV muxer writes them but loses their sample entry types. The
  sidecar is a ZIP (deflate: the tracks halve): `manifest.json` (the joined file's
  fingerprint; per track its handler name and time base; per part its file name,
  fingerprint, container tags and packets read and written per track) and per track
  the packets one after another (`tracks/<n>.bin`) with an int64 index of
  `pts, duration, size` (`tracks/<n>.npy`), pts on the joined timeline. Data packets
  are cut like the audio: before a later part's first frame and at or after the end
  of a part's video. A join always writes one, also without data tracks. On the Osmo
  Action 6, `CAM meta` is about 25 MB and `CAM dbgi` about 630 MB per hour before
  compression. The timecode track and the MJPEG cover image are left out. The first
  part's DJI header (camera, serial, FOV, stabilization) is also kept as a container
  tag `org.openpitch.dji` (JSON), which `dji.read_header` reads when there is no
  `CAM meta` track, so `openpitch footage` and the stitch's lens check know the mode.
  `dji.read_exposure` reads a joined file's exposure from the sidecar (older joins:
  from the parts next to it, by fingerprint).
- `--remove-parts` (`remove_parts`, `delete_parts`): the parts are found next to the
  joined file or in a folder beside it and must have the fingerprints of the lineage;
  every video frame read from a part must have been written; the joined file's video
  and audio packets and the sidecar's packets per part (by the starts in the lineage)
  must be the counts the join wrote; and the joined file must read to its end, its
  first and last frames decoding. Then the parts and their camera proxies are deleted
  and an empty camera folder removed. The check and the deletion are separate, so the
  command asks in between; a part whose size changed since the check is not deleted.
- **Exposure** (`dji.exposure_summary`): ISO, shutter and white balance read every 2 s
  (a seek each: about 1 to 2 s for a recording of several 4K parts, against 15 to 20 s
  per part to read every packet), summarized as ranges, the settings that changed
  (auto exposure) and stretches with a shutter slower than 1/100 (half the frame
  interval below 50 fps: a moving ball smears) or ISO 3200 and more (noise hides a
  small ball). `openpitch probe` shows it with warnings; a training set and a trained
  model's card record it (0027).
- The lineage (0010) has a `join` step with every part, its fingerprint and its start
  ("Provenance" below). `openpitch probe` lists the parts.
- Proxies: when every part has its `.LRF`, they are joined too, as
  `<output stem>.lrf` next to the joined `.mp4` (`.LRF` next to an `.MP4`), where
  `find_proxy` finds it. Each
  LRF part starts where its MP4 part starts on the joined timeline and is cut at the
  MP4 part's end: an LRF runs one frame (29.97 fps) longer than its MP4, which would
  otherwise put the proxy 33 ms late after every join. Only the proxy's video is
  copied.
- Annotations: when the joined file has none yet, the views (pitch area) and events of
  the parts' annotations files are copied into its new one, events shifted by their
  part's start. A view of a later part is taken only if no earlier part has one with
  its id. Deleted and rejected events are not carried, so a detector run again may
  suggest a rejected event again. Analyses are not carried; they are made again on the
  joined file.
- Written to `.<name>.partial` and renamed when complete; the proxy first, and a
  failed or cancelled join removes it again, so it leaves nothing. Not `faststart`
  (moving the index to the front would rewrite the whole file once more).
- Measured on a half split into 28:06 and 3:06 (17.2 GB and 1.9 GB, with LRFs): 41 s
  for the 18.7 GB joined file and its 1.7 GB proxy on a USB SSD, reading and writing
  the same disk (about 460 MB/s; the parts may partly have been in the page cache).
  112235 frames, the sum of the parts; one frame interval between every two frames
  across the join; the frames on both sides of the join decode identical to the parts'
  frames; the decoded audio of each part's side of the join is sample-identical to the
  part's audio at the same time (lag 0), with no gap between audio packets.

## Checking footage
`openpitch footage PATH...` (`openpitch.core.video.footage`) checks a folder of
recordings before anything is analyzed. It reads every MP4 and MOV under the paths
(DJI `.LRF` proxies are noted, not counted as recordings) and nothing is written.
- Per file: resolution, frame rate, codec and bit depth, duration, audio, and the start:
  the container `creation_time` (whole seconds), or finer, the modification time minus
  the duration (the cameras write a file when its recording stops), used when the two
  agree within 3 s or there is no creation time (the same rule as the audio sync's
  starting guess, `estimate_offset`). Of DJI files also the camera's model, serial
  number, FOV setting and stabilization from the `CAM meta` header (below).
- Cameras: by serial number where the metadata has one (so two cameras of one model in
  one folder are told apart), else one camera per folder.
- Recordings: files of one camera that start within 5 s of the previous one's end, in
  the same mode, continue it (the 16 GiB split above) and are one recording; a longer
  gap (a battery change, half-time) starts a new one. For a recording of several files
  it prints the `openpitch join` command that joins them (POSIX shell quoting; also
  `join` in `--json`). A file made by `join` stands for its parts: the parts found next
  to it (by its lineage) are listed under it, not as recordings of their own, so they
  are neither offered for joining again nor paired with the other camera (`parts`, and
  `joined_into` per file, in `--json`).
- With two or more cameras, recordings of different cameras are paired when they
  overlap by at least a quarter of the shorter one (a camera started a few seconds
  before the other stopped its last recording is no pair), with the overlap and the
  offset the files' times suggest.
- Warnings: a pair recorded in different modes (resolution, frame rate, FOV setting,
  stabilization), a recording overlapping two of another camera, a recording without a
  partner, an FOV setting without a lens profile (only Standard (Dewarp) is calibrated,
  [camera.md](camera.md)) and stabilization on (it crops, has no profile and its
  geometry varies over time: bad for stitching).
- `--json` gives the full result. On a real two-camera training session it found a
  pair recorded at 1080p30 on one camera and 4K60 on the other, one segment recorded
  on Natural Wide on both, and a recording of one camera spanning two of the other;
  on a match folder from one Osmo next to a Falcon it joined each half's split files
  into one recording and paired them with the Falcon's halves. Reading 20 files of up
  to 17 GB takes one or two seconds.

## Clip export
`openpitch clip` (`openpitch.core.video.clip`) exports ranges by stream copy, without
re-encoding ([0006](../decisions/0006-clip-markers-snap-to-keyframes.md)). It runs
in-process with PyAV, so no ffmpeg binary is needed.
- `plan_clip` gives the snapped range (In to the keyframe at or before, Out to the
  keyframe at or after) for Studio to show. `export_clip` copies the video packets of
  that range unchanged and shifts timestamps so the clip starts at 0. The CLI takes
  ranges as `START-END` in seconds from the first frame (`1:23-1:45.5`), and
  `--dry-run` prints the snapped ranges.
- Open GOPs (HEVC CRA, which x265 writes by default): frames shown just before a
  keyframe can be decoded after it and reference it (leading pictures). When the clip
  ends at such a keyframe, the export adds that keyframe, one frame more than the
  snapped range, because the last frames would not decode otherwise. The result reports
  it (`extra_keyframe`), so the preview may be one frame shorter than the file. Leading
  pictures of the first keyframe are dropped: they come before In and reference the
  previous GOP. The Falcon writes closed GOPs, so this never applies to its footage.
- Audio packets overlapping the clip are copied, not cut, so audio may start or end up
  to one packet (about 21 ms for AAC) outside the video, in sync. MP4 trims the start
  with an edit list. Audio that MP4 cannot carry is dropped (MKV carries anything).
- The container follows the output extension (`.mp4`, `.m4v`, `.mov` with `+faststart`,
  or `.mkv`), by default the input's. HEVC in MP4 is tagged `hvc1`. `creation_time` moves
  to the start of the clip. An interrupted export leaves no partial file.
- On a real Falcon recording (4K HEVC, 17 minutes, 5 GB), a 17 minute clip took 3.4 s
  (file in the page cache, output to tmpfs) and a 16 s clip 0.5 s. Frames are
  bit-identical to the source and audio stays in sync.
- Clips grow by up to one keyframe interval on each side: 1 s on Falcon originals, 5 s
  on `recode` output by default (see `--keyframe-interval` below).
- Possible later: configurable re-encode for frame-accurate cuts, smart cut, or a
  re-encoded 1080p export for iPads (today: `clip`, then `recode`).

### Exports carry the recording's data
[0026](../decisions/0026-game-files-carry-their-view-and-analysis.md):
`openpitch.core.video.carry` copies a recording's data onto a file exported from it,
as that file's own files. `openpitch clip` does it after each copied clip (`--no-carry`
leaves it out, `--carry FILE` does it afterwards), and so does Studio's export
(`export_clips(carry=True)`). `openpitch recode --carry` does it after each recode, from
the recode's input; `recode` alone does not, since a whole recording's analyses are
large. Rendered clips of a panorama are not carried.
- **Mapping.** The file's lineage ([Provenance](#provenance)) is followed back, through
  `clip` and `recode` steps only, to the recording (or the nearest file whose data is
  at hand). Time: seconds on the recording are seconds on the file plus the sum of the
  steps' `pts_offset` in their source's time base; a recording time lands on the file's
  frame within half a frame (`FrameIndex.find_frame`), else it is outside. Pixels:
  file pixel = (recording pixel - origin) * scale, composed over the steps
  (`provenance.pixel_map`): each step's scale is its made size over its kept rectangle
  (`crop`, else the source's whole picture), its crop origin adds (in recording
  pixels, divided by the scale before it). A `stitch`, `join` or `view` step on the way
  refuses (`CarryError`).
- **What.** The annotations: every view with the pitch area, the calibration and the
  field clicks moved and scaled (`lens.map_lens`: the principal point moves by the
  origin and scales, the focal length scales, the camera's pose stays, so it is the
  same camera, not a new fit), the teams as named in the
  single playing time the file overlaps (`teams_in`), the events inside (spans cut to
  the file) and the team marks inside. The labels and `done` frames inside. The motion
  file's frames inside, homographies conjugated by the pixel map; the reference in
  effect at the first frame moves to frame 0. Each analysis file's frames inside, boxes
  and feet moved and scaled, detections unchanged otherwise. The colour samples of each
  carried detection run.
- **Through a crop** ([0028](../decisions/0028-recodes-cropped-to-the-pitch.md)).
  Boxes (detections, team marks, labels, colour samples) outside the picture are
  dropped, boxes cut by its edge clipped to it; feet stay where they are, outside or
  not, since the camera still sees the ground there. Polygons (the pitch area, a run's
  `area`) are clipped to the picture (`carry.clip_polygon`), an area left with fewer
  than 3 points is dropped. A frame that lost detections renumbers them, and the
  colour samples' `index` follows (`Mapping.reindexed`). Field and calibration clicks
  move but are not clipped (they are the fit's evidence).
- **Headers.** Analyses, colour samples and motion get a header for the file (its
  `AnalysisVideo`) and `derived_from {content_hash, path_hint, file, pts_start, pts_end,
  time_base}`: the recording, the file cut from and the range in its pts. Run
  parameters stay the recording's, with times (`periods`), pixels (`area`), frame
  ranges (`start`, `end`: the whole file) and file names (a tracks file's
  `detections.file`, its `motion`) moved to the file, so the colour samples' detection
  run digest matches the carried detections.
- **Existing files.** Kept, with a note; `force` replaces machine files and moves a
  person's files (annotations, labels) aside as `<name>.replaced-<time>`.
- On a real 4K recording of four games (an 800 MB detections and tracks pair), carrying
  a 20 s clip took 5 s, most of it scanning the analyses; frames outside the range are
  skipped by their `pts` without parsing. Positions computed on the clip equal the
  recording's; on a 1080p recode of it they differ by under 2 cm (boxes are stored to
  0.1 px).

## Recoding for sharing
`openpitch recode` (`openpitch.core.video.recode`) re-encodes whole files to smaller files
for sharing, e.g. via cloud storage: 1080p by default (never upscales). Codec, encoder
and container are independent options:
- `--codec h264` (default) plays everywhere. `--codec hevc` is 30-50% smaller at the
  same quality and plays natively on Apple devices and in Chrome (with a hardware
  decoder), but Windows players need the paid "HEVC Video Extensions" (VLC does not).
- `--encoder auto` (default) uses NVENC when it works for the output size (checked with a
  test encode), else software (x264/x265). `software` and `nvenc` force one.
- `--container mp4` (default) with `+faststart`, and HEVC tagged `hvc1` as Apple devices
  require. `mkv` (cues in front) plays on Windows and in VLC, but not on iPadOS/iOS or in
  QuickTime, and is not on Google Drive's list of preview formats.
- Profiles map to a constant quality per encoder family, calibrated on real Falcon
  footage so each row reaches the same VMAF (see "Encoder comparison" below; `--crf` and
  `--preset` override them):

  | profile | VMAF | NVENC CQ | x264 `fast` | x265 `fast` | NVENC H.264 bitrate |
  |---|---|---|---|---|---|
  | high | 95.2 | 26 | 20 | 19 | 7.4 Mb/s (about 3.3 GB/h) |
  | normal (default) | 93.6 | 29 | 22 | 22 | 4.6 Mb/s (about 2.1 GB/h) |
  | small | 90.9 | 32 | 25 | 25 | 2.6 Mb/s (about 1.2 GB/h) |
  | tiny | 86.8 | 35 | 28 | 28 | 1.6 Mb/s (about 0.7 GB/h) |
- Output is BT.709 limited range, what browsers, phones and tablets expect. The source
  matrix and range are converted properly, so full-range Falcon footage stays correct.
- Keyframes every 5 seconds by default (`--keyframe-interval`), chosen by the encoder
  (plus scene cuts), never copied from the source. Clips cut from the output by stream
  copy grow by up to one interval on each side, so a game file that coaches clip from
  may want 1 or 2 seconds. On Falcon footage (NVENC H.264, `normal`), 2 s costs 8% in
  size and 1 s 23% against 5 s. Never copied, because decoded frames keep their source
  picture type, and encoders force a keyframe for every frame marked I, which turned
  Falcon recodes into 1 s GOPs (about 30% bigger) and intra-only sources into all
  keyframes.
- Source timestamps are kept (MKV rounds them to milliseconds). Audio is copied if the
  container can carry it, else encoded to AAC. `creation_time` is copied. Interrupted
  runs leave no partial file.
- `--crop` ([0028](../decisions/0028-recodes-cropped-to-the-pitch.md),
  `RecodeSettings.crop`) keeps a rectangle of the source before scaling, with FFmpeg's
  `crop` filter (a filter graph set up on the first decoded frame, whose format a
  hardware decoder picks), and records it as the step's `crop`. Even numbers only
  (4:2:0 chroma); the height limit applies to the crop. `openpitch.core.video.crop`
  chooses it: the bounding box of the view's pitch area, widened up to where the head
  of a person 2 m tall standing on the area's outline is (the outline densified, each
  point to the pitch and back up at 2 m through the calibration's camera; without a
  calibration, 20% of the area's height), widened by 5% of its size on each side,
  grown to the ratio around its centre (or, `fit="width"`, the picture's whole width),
  moved inside the picture, made even. Too big for the picture: the largest rectangle
  of the ratio, centred on the area, and `CropChoice.cut` says how much of the area is
  outside. A DJI recording's header (FOV, stabilization) is kept as a tag on recodes
  and clips, as `join` does, so a camera profile still matches; for a cropped file,
  `lens_for_video` takes the profile (or known) lens of the recording's size and maps
  it through the crop.
- Decoding uses a hardware decoder when one works. On a real 17 minute Falcon recording,
  4K to 1080p with NVENC ran at about 3.7x realtime on an RTX 3080 laptop (about 8
  minutes for a 30 minute half); x264 `fast` is about half as fast. Whether Google Drive
  previews HEVC and MKV uploads is untested.

## Provenance
Files written by `clip`, `recode`, `stitch` and `join` carry their lineage in the
container tag `org.openpitch.provenance` (`openpitch.core.video.provenance`,
[0010](../decisions/0010-video-files-carry-provenance.md)): one step per operation from
the original footage on, each naming its source by fingerprint, with its size, time base
and pts offset. `recode` keeps timestamps (offset 0), `clip` shifts them by the pts of its
first keyframe. A `recode` that cropped has `crop: [x, y, w, h]` in its source's pixels
([0028](../decisions/0028-recodes-cropped-to-the-pitch.md)): a pixel maps back as
`(x, y) + pixel * (w, h) / made size`. Readers that do not know it map by a scale,
which is wrong for a cropped file. A file made by `join` has a `join` step: `source` is the first part (no
offset), and `inputs` lists every part with its fingerprint, `start` (pts of its first
frame on the joined timeline, in the joined file's time base) and `part_start` (that
frame's pts in the part); `ProvenanceStep.part_at` maps a joined time to the part and its
pts. MP4 needs `movflags=use_metadata_tags` to write a custom key; Matroska
upper-cases tag names. With that flag FFmpeg also stores `creation_time` twice (movie
header and a key of its own) and reads it back as `<time>;<time>`, so derived files copy
the parsed time once, never the string (`core/video/metadata.py`); other players read
the movie header. `openpitch probe` shows the lineage. Applying annotations made on
a recode to the original is still to come.

A panorama written by `stitch` ([0012](../decisions/0012-two-camera-recordings-become-one-panorama.md))
has a `stitch` step: its `source` is the left camera, whose timeline the panorama
follows (offset: the pts of its first frame), `inputs` lists both cameras with the
audio sync (offset and drift), and `geometry` holds the rig geometry, the panorama
layout and the gains. Image coordinates map back through that geometry, not by a scale.
Readers that do not know `stitch` see no lineage (an unknown `op` fails validation).

A clip of a panorama rendered through its camera path
([0016](../decisions/0016-virtual-camera-paths-for-panoramas.md), [panorama.md](panorama.md),
"Rendering clips") has a `view` step: `source` is the panorama, the offset is the pts
of the first rendered frame (as for `clip`), and `view` holds the picture size, the
projection and the camera path (keyframes in the panorama's pts). Image coordinates map
back through the path and the layout of the `stitch` step before it, not by a scale.
`find_layout` stops at a `view` step, so the rendered clip is not taken for a panorama.
Readers that do not know `view` see no lineage.

A copy of a video with its data pack inside
([0029](../decisions/0029-a-data-pack-for-sharing-games.md), [sharing.md](sharing.md),
"Data packs") has an `embed` step: `source` is the plain video, offset 0, the same
size. It maps like a `clip` that kept everything, so carrying (`_SIMPLE`) and a crop's
profile lens go through it. Readers that do not know `embed` see no lineage.

## Encoder comparison
Measured with `tools/benchmarks/encoder_matrix.py` and `bdrate.py` on a 2 minute excerpt
of real Falcon footage (a match, lots of motion), converted to a lossless 1080p
reference that every encoder encodes; VMAF v0.6.1 and VMAF NEG against that reference.
BD-rate is the average bitrate difference at equal quality against NVENC H.264 p5 (what
`recode` uses); negative is better.

| encoder | curve (Mb/s → VMAF) | BD-rate VMAF / NEG | fps |
|---|---|---|---|
| NVENC H.264 p5 | 1.6 → 86.8, 2.6 → 90.9, 4.6 → 93.6, 7.4 → 95.2 | baseline | 190 |
| NVENC HEVC p5 | 1.6 → 88.2, 2.6 → 91.2, 4.4 → 93.3, 7.4 → 94.8 | -3.4% / -3.6% | 210 |
| NVENC HEVC p7, B-frame refs | 1.6 → 88.4, 2.6 → 91.3, 4.4 → 93.4, 7.4 → 94.9 | -5.7% / -5.4% | 127 |
| NVENC HEVC p7, B-frame refs, AQ | 1.5 → 86.9, 2.5 → 90.2, 4.3 → 92.4, 7.4 → 94.1 | +10.2% / +11.4% | 127 |
| NVENC H.264 p7, B-frame refs, AQ | 1.6 → 84.8, 2.7 → 89.1, 4.6 → 91.9, 7.7 → 94.0 | +38.6% / +40.9% | 170 |
| x264 fast | 1.6 → 85.3, 2.9 → 90.1, 6.1 → 93.3, 13.1 → 95.4 | +31.8% / +39.4% | 75-110 |
| x265 fast | 1.2 → 85.3, 2.1 → 89.4, 4.0 → 92.3, 7.6 → 94.3 | +11.0% / +10.8% | 46-68 |
| x264 medium | 1.7 → 86.0, 3.1 → 90.7, 6.3 → 93.7, 13.1 → 95.7 | +24.3% / +34.2% | 62-94 |
| x265 medium | 1.2 → 85.9, 2.3 → 90.0, 4.5 → 92.9, 8.8 → 94.8 | +6.0% / +8.7% | 33-58 |
| x265 slow | 1.4 → 89.2, 2.7 → 92.5, 5.5 → 94.5, 10.7 → 95.8 | -22.9% / -17.5% | 15-27 |
| x264 medium, `tune psnr` | 1.7 → 87.5, 3.1 → 91.7, 5.8 → 94.5, 11.0 → 96.2 | +3.6% / +4.2% | 72-101 |
| x265 medium, `tune psnr` | 0.8 → 81.8, 1.5 → 87.5, 3.0 → 91.4, 5.7 → 93.9 | +0.9% / +1.1% | 42-64 |

Findings:
- HEVC against H.264 with the same tuning: only 2-6% fewer bits when both are tuned for
  objective quality (NVENC without AQ: -3.4%; x265/x264 `tune psnr`: -2.3%), but 15-21%
  with psychovisual tuning on (NVENC with AQ: -20.7%; x265/x264 defaults: -15% to
  -17%). VMAF NEG agrees, so this is not a sharpening artifact. A plausible reason: grass
  and fine detail are mostly unpredictable texture, where residual coding dominates and
  HEVC's better prediction saves little; HEVC's large gains are reported at 4K, low
  bitrates and smoother content.
- VMAF penalizes AQ and psychovisual tuning heavily (they move bits to what the eye
  notices). Whether AQ looks better on this footage needs a visual check.
- NVENC H.264 without AQ is the best speed/efficiency trade-off by VMAF, so it stays the
  default. NVENC p7 and B-frame references gain only 2% for 40% of the speed. Only x265
  `slow` is clearly more efficient (-23%), at about one eighth of the speed.
- B-frames were not the issue: both NVENC encoders use 3 by default in this ffmpeg.



## Footage facts
XbotGo Falcon, measured on a real recording (18:31, 4K):
- A single MP4, HEVC Main 8-bit (hvc1 tag, which Apple devices play), yuv420p,
  3840x2160, 30 fps (average and real frame rate agree, likely constant).
- Full range BT.709, signalled only in the MP4 `colr` atom: the bitstream has VUI but no
  video signal type or colour description. The pixel data confirms full range (luma
  reaches 0 and 255). One slice per frame, no WPP, no tiles.
- ~38.7 Mb/s, ~290 MB/min: ~5.4 GB for the 18:31 file, ~8.7 GB for a 30 minute half.
- AAC stereo audio. Muxed by libavformat 61.7, so the file was remuxed or processed by an
  FFmpeg-based tool.
- Keyframes every ~1.0 s (30 frames), closed GOPs (no leading pictures). Packet pts are
  in a microsecond time base with small jitter (e.g. 5.000022).
- No `creation_time` in the container. The recording start is only in the file name
  (`VID_<YYYYMMDD>_<HHMMSS>_01_01.mp4`).
- Still unknown (issue): whether one long recording is ever split into several files, how
  footage is retrieved from the camera, and whether pts are truly constant-rate. Falcon
  has recorded 4K so far but supports several formats and resolutions.

DJI Osmo Action 6, measured on a real match recording from one camera (4:3 4K mode at
59.94 fps, Ultra Wide FOV, which DJI gives as 155°):
- MP4 files named `DJI_<YYYYMMDDhhmmss>_<NNNN>_D.MP4` (local start time).
  `creation_time` is in the container (UTC, whole seconds).
- HEVC Main 10, yuv420p10le, 3840x2880, 59.94 fps (60000/1001, time base 1/60000, no
  jitter), about 81 Mb/s: about 17.2 GB per 28 minutes, 37 GB/h.
- BT.709 limited range, signalled in the bitstream. No log or HLG profile in this mode.
- Keyframes every 60 frames (1 s), no B-frames. Tiles, one slice per frame, no WPP.
- Recordings split at 16 GiB (see "Multi-segment recordings" above). The split is
  frame-exact: the camera clock in `CAM meta` (below) steps by exactly one frame interval
  from the last frame of one file to the first of the next, and the two frames are
  adjacent in the pixels too. The timecode track continues across files (it is not time
  of day). It puts the next file 2-4 frames early, which is drop-frame timecode rounding.
- Other streams: AAC stereo 48 kHz (about 320 kb/s), two per-frame data tracks
  (`CAM meta`, `CAM dbgi`, below), a timecode track and an MJPEG cover image. `clip`,
  `recode` and `join` keep only video and audio.
- The data tracks are protobuf messages without a published schema
  (`tools/dji_metadata.py` decodes the wire format; paths below are field numbers).
  `CAM meta` (`dvtm_ac206.proto`, about 130 bytes per frame): a header in the first
  packet (model, firmware, serial number, video mode), then per frame a camera clock in
  µs since power-on (`3.1.2`, continuous across split files), an orientation quaternion
  from the IMU (`3.2.9`), the gravity direction in camera coordinates (`3.2.10`, i.e. the
  camera's tilt and roll) and the exposure: ISO (`3.2.3.1`, a float32), shutter
  (`3.2.4.1`: two varints in a byte string, numerator and denominator, `01 64` = 1/100)
  and white balance in kelvin (`3.2.6.1`). These were confirmed on a recording with the
  exposure set by hand (ISO 800, 1/100, 6000 K: every frame says so); with auto
  exposure, ISO and white balance change all the time and, as the light fades, the
  shutter drops to about one frame interval (1/63 at 59.94 fps) and ISO climbs past
  12800 (25600 seen). Under 50 Hz floodlights the auto shutter sits at 1/100, which
  does not flicker. `CAM dbgi`
  (`dbginfo_ac206.proto`, 4-10 KB per frame) is firmware debug state: the sensor name
  (OmniVision OV68A40), a sensor register blob, auto-exposure and tone-mapping
  parameters, histograms and memory addresses.
- The header records the settings: `2.5.1` is the FOV setting (1 Wide, 2 Standard
  (Dewarp), 3 Ultra Wide, 6 Natural Wide) and `1.9.1` is 1 with stabilization on (absent
  when off). Neither track has a lens model (no focal length or distortion
  coefficients), so each setting needs a calibration.
- Standard (Dewarp) is rectilinear: the camera removes the lens distortion. With
  stabilization off, the horizontal FOV is 103.5°; stabilization crops about 10° and
  makes the geometry vary slightly over time. Measured with `openpitch camera calibrate`,
  see [camera.md](camera.md).
- Each MP4 has an `.LRF` companion: 960x720 H.264 High, 8-bit, 29.97 fps, about 7.5 Mb/s,
  with keyframes at exactly the same times as the MP4. It is a ready-made proxy for
  playback and keyframe scrubbing; export still cuts the MP4
  ([0006](../decisions/0006-clip-markers-snap-to-keyframes.md)).
- Decoding (`openpitch bench-decode`, RTX 3080 laptop, 16 threads):

  | mode | decode fps (cores) | +RGB fps | scrub | random | step |
  |---|---|---|---|---|---|
  | software, 16 threads | 31 (1.7) | 27 | 674 ms | 1046 ms | 44 ms |
  | software, 4 threads | 26 (1.4) | 23 | 201 ms | 1051 ms | 44 ms |
  | NVDEC (cuda) | 82 (0.3) | 53 | 20 ms | 313 ms | 20 ms |

  Software decoding is not real time even on this laptop, because of the tiles (see
  "Threading" above). Coach laptops need a hardware decoder or the LRF proxy.
- Still open (issue): calibrations of the other FOV settings if they are ever used, other
  recording modes (8K, log), and the unidentified metadata fields. Two cameras: see
  [panorama.md](panorama.md).
