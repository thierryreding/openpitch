# 0016: A virtual camera shows panoramas, along paths stored with clips

- Status: proposed
- Date: 2026-11-26

## Context
The two-camera rig gives a 185° cylindrical panorama (0012). Watched whole, it looks odd:
the near touchline, a few metres from the rig, bends into a V, since no projection keeps
a line that close straight across 180°. Test stills from a training showed that a
normal (rectilinear) view of about 80°, panned across the panorama, looks like a
broadcast camera, and that a Panini projection of the whole width makes a natural
overview. Coaches want highlights they can send to players: normal 1080p videos that
follow the action and play on any phone.

## Decision
- Studio shows a panorama through a virtual camera: a rectilinear view of the rig's
  surroundings, panned (yaw), tilted (pitch) and zoomed (field of view) by the user, or
  the Panini overview of the whole width. The rig geometry and the panorama layout come
  from the panorama's lineage (0010) or its `.stitch.json`.
- A clip (an `event` in the annotations file, 0005) can carry a camera path: keyframes
  of time (pts), yaw, pitch and field of view in degrees, in the panorama's rig frame,
  interpolated smoothly between them. A clip without a path shows and exports as today.
- A path can be made by hand (move the view while scrubbing, set keyframes) or follow
  the action automatically from the tracking data (the ball when it is known, else the
  players' centre of mass, smoothed so the camera does not jitter). An automatic path
  is a suggestion (`status: suggested`, 0005) until a person confirms or adjusts it.
- Exporting a clip with a path renders the virtual camera's view as a normal video
  (1080p H.264 by default). It renders from the cameras' originals through the stitch
  geometry when they are at hand, else from the panorama, so zooming in keeps detail.

## Consequences
- The panorama stays the master for analysis and clipping; how it is viewed is separate.
- Events gain an optional field. Older OpenPitch reads such events but ignores the
  path, exports the clip unframed, and drops the path if it edits the clip.
- Rendering a clip is an encode, not a stream copy: slower than plain clip export, and
  done on export only.
- Following the action depends on tracking quality: a wrongly chosen ball pulls the
  camera away. Smoothing, and the suggestion being reviewed, limit the damage.
