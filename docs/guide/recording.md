# Recording a game

Camera settings for footage that analysis can use, and how to check them at the pitch
without a laptop. Set everything by hand before kick-off; automatic settings drift
during a game, and so do shirt colours and the ball's sharpness with them.

## Settings
| setting | daylight | floodlights |
|---|---|---|
| shutter | 1/250 to 1/500 s | 1/100 s on 50 Hz mains (1/120 on 60 Hz) |
| ISO | 100 to 200; up to 400 when dull | as low as gives a bright enough picture |
| white balance | fixed, 5500 K (sun) to 6500 K (overcast, fog) | fixed, as the lights look right |
| frame rate | 50 fps | 50 fps on 50 Hz mains |
| field of view | Standard (dewarped) | Standard (dewarped) |
| stabilization | off on a tripod or mast | off on a tripod or mast |

- **Fast shutter.** A shot (about 25 m/s) moves the ball 25 cm in 1/100 s, more than
  its size, and it becomes a streak. In 1/500 s it moves 5 cm and stays a ball. Under
  floodlights a faster shutter shows the lights' flicker, so there the light is the
  only help.
- **Low ISO.** Lower ISO leaves more room before bright colours clip, and less noise.
  Above about 3200 the noise starts to hide a small, far ball. Under dim floodlights
  1/100 s may need ISO 10000 or more, though. Take it: a darker picture is no less
  noisy once brightened, and a shutter slower than 1/100 smears the ball. Fixing ISO
  and white balance by hand there keeps the picture steady.
- **Rather too dark than too bright.** A dark picture can be brightened later. A white
  or pale shirt that clipped has lost its colour for good, and the green of a kit
  washes out towards white long before it clips. One recording of a foggy morning
  (fixed ISO 800 and 1/100 s) shows what happens. A green kit came out almost white,
  and a goalkeeper and the referee looked like the white team, so team assignment
  could not tell them apart by colour.
- **Light that changes.** Fixed settings keep the colours the same all game. Fog
  lifting or the sun coming out over a morning brightens the picture, though. Set the
  exposure for the brightest light expected, and check it again before every game of
  a tournament or twin-game day.

## Check at the pitch
Record about 10 seconds with players in the picture, then play it back on the camera
or its phone app, zoomed in:
- **A white or light shirt** shows folds, stripes and numbers, not a flat white patch.
- **A coloured kit** looks like its colour, not a pale tint of it.
- **The grass** shows texture all over, also where the sun falls on it.
- **The ball** in motion is round or slightly oval, not a streak.
- **A histogram,** if the camera or the app shows one: nothing piled up at the right
  edge.

If whites are flat or colours pale, shorten the shutter or lower the ISO one step and
check again.

## Afterwards
`openpitch probe VIDEO` shows the exposure a DJI camera recorded (ISO, shutter, white
balance) and warns when it changed during the recording, or when the shutter was slow
or ISO high for a while. See [commands.md](commands.md).
