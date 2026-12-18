# Streaming and close-range navigation

The full-detail viewer follows the display refresh rate during camera movement and requests frames as needed at rest. Its first drawable tile dismisses the loading overlay while more detailed tiles continue loading. Both viewers can blend the last textured parent frame into the refined view over 180 ms when the camera pose and viewport stay fixed. Movement cancels the overlay. The reduced-motion preference disables the blend.

The lightweight viewer retains its cache budget. If ancestor loading fills the cache and new requests are refused while coverage is visible, it gives priority to visible descendants. A new interaction allows coarse coverage to load for newly exposed regions.

## Conversion results

Both entry manifests use compact JSON. Progress reports and checkpoints retain their existing formatting. On the same survey, the old and new manifests had identical parsed values.

| Entry | Previous size | Compact size | Reduction |
| --- | ---: | ---: | ---: |
| Full detail | 66,595 bytes | 15,532 bytes | 76.7% |
| Lightweight preview | 30,287 bytes | 8,932 bytes | 70.5% |

![Entry manifest sizes and close-range frame intervals](3d-tiles-streaming-results.png)

## Navigation measurements

With a 1280 × 720 viewport, screen-space error of 16, and a camera 80 m from a loaded roof, the test made four 17° round trips, taking 1.6 seconds per leg. The last three round trips gave six warm legs. The median of their measured frame rates increased from 30.0 to 115.4 FPS on the test workstation. The median of their P95 frame intervals fell from 35.60 to 11.50 ms. These measurements describe navigation within loaded content on that workstation. After actual mouse rotation and wheel input, there were no scene draws in the five-second interval starting two seconds after the last input.

In a separate delayed-load check, each new geometry response was held for 2.5 seconds. Both viewers retained parent coverage while waiting and displayed intermediate blend opacities during refinement. On the tested branch the lightweight viewer switched from `tile-23.glb` to `tile-20.glb` and `tile-22.glb` within its 512 MiB budget.

## Reproducing streaming checks

- Run `python3 native/tests/replacement_costs.py OUTPUT/tileset.json` to list parent and child triangles, draw primitives, geometry bytes, unique external texture bytes and file counts. Use `OUTPUT/preview/tileset.json` to audit the lightweight tree.
- Use `--first-zoom` in the existing residency collector. Set `firstZoom.overview`, `firstZoom.roof` and `firstZoom.neighbor` in the camera configuration. Each takes a local target in metres, yaw and pitch in radians, and a range-to-radius ratio. The route visits the overview, roof, adjacent building and original roof. Alternate the order of the compared variants and verify that their settled image hashes match.
- Check render cadence with completed scene renders. Record moving frame intervals separately from idle draw counts and first-visit requests. For idle measurements, use the viewer's actual input handlers and record the settling interval.
