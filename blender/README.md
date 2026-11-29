# blender/: scene of loop 1

`build_loop.py` builds the whole primary loop 1 from `data/geometry.json` (through `pwr/geom.py`) in the art direction of `color_test.py`
(same materials, key softbox + rim strips, studio world with the Light Path trick, AgX, compositor bloom, temperature stream material).
`lib3d.py` holds the helpers (colors, mesh builders, boolean cutters, pipe sweeps, render setup).

## Run

```
~/opt/blender-5.2.5-linux-x64/blender -b --factory-startup -P blender/build_loop.py -- --still overview --out out/stills/overview_raw.png
python3 blender/finish.py out/stills/overview_raw.png out/stills/overview     # vignette + legend + lanczos 1080x1350
```

Stills: `overview`, `sg_head`, `vessel` (2160x2700, 4:5). Options: `--preview` (50 %, 160 samples), `--samples N`, `--no-render`
(build only, still writes `out/loop_paths.json`), `--dump-params` (rewrite `blender/params.json`), `--no-streams`, `--cam tx,ty,tz,az,el,dist,lens`
(debug camera). The legend labels come from `temperature_range_c`; the font is `assets/fonts/Inter-Medium.ttf` (SIL OFL, copy in the repo). `finish.py ... --no-legend` skips the temperature legend (used for `sg_head`, where it would cover the hot leg).
The raw render needs `colormap.json` next to it (written by `build_loop.py`).

## What is modelled

- Vessel (bottom head, shell, nozzle belt, flange, closure head with CRDM stubs and flange nuts), 2 loop 1 nozzles + 6 stubs of the other 3 loops
  (cut flush), core barrel with outlet opening and nozzle insert, 4 plates, 193 fuel assemblies with spacer grids, guide tubes, Cherenkov volume.
- Hot leg, crossover leg, cold leg: half pipes swept along the `piping.*_points` with rounded corners (fillet), real ID and wall.
- Steam generator: channel head (hemisphere) with 2 bored nozzles and the divider plate, tubesheet, lower shell, cone, upper shell, top head,
  dark tube bundle wrapper (with the U-bend dome), 4 rows of real U-tubes (OD 17.48 mm, pitch 1.4 OD, nested bends), moisture separators and dryer.
- Pump: volute casing with vertical suction (bottom) and horizontal discharge, impeller, motor stand, flywheel housing, motor; total height 8.21 m.
- Fake streamlines (9 filaments, colors from `temperature_range_c` of the palette and `t_cold`/`t_hot` of `geometry.json`, core exit from `out/loop1d.json` if present) that run through the whole loop, colored by temperature (cold legs blue, hot leg orange, tubes orange to blue).

## Cutaway design

- Vessel: the sector az -105..25 deg is removed above z = 0 and below z = -0.75 m. The belt between the two is kept, so both loop 1 nozzles
  (az -32 and 0) are cut lengthwise by the plane z = 0 and stay attached to the vessel.
- Horizontal pipe runs are cut by a horizontal plane (top half removed, seen from above); vertical runs by a vertical plane facing the camera.
- SG body: half space on the side of the divider plate normal (plane parallel to the U-tube planes, so the nested bends are seen face on);
  channel head: the two half spaces that contain the nozzle axes. Pump casing: vertical plane through the pump axis.

## Files

- `params.json`: every value added here (cutaway, cameras, pump/SG details), format `{v, st, src}`. Delete it and run with `--dump-params` to regenerate from the code defaults.
- `out/loop_paths.json`: `{frame, step_m, segments}`; each segment is resampled every 0.05 m of arclength, the first point of a segment is the last point of the
  previous one. `sg_tubes` is the mean U-tube (bend radius `steam_generator.ubend_radius_mean`, straight legs so that the length above the tubesheet is `mean_tube_length_above_tubesheet`, 17.6 m with the two tubesheet passes), from the tubesheet bottom up and back; `pump` goes from the suction up through the
  casing along a spiral to the discharge.

## Video (animate.py, video_plan.py, compose.py, render_video.sh)

`blender/render_video.sh` builds everything into `out/video/` (see the header of the script for the sub-commands: `plan`, `check`, `frames`, `encode`, `stills`).

- `video_plan.py` (pure Python): molecule clock (`sim_of_video`, about 2.85 video s per simulated s, slower near the two N-16 events and faster where the water runs fast),
  follow camera (smoothed target, anticipated turns, keys in loop time `FOLLOW_KEYS`), overview drift, dive and pull back, effect envelopes. Writes `out/video/plan.json`
  and prints the checks (molecule inside the frame, camera speed).
- `animate.py` (Blender): `build_loop.build_scene()` + the CFD lines of the vessel (monkeypatched `vessel_path`) + the molecule (sphere, tapered trail, flash, gamma shell)
  + camera and light rig driven frame by frame from the plan. `--check` ray casts camera to molecule (wall in between?). Eevee, 64 samples, 2160 x 2700.
- `compose.py` (PIL, numpy): vignette, dither, title, unit labels beside the units, captions, HUD (place, simulated time, temperature on the legend), end card, then
  ffmpeg (libx264 crf 16, yuv420p TV range) to `pwr-loop-master-2160x2700.mp4` and `pwr-loop-1080x1350.mp4` (lanczos).
- The molecule is drawn slightly toward the camera (same screen size, `lift_of`) so that a cut face never hides it; magenta only inside the follow.
