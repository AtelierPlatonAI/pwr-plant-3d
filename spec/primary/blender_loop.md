# Worker task: Blender scene of the whole loop 1

Read `spec/contracts.md` and `data/palette.json` first. Work only in `blender/` (+ outputs in `out/`).

## Goal
A script that builds the 3D scene of loop 1 from `data/geometry.json`, in the art direction of the color test (`blender/color_test.py`, validated by Thomas). Static scene for now: the molecule animation comes later.

## Scene content
- Reactor vessel and internals as in `color_test.py`, but every dimension from `geometry.json` (the color test used an older frame with z = 0 at the bottom: here z = 0 is the nozzle centerline). Keep the quarter cutaway facing the camera, adapted so the loop 1 inlet (azimuth -32) and outlet (0) nozzles are cut lengthwise and visible.
- The other 3 loops: only their nozzle stubs, cut flush.
- Hot leg, crossover leg, cold leg: pipes swept along the centerlines of `piping.*_points` with rounded corners (`*_bend_radius`), inner diameter and wall from the file. Cut lengthwise (half facing the camera removed) so the fluid path is visible.
- Steam generator: channel head (hemisphere) with the divider plate, tubesheet, tube bundle, lower shell, cone, upper shell, top head; cutaway facing the camera. Do not model 5626 tubes: show the U-tubes of a few rows near the cut plane (nested U-bends, correct OD, real pitch about 1.4 OD), the rest as a darker wrapper volume. Simplified moisture separators in the upper shell.
- Reactor coolant pump: casing (volute) with vertical suction at the bottom and horizontal discharge, motor stand, motor, flywheel housing, total height `pump.overall_height`; cutaway of the casing only.
- Dark studio as in the color test (camera rays dark, studio gradient in reflections, key softbox + rim strips, AgX, bloom). No labels in the images.

## Outputs
- `blender/build_loop.py`: `build_scene()` builds everything; CLI `-- --still NAME --out path [--preview]` renders one of the named cameras.
- Cameras: `overview` (3/4 high view of the whole loop, 4:5 portrait 2160x2700), `sg_head` (close-up of the SG channel head with the hot leg arriving and a few U-tubes), `vessel` (the color test framing, adapted).
- `out/loop_paths.json` (see `spec/contracts.md`): centerlines of the blender-owned segments.
- Stills rendered at 2160x2700, post-processed with `blender/finish.py` (it adds the temperature legend; you may add a flag to skip the legend) to `out/stills/NAME-1080x1350.png`.
- Fake streamlines are not needed except inside the pipes and the representative U-tube: draw them with the stream material of `color_test.py`, colored by temperature (cold legs blue, hot leg orange, SG tubes from orange to blue), so the stills show the whole loop color story.

## Quality rules (from Thomas, mandatory)
- Look at every still yourself before handing back, and zoom x3 on details (pipe cuts, U-bends, pump): no aliasing, no z-fighting, no floating parts, no coincident faces, bevels on cut edges.
- Before rendering: `nvidia-smi` (if a big LLM container uses the GPU, do not stop it yourself: report it).
- Supersampling: render 2160x2700, downscale lanczos to 1080x1350.

## Deliverables
- `blender/build_loop.py`, `blender/params.json` (any estimate you add), `blender/README.md`, the 3 stills, `out/loop_paths.json`.
- Commit on your branch (not the renders). Code identifiers and comments in English.
