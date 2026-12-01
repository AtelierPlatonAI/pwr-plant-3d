# Whole plant scene (Eevee): build_plant.py

One Blender scene holding the three modules (nuclear, turbine, site), loop 1, the cooling tower plume, the two looks, the reveal,
the molecule and the helpers the video keys. Code and comments in English.

## Build

```
blender -b --factory-startup -P blender/plant/build_plant.py -- --still NAME [--preview] [--samples N] [--twice] [--out-dir DIR]
```

NAME: `full_street full_aerial full_reveal core_fuel m1_hot_leg handoff1 m2_separator hp_blades_molecule handoff2 fill_evaporation
plume_molecule`, a comma list, or `all`. `--cam tx,ty,tz,az,el,dist,lens` overrides the camera, `--no-render` only builds,
`--write-paths` rewrites `out/paths_*.json`, `--twice` renders each still twice (the second time is the steady frame time without
shader compilation). Stills go to `out/stills/plant_NAME.png` (2160x2700, 16 bit PNG).

From the video builder:

```python
import sys; sys.path.insert(0, "blender/plant")
import build_plant as BP
R = BP.build_plant("exterior")   # R["paths"], R["points"] (merged, plain lists), R["cam"], R["molecule"], R["modules"], R["stats"]
```

`build_plant()` order: `nuclear.prepare()` (must come first: without it the detailed SG secondary side is not built),
`build_loop.build_scene()` (resets the file), `common.materials()`, `nuclear.build`, `turbine.build`, `site.build`, then the Eevee
setup, world, rig, bloom, camera and molecule. Duplicate materials made by the three `common.materials()` calls are merged
(`concrete.001` into `concrete`). `site.py` is loaded under the name `plant_site` (its file name clashes with the stdlib `site`).
Modules never run their own `main()` when imported (`PWR_NO_MAIN`, `NUCLEAR_NO_MAIN`).
No standalone helper (placeholders, studio rigs, stage ground) is built by the modules' `build()`: those live in each module's still
code only. Measured: build 27 s (nuclear 12 s, turbine 1 s, site 14 s), about 6.7 M evaluated triangles, 250 objects.

## Looks (both keyable)

`set_look(params, frame=None)`; with `frame` it also keys. Keys of `params`:
- `exterior` 1.0 blue hour (sky world, warm low sun), 0.0 studio (dark background, rig), in between a blend of both worlds
  (Value node `look_mix`). The sun lamp (`plant_sun`) follows unless `sun` is given.
- `rig` `dict(target, az, scale, gain, cam_loc)`: the primary film studio rig (`rig_key`, `rig_rim_l`, `rig_rim_r`, `rig_fill`,
  `rig_fill_cam`) placed around `target` for a camera at azimuth `az`; power scales with `scale^2`. `None` switches it off.
  `set_rig(...)` is the same call. Scale 0.012 for a 0.2 m close-up, about 1 for a 20 m cutaway, 60 for the whole plant.
  `link_rig_to_interiors(True)` (light linking) makes the rig light only the interiors: used for the reveal, the exterior stays blue hour.
- `cherenkov` strength of the core glow (0.32 primary film value). The fuel close-up uses 0.02 so that the cut rod reads cleanly.
- `glare` bloom threshold, `plume_drift` drift of the plume billows (the plume itself is steady).

## Reveal

`reveal(f0, f1, mode="fade"|"slide", stagger=0.3)` keys the leaving of every object of every `*_exterior_removable` collection
(30 objects). "fade": each object gets its own copy of its materials with a Mix Shader driven by the object property `fade` (dithered
transparency, shadows follow); at `f1` the objects are also hidden from the render (`hide_render` keyed, constant). "slide": moves them by
`slide` m. `set_revealed(fraction)` is the static version (stills). Frame 25 of a 10 to 40 reveal is a clean half fade (checked).

## Clip range of close-ups

`set_clip(cam, start, end, frame)` keys `clip_start` and `clip_end` with CONSTANT interpolation (a shot never blends two ranges: a linear
blend between a 0.002 m and a 6000 m range cuts the horizon). `clip_for(distance)` proposes `(max(2 mm, 2 % of the distance), 6000)`.
`aim_camera(cam, loc, target, lens, shift_y, clip, frame)` does look-at, lens and clip together.

## Molecules

`out/molecules.json` is built by `python3 tools/molecules.py`. `Molecule` (`R["molecule"]`, a second one in `STATE["molecules"]`)
is a bright warm white emissive point (palette `plant.molecule`); `place(pos, radius, phase, frame, cam_loc)` sets and keys position,
size and the bubble rim (phase 1 vapor, 2 droplet: same point with a thin rim, never a filled sphere). With `cam_loc` the point is drawn
slightly closer to the camera at the same screen size, so a cut face in front of the path never hides it.
`load_molecules()`, `molecule_at(mols, name, t_s)`, `event_t`, `segment_t` read the samples.

## Eevee settings and performance

AgX Medium High Contrast, bloom by compositor Glare, shadows (2 rays, 6 steps), screen space ray tracing (half resolution), volumes
for the plume and the Cherenkov glow with `use_volume_custom_range` and `volumetric_end` = 3000 m (tile 4, 96 samples), 64 samples.
`set_visibility(show, hide)` culls collections per shot (render only). Things that cost time, and what the stills do:
- the ~30 warm lamp spots: shadows off (`set_lamp_shadows(False)`), only the lamps within 120 m of the camera cast shadows in the street
  view. With all lamp shadows on, the shadow buffer overflows and an aerial takes 6 s instead of 2.6 s;
- close-ups hide the exteriors (`show=("turbine_detail",)` made the handoff2 still 3 times faster at identical pixels);
- ray tracing is off in the close-ups with the molecule (`set_raytracing(False)`): the bright point leaves a smear on the nearby surfaces.

## Known limits

- The shaders compile at the first render of a session (10 to 15 s once); the figures in the report are steady frame times.
- Dithered fade: a partial fade shows a fine noise that TAA smooths at 64 samples; check at the real sample count.
- The plume is a steady volume (VDB from the CFD): `plume_drift` moves the billows only.
- Names that Blender suffixed (`lp_inner_casing.001` ...) come from the turbine module making two LP units, not from a collision between modules.
- The streamlines of the primary film are not built (`streams=False`): molecules replace them.
- `handoff2` and `fill_evaporation` are the slowest frames (many small transparent parts): `fill_evaporation` uses 40 samples.
