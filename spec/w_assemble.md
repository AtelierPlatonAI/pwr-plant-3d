# Worker task: assemble the whole plant scene, build the 3 molecule paths, check the look in Eevee

Read `spec/plant.md`, `spec/story_plant.md` (the film), `data/palette.json → plant`, then the three modules in `blender/plant/`
(`nuclear.py`, `turbine.py`, `site.py`, plus `common.py`) and `blender/build_loop.py`. All 3D modules, 1D models and the tower CFD are
done and their outputs are in `out/` (paths_*.json, fuel1d/secondary1d/tertiary1d.json, cfd_tower/, site_plume.vdb, stills/).
The previous film's pipeline is a good reference: `blender/animate.py`, `blender/video_plan.py`, `blender/compose.py`,
`tools/molecule_path.py`.

## Deliverables
1. `blender/plant/build_plant.py`: `build_plant(look="exterior"|"interior") -> dict` builds the whole plant in one scene:
   `nuclear.prepare()`, `build_loop.build_scene()`, `common.materials()`, `nuclear.build`, `turbine.build`, `site.build`,
   `site.setup_world_exterior`. Merge the paths and points of the modules. Check name collisions (materials, collections, objects),
   remove the standalone-still helpers (placeholders, studio rigs of a module) from the assembled scene. Eevee setup for the film
   (AgX Medium High Contrast, bloom, shadows, `volumetric_end` large enough for the plume, plume drift node available).
   - Two looks, both keyframable by the video: exterior (blue-hour world + sun) and interior close-ups (the primary film studio look:
     dark background, key softbox + rim strips placed around a target, Cherenkov). Provide `set_look(params, frame)` style helpers the
     video can key (world strength, sun, rig energy and position).
   - Reveal: a function that keys the fade-out (or slide) of every `*_exterior_removable` collection between two frames.
   - Close-ups of millimetre parts in a 2 km scene: the camera clip start/end must be keyable per shot (avoid z-fighting).
   - Known integration points: the fuel insert sits in the removed sector of the vessel and floats in the Cherenkov halo (make the
     halo keyable so the fuel close-up reads cleanly); the plume needs `eevee.volumetric_end` of about 3000 m.
2. `tools/molecules.py` → `out/molecules.json` exactly as `spec/story_plant.md` describes (m1, m2, m3; columns
   `[t_s, x, y, z, temp_c, p_pa, speed_ms, segment_index, phase]`; events `handoff_1`, `handoff_2`, `evaporation`, `plume_droplet`).
   Positions from the paths, timing from the 1D outputs, the CFD line seeded at `m3_evaporation` (it exists in
   `out/cfd_tower/streamlines.json`, nearest seed distance 0). Check: continuous positions (no jump > 5 cm between samples except
   where the path itself turns), monotonic time, speeds consistent with the 1D velocities, every segment present in order.
3. Eevee look check, 2160x2700, rendered and looked at by you (zoom x3): `full_street` (whole plant from the road, blue hour, plume),
   `full_aerial` (before reveal), `full_reveal` (after reveal, three circuits readable), `core_fuel` (fuel insert with the molecule),
   `m1_hot_leg`, `handoff1`, `m2_separator`, `hp_blades_molecule`, `handoff2`, `fill_evaporation`, `plume_molecule`. Draw the molecule
   (bright warm white point, `palette.plant.molecule`, always the brightest thing; vapor = same point with a thin bubble rim). Report
   the Eevee time per frame for each still and the scene build time.
4. `blender/plant/README.md`: how to build, looks, reveal, clip, molecules, known limits.

## Constraints
- Ownership: `blender/plant/build_plant.py`, `blender/plant/README.md`, `tools/molecules.py`, and small backward compatible fixes in
  `blender/plant/{nuclear,turbine,site}.py` or `blender/build_loop.py` only when the assembly needs them (list them in the report).
  No camera animation and no video render (that is the next worker).
- Performance: build under 3 min, Eevee about 3 s per frame or less at 2160x2700 on the RTX 3090 (measure). If the whole plant is too
  heavy, add a per-shot visibility helper (hide what is far or behind the camera) rather than lowering the look.
- Code and comments in English. Every wait loop checks that the process is alive.

## Acceptance
`blender -b --factory-startup -P blender/plant/build_plant.py -- --still NAME` renders each still; `python3 tools/molecules.py` writes a
valid `out/molecules.json` and prints its checks. Commit on your branch (no Claude trailer).

## Report (French, under 300 words)
Build time, triangles, Eevee time per still, stills paths, molecule path checks (durations per molecule, max speed, any blend), what
you changed in the modules, known defects.
