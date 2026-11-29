# Worker task: nuclear island in Blender (reactor building, 4 loops, SG secondary side, fuel insert, steam lines)

Read `spec/plant.md` first (contract), then `data/palette.json → plant`, `blender/plant/common.py`, `blender/README.md`,
`blender/build_loop.py` (the primary loop 1 scene, cut, with its art direction) and `blender/lib3d.py`.

## Deliverables
- `blender/plant/nuclear.py` (+ `blender/plant/params_nuclear.json`): `build(mats)` adds the nuclear island to a scene that already
  holds `build_loop.build_scene()`; standalone run builds both, writes `out/paths_nuclear.json`, renders stills.
- You may change `blender/build_loop.py` and `blender/lib3d.py` (you are their only owner in this wave) but only in a backward
  compatible way: `build_scene()` keeps working and `--still overview` still renders the primary film still.

## What to build
1. Reactor building (`plant.json → containment`): prestressed concrete cylinder and hemispherical dome with real wall thickness,
   steel liner, basemat, operating deck, polar crane on its rail, equipment hatch on the outside, the three vertical tendon buttresses,
   a few exterior details a passer-by would see (personnel airlock, stairs, roof railings). Exterior in `nuclear_exterior_kept`; the
   quadrant facing the south cameras (cylinder and dome, about 120 deg around azimuth -80) in `nuclear_exterior_removable`, cut faces
   in `cut` grey.
2. Loops 2, 3, 4 at the azimuths of `vessel.other_loops_outlet_azimuths`: steam generator, pump and pipes, uncut and simpler than loop 1
   but with the right shapes (rotate the loop 1 points of `geometry.json`). The pressurizer (about 16 m tall, on the hot leg of loop 4,
   estimated) with its surge line. Low concrete compartment walls (secondary shield) that do not hide loop 1 from the south.
3. Loop 1 steam generator secondary side, detailed and cut like the SG shell: wrapper and downcomer annulus, tube support plates,
   feedring with J-tubes, swirl vane separators (vanes visible), chevron dryer banks, steam dome, steam outlet nozzle with its flow
   restrictor, a subtle water level surface.
4. Detail inserts (`nuclear_detail`), real size, very close camera:
   - `fuel_insert` (see `spec/plant.md`): assembly corner with one rod cut open (UO2 pellet stack with chamfers and dishes, helium gap,
     Zircaloy cladding), one spacer grid, guide tubes; export the segment `core_subchannel`. The pellet cut face uses a radial
     temperature gradient material driven by a parameter (center glow orange-white to the cladding gold, colors from
     `common.temp_color_lin`; the video sets the values from `out/fuel1d.json`). Provide two small objects the video will animate
     for the fission schematic: a neutron (small cool sphere) and a nucleus pair (two warm spheres), hidden by default, plus an empty
     `fission_site` inside the pellet near the cut face.
   - `handoff_1`: a cluster of real-size U-tubes around the point (OD and pitch of `geometry.json → steam_generator`), with nucleate
     boiling bubbles on the outside of the tubes (static meshes, varied sizes, seeded) and one hero bubble at `m2_start`.
5. Main steam lines (4) and feedwater lines (4) from the SGs through the containment wall and the auxiliary building (isolation
   valves at `main_steam.msiv_point` for loop 1) to the turbine building. Loop 1 lines end exactly at
   `site.connections.main_steam_entry` and start at `site.connections.feedwater_exit`; cut so the molecule inside stays visible.
6. Other buildings of the nuclear island (`site.other_buildings`: auxiliary, control, fuel, diesel): exterior boxes with a real look
   (parapets, louvres, doors, rooftop equipment, a few lit windows), in `nuclear_exterior_kept`.

## Paths (`out/paths_nuclear.json`)
Segments `sg_bundle` (from `m2_start` up between two tubes to the top of the bundle), `sg_separators` (through one swirl separator, with
its swirl), `sg_dryers` (zigzag through one chevron), `sg_steam_outlet`, `main_steam_line`; return `sg_feedwater`, `sg_downcomer` (ends at
`m2_start`); plus `core_subchannel`. Points `fuel_insert`, `handoff_1`, `m2_start`, `main_steam_entry`, `feedwater_exit`. Consecutive
segments share their end points (1 mm).

## Stills (`--still NAME`, look at them yourself, zoom x3)
`exterior` (nuclear island from the south at street level, 1.7 m eye height, about 250 m away), `cutaway` (aerial, containment open,
4 loops visible), `sg_secondary` (cut upper SG: separators, dryers, feedring), `fuel` (cut rod and pellets, field of view about
5 cm), `handoff1` (tubes and bubbles, field of view about 10 cm), `steam_line`.

## Constraints
- Ownership: `blender/plant/nuclear.py`, `blender/plant/params_nuclear.json`, `blender/build_loop.py`, `blender/lib3d.py`. Nothing else.
- Values from `G`/`PL` at run time (they change while you work); your own values in `params_nuclear.json`.
- Performance and look: `spec/plant.md` (Eevee about 3 s per frame for the whole plant, instances, under about 4 M triangles).

## Acceptance
`blender ... -P blender/plant/nuclear.py -- --no-render` writes a valid `out/paths_nuclear.json` (contiguous segments, connection points
equal to plant.json); the 6 stills exist and you looked at them; `build_loop.py -- --still overview --preview` still works.
Commit on your branch (no Claude trailer).

## Report (French, under 300 words)
What is built, stills paths, triangle count and build time, estimated shapes, known defects.
