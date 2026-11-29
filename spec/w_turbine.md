# Worker task: turbine island in Blender (turbine hall, turbine generator, MSR, condensers, feedwater train)

Read `spec/plant.md` first (contract), then `data/palette.json → plant`, `blender/plant/common.py`, `blender/README.md` and
`blender/build_loop.py` / `blender/lib3d.py` (art direction and helpers of the primary film: reuse them, do not edit them).

## Deliverables
- `blender/plant/turbine.py` (+ `blender/plant/params_turbine.json`): `build(mats)`; standalone run builds the turbine island alone
  (with a simple studio light rig and, for exterior stills, a plain blue-hour sky of your own), writes `out/paths_turbine.json`,
  renders stills.

## What to build (all from `plant.json`: `site.turbine_building`, `turbine`, `msr`, `condenser`, `condensate_feedwater`)
1. Turbine building: steel frame, metal cladding with vertical ribs, louvres, roller doors, roof with skylight strips and roof
   equipment, a few lit windows; inside the overhead bridge crane on its rails and the turbine deck. Exterior in
   `turbine_exterior_kept`; the roof and the long wall facing south (-y) in `turbine_exterior_removable` (one object per part).
2. Turbine generator on its pedestal, shaft along +x: HP (double flow) and the LP turbines (double flow, count from plant.json),
   generator, exciter. Casings cut open toward the south. Rotors with real blade rows per stage (stator and rotor rows, blade heights
   growing stage by stage, twisted long LP last stage blades), in `turbine_rotor` (one object per rotor, origin on the shaft axis).
   If `out/secondary1d.json` exists, take the stage count, mean radii and blade heights from its `stages` table, else from plant.json.
3. Main steam stop and control valves, crossunder pipes to the MSRs, MSRs (cut: chevron separators and reheater tube bundle),
   crossover pipes to the LP turbines.
4. Condensers under the LP turbines: shell, tube bundle (thousands of tubes, instanced), support plates, waterboxes at both ends,
   hotwell, circulating water pipes to `site.connections.cw_return_exit` and from `cw_supply_entry` (buried, below grade).
5. Condensate pumps (vertical can pumps), LP heaters, feedwater pumps (turbine driven) and HP heaters (horizontal shells), feedwater
   line to `site.connections.feedwater_exit`. Simple but credible shapes, real piping connections.
6. Detail insert `handoff_2` (`turbine_detail`): real-size condenser tubes (OD and wall of plant.json) near the bundle periphery facing
   the camera, a condensate film and droplets on the tubes (static, seeded), one hero droplet at `handoff_2` on top of the chosen tube,
   and that tube cut open lengthwise so the water inside (and `m3_start`) is visible.

## Paths (`out/paths_turbine.json`)
M2: `steam_valves` (from `main_steam_entry`), `hp_turbine` (one flow of the double flow, through every stage at mean radius between the
blades, with the swirl of the absolute flow, never through a blade), `crossunder`, `msr`, `crossover`, `lp_turbine` (same rules, one
flow of one LP turbine), `condenser_shell` (exhaust hood, down between tubes to `handoff_2`); return `hotwell`, `condensate_line`,
`feedwater_pumps`, `hp_heaters`, `feedwater_line` (ends at `feedwater_exit`). M3: `condenser_tube` (from `m3_start` to the tube
outlet), `cw_outlet_box` (ends at `cw_return_exit`); liquid fate `cw_inlet_box` (from `cw_supply_entry`), `condenser_tube_upstream`
(ends at `m3_start`). Points `handoff_2`, `m3_start` and the four connection points. Consecutive segments share their end points.

## Stills (`--still NAME`, look at them yourself, zoom x3)
`exterior` (turbine hall from the south at street level, 1.7 m eye height), `cutaway` (aerial, roof and south wall removed, whole
train visible), `hp_blades` (close on HP blade rows, the passage of the path visible), `lp_last_stage`, `condenser_cut`,
`handoff2` (tubes, film and droplets, field of view about 15 cm).

## Constraints
- Ownership: `blender/plant/turbine.py`, `blender/plant/params_turbine.json`. Nothing else.
- Values from `PL` at run time (they change while you work); your own values in `params_turbine.json`.
- Performance and look: `spec/plant.md`.

## Acceptance
`blender ... -P blender/plant/turbine.py -- --no-render` writes a valid `out/paths_turbine.json` (contiguous segments, connection
points equal to plant.json); the 6 stills exist and you looked at them. Commit on your branch (no Claude trailer).

## Report (French, under 300 words)
What is built, stills paths, triangle count and build time, estimated shapes, known defects.
