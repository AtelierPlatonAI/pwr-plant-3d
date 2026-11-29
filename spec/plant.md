# Whole plant: shared contracts

Goal: a 4:5 video (about 100 s) that starts outside the plant (what passers-by see), opens the buildings, dives into the core
to show where the heat comes from (fuel assembly → fuel rod → cut UO2 pellet, one fission shown as a labelled schematic, temperature
from the pellet center to the water), then follows three water molecules, one per circuit, closely along the whole energy path. Primary molecule (core to steam generator
U-tube), relay through the tube wall to a secondary molecule (boils, steam line, HP turbine, MSR, LP turbine, condenser),
relay through a condenser tube wall to a cooling water molecule (condenser tube, pipe to the tower, sprays, fill,
evaporates, rises with the air, leaves in the plume). Story and texts: `spec/story_plant.md` (written later, for the video).

The primary loop is done (`spec/primary/`, repo pwr-loop-3d): its frozen outputs are in `data/primary/`
(`loop1d.json`, `loop_paths.json`, `molecule_path.json`, `streamlines.json`), its code in `model1d/`, `cfd/`, `blender/build_loop.py`.

## Frame and data
- Frame of `data/geometry.json` (z up, origin on the vessel axis at the nozzle centerline, loop 1 hot leg along +x), extended to the
  whole site: site +x points from the containment toward the turbine building (shaft along +x). Units SI.
- All values come from `data/geometry.json` (primary) and `data/plant.json` (site, containment, SG secondary side, steam and power
  conversion, condenser, circulating water, cooling tower, ambient), read through `pwr/geom.py`: `G("...")`, `PL("...")`,
  `tower_radius(h)` (shell radius at height h above grade, shared by CFD and Blender). Never hard-code a value that exists there.
- Many `plant.json` values are integrator estimates; the data worker is replacing them with sourced values in parallel. Your code must
  read them at run time and keep working when they change (counts included: number of LP turbines, MSRs, heater stages, tower column pairs).
- A value you need that is missing: put it in your own params file (`secondary/params.json`, `tertiary/params.json`,
  `cfd_tower/params.json`, `blender/plant/params_<module>.json`) with the `{v, st, src}` format. Only the data worker edits
  `data/plant.json`; nobody edits `data/geometry.json`, `data/palette.json`, `pwr/geom.py`, `blender/plant/common.py` (integrator).
- Art direction: `data/palette.json` → `plant` (heat cascade 15 to 330 degC, exterior materials, blue-hour sky, rules), plus the primary
  film look (`blender/color_test.py`, `blender/build_loop.py`). `blender/plant/common.py` holds the shared materials and helpers.

## Molecules and segments (flow order)
Each molecule path is a list of segments; geometry owner = who writes the centerline.

M1, primary (`data/primary/molecule_path.json`, frozen): pump, cold_leg, inlet_nozzle, downcomer, lower_plenum, core, upper_plenum,
outlet_nozzle, hot_leg, sg_inlet_plenum, sg_tubes, sg_outlet_plenum, crossover_leg. The video follows it from the core (where it
picks up the heat of a fuel rod) up to `handoff_1`.

**fuel_insert**: the position of M1 in `data/primary/molecule_path.json` when it crosses mid-height of the active core
(z = `core.active_bottom_z` + 0.5 x `core.active_height`). The nuclear module builds there a real-size detail: one fuel assembly corner
(17x17 lattice, `plant.json → fuel`: pellet, gap, cladding, pitch, guide tubes, one spacer grid) with one rod cut open (pellet stack,
helium gap, cladding), and exports the local subchannel centerline `core_subchannel` (vertical, about 1.2 m, passing through
`fuel_insert`, between four rods next to the cut rod): the molecule path is snapped onto it locally.

**handoff_1**: the point at 30 % of the arclength of `data/primary/loop_paths.json` → `segments.sg_tubes` (one U-tube of the cut
plane, hot side, going up). M1 is there inside the tube; M2 starts just outside the same tube, at the same height (`m2_start`).

M2, secondary (followed part, then the return that closes the loop):

| # | name | label_fr | owner |
|---|------|----------|-------|
| 0 | `sg_bundle` | faisceau tubulaire | nuclear |
| 1 | `sg_separators` | séparateurs | nuclear |
| 2 | `sg_dryers` | sécheurs | nuclear |
| 3 | `sg_steam_outlet` | sortie vapeur | nuclear |
| 4 | `main_steam_line` | ligne vapeur principale | nuclear (ends at `site.connections.main_steam_entry`) |
| 5 | `steam_valves` | vannes d'admission | turbine |
| 6 | `hp_turbine` | turbine haute pression | turbine |
| 7 | `crossunder` | vers les sécheurs-surchauffeurs | turbine |
| 8 | `msr` | sécheur-surchauffeur | turbine |
| 9 | `crossover` | vers les turbines basse pression | turbine |
| 10 | `lp_turbine` | turbine basse pression | turbine |
| 11 | `condenser_shell` | condenseur | turbine (ends at `handoff_2`) |
| 12 | `hotwell` | puits du condenseur | turbine |
| 13 | `condensate_line` | pompes d'extraction et réchauffeurs basse pression | turbine |
| 14 | `feedwater_pumps` | pompes alimentaires | turbine |
| 15 | `hp_heaters` | réchauffeurs haute pression | turbine |
| 16 | `feedwater_line` | ligne d'eau alimentaire | turbine (ends at `site.connections.feedwater_exit`) |
| 17 | `sg_feedwater` | arrivée d'eau alimentaire | nuclear (exit point → feedwater nozzle → feedring) |
| 18 | `sg_downcomer` | descente annulaire | nuclear (feedring → downcomer → tubesheet → back up to `m2_start`) |

**handoff_2**: on the outer surface of one condenser tube (top of the tube, where the steam condenses into a droplet); M3 starts inside
the same tube at the same section (`m3_start`).

M3, cooling water (followed fate: evaporation; then the liquid fate for the loop time):

| # | name | label_fr | owner |
|---|------|----------|-------|
| 0 | `condenser_tube` | tube du condenseur | turbine (from `m3_start` to the tube outlet) |
| 1 | `cw_outlet_box` | boîte à eau de sortie | turbine (ends at `site.connections.cw_return_exit`) |
| 2 | `cw_return_pipe` | conduite vers la tour | site |
| 3 | `tower_riser` | colonne montante | site |
| 4 | `tower_distribution` | distribution d'eau chaude | site |
| 5 | `tower_spray` | pulvérisation | site |
| 6 | `tower_fill` | corps d'échange | site (ends at `m3_evaporation`) |
| 7 | `tower_air` | montée dans la tour | cfd_tower (air streamline from the fill to the tower exit plane) |
| 8 | `plume` | panache | cfd_tower (same streamline outside the tower) |
| liquid fate | `tower_rain`, `tower_basin`, `cw_pumps`, `cw_supply_pipe`, `cw_inlet_box`, `condenser_tube_upstream` | zone de pluie, bassin, pompes de circulation, conduite d'amenée, boîte à eau d'entrée, tube du condenseur | site (first four), turbine (last two, ends at `m3_start`) |

## Files exchanged (under `out/`, git-ignored, regenerated by scripts)
- `out/paths_<module>.json` (module = nuclear, turbine, site), written by `common.write_paths`:
  `{"frame", "module", "step_m": 0.05, "segments": {name: [[x, y, z], ...]}, "points": {name: [x, y, z]}}`.
  Segments in flow direction, centerline of ONE representative path (the one the camera will follow: e.g. one gap between tubes, one
  blade passage at mean radius with its swirl, one condenser tube, one spray nozzle). Consecutive segments share their end points;
  connection points are exactly the `plant.json` ones. Required points: nuclear `fuel_insert`, `handoff_1`, `m2_start` (and the segment `core_subchannel`); turbine `handoff_2`, `m3_start`;
  site `m3_evaporation`, `tower_exit_center`.
- `out/fuel1d.json`, `out/secondary1d.json`, `out/tertiary1d.json` (sim1d): see `spec/w_sim1d.md`.
- `out/cfd_tower/streamlines.json`, `out/cfd_tower/plume_points.json`, `out/cfd_tower/summary.md` (tower_cfd): see `spec/w_tower_cfd.md`.
- Later (integrator / video): `out/molecules.json` (3 molecules, samples `[t_s, x, y, z, temp_c, p_pa, speed_ms, segment_index, phase]`).

## Blender module contract (nuclear.py, turbine.py, site.py in `blender/plant/`)
- `build(mats) -> {"paths": {...}, "points": {...}}` adds the module to the current scene; `mats = common.materials()` plus the
  module's own materials. Standalone run: `blender -b --factory-startup -P blender/plant/<module>.py -- --still NAME [--preview]` builds
  what it needs, writes `out/paths_<module>.json` and renders `out/stills/<module>_<NAME>.png`; `--no-render` builds and writes paths only.
- Collections (`common.coll`): `<module>_exterior_kept`, `<module>_exterior_removable` (shell parts the cutaway reveal fades out;
  one object per removable face or sector, clear names), `<module>_interior`, `<module>_detail` (close-up inserts: real-size tubes,
  bubbles, droplets, fill sheets), `<module>_rotor` (turbine rotors only: one object per rotor, origin on the shaft axis, so the video
  can spin them).
- Cutaways open toward the south overview cameras (`site.film_cameras.overview_az_deg` = -80 deg seen from each building); the primary
  loop cut of `build_loop.py` is already on that side.
- Performance budget: the whole plant must build in under 3 minutes and render in Eevee at 2160x2700 in about 3 s per frame on the
  RTX 3090. Use instances (linked duplicates, collection instances or Geometry Nodes instances) for repeated parts (blades, tubes,
  fill sheets, columns, bolts); keep each module under about 4 M evaluated triangles. Full detail only where the camera goes close.
- Exterior realism: what a passer-by sees must look like a real plant (proportions, openings, doors, louvres, stairs, cable trays,
  piping racks where visible), sober, no toy look. Interior: the primary film look.
- GPU: up to three Blender workers share the RTX 3090. Iterate with `--preview` (50 %, 64 samples) and render final stills at
  2160x2700, 128 samples. Look at your stills yourself, zoom x3 on details, fix anything that looks cheap.

## Tools
- Blender 5.2.5: `~/opt/blender-5.2.5-linux-x64/blender -b --factory-startup -P script.py -- args` (Cycles OPTIX for stills).
- OpenFOAM v2512: `docker run --rm --user $(id -u):$(id -g) -v $PWD/cfd_tower:/work opencfd/openfoam-default:2512 bash -c 'cd /work && source /usr/lib/openfoam/openfoam2512/etc/bashrc && ...'` (always `cd /work`, the entrypoint ignores `-w`). See `cfd/` for the vessel case (same conventions).
- Python: system `python3` has numpy, scipy, PIL (no matplotlib). Extra packages (iapws, ...) go in a local `.venv/` of your folder.
- Every wait loop checks that the process is still alive (never wait forever on a word in a log).

## Git
- Work on your branch in your worktree, commit there (several commits are fine). No `Co-Authored-By` or other Claude trailer in
  commit messages. Never push, never touch `main`.
