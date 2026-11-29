# Worker task: OpenFOAM CFD of the reactor vessel (streamlines)

Read `spec/contracts.md` first. Work only in `cfd/` (+ outputs in `out/cfd/`).

## Goal
Real streamlines of the water inside the vessel, from the loop 1 inlet nozzle to the outlet nozzles: inlet nozzle, downcomer, lower plenum, core, upper plenum, outlet nozzle. They replace the hand-drawn lines of the color test.

## Model
- Fluid domain built from `data/geometry.json` only: 4 inlet nozzles (azimuths: loop k inlet = `vessel.inlet_nozzle_azimuth` + 90 k), 4 outlet nozzles (`other_loops_outlet_azimuths`), downcomer between `internals.barrel_outer_radius` and `vessel.inner_radius` (neutron pads can be ignored at first), lower plenum inside the bottom head below `internals.barrel_bottom_z`, core inside the barrel between `internals.lower_core_plate_z` and `internals.upper_core_plate_z0`, upper plenum inside the barrel up to `internals.upper_support_plate_z0`, outlet nozzles passing through the barrel (closed annulus around them). The upper head region is excluded (wall at the upper support plate). Plates: thin porous zones or simple openings, your choice, documented.
- Generate the surfaces with a Python script (`cfd/make_geometry.py`, writes STL with named patches: `inlet_1..4`, `outlet_1..4`, `walls`); mesh with `blockMesh` + `snappyHexMesh` (target 2 to 5 million cells; 28 cores, 62 GB RAM, use `decomposePar` on about 24 ranks).
- Steady incompressible RANS (`simpleFoam`), k-omega SST with wall functions. Water at about 300 degC and 15.5 MPa: rho about 720 kg/m3, nu about 1.25e-7 m2/s (compute them with IAPWS in a venv and store in `cfd/params.json`).
- Inlets: uniform velocity from `thermal_hydraulics.volumetric_flow_loop_design` over the inlet nozzle area. Outlets: fixed pressure.
- Core: porous zone (`explicitPorositySource`, Darcy-Forchheimer), axial resistance calibrated so the core pressure drop is a plausible share of `thermal_hydraulics.dp_vessel` (state your assumption), lateral resistance about 10x axial.
- No energy equation: temperatures come from the 1D model.

## Streamlines
- Seed about 80 points spread over the loop 1 inlet nozzle cross-section; track forward to the outlets (`streamLine` function object or `postProcess -func streamLine`), plus about 40 seeds at the core inlet plane spread over the core section (so the core is well covered even if the inlet seeds bunch up).
- Convert to `out/cfd/streamlines.json`:
```json
{"frame": "geometry.json", "porosity_core": 0.55,
 "lines": [{"seed": "inlet_1", "points": [[x, y, z]], "speed": [0.0], "time_s": [0.0], "segment": ["inlet_nozzle"]}]}
```
  `time_s` is cumulative along the line (integrate ds / |U|; in the porous core use the interstitial speed = superficial / porosity). `segment` tags each point with the segment names of `spec/contracts.md`. Resample points every 0.05 m.

## Checks (put them in `out/cfd/summary.md`)
- residuals converged, mass balance in/out per nozzle
- pressure drop inlet to outlet vs `dp_vessel`
- time spent in the vessel along the lines (median, min, max) and fraction of lines that reach an outlet
- two PNG slices drawn with PIL from sampled data (velocity magnitude on the vertical plane through the loop 1 nozzles, and on a horizontal plane in the downcomer at mid-core height) in `out/cfd/`

## Deliverables
- `cfd/make_geometry.py`, `cfd/case/` (system, constant, 0), `cfd/run.sh` (one command from the geometry to `streamlines.json`), `cfd/to_json.py`, `cfd/params.json`, `cfd/README.md` (choices, assumptions, run time).
- Commit on your branch (not the mesh or results: see `.gitignore`). Code identifiers and comments in English.
