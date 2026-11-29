# cfd: OpenFOAM model of the reactor vessel

One command: `bash cfd/run.sh fine` (or `coarse` for a quick check). It builds the surface, the mesh, runs the flow, tracks the streamlines (`track.py`, not the OpenFOAM `streamLine` function object) and writes `out/cfd/streamlines.json`, `out/cfd/summary.md`, `out/cfd/slice_vertical.png`, `out/cfd/slice_horizontal.png`, `out/cfd/lines_overview.png`.
`FROM=mesh|solve|post|report` resumes from a stage. `FROM=track bash cfd/run.sh fine` only refreshes the seeds and the derived porosity, reruns the Python tracking and `to_json.py` (no OpenFOAM, no Docker, about 25 s). `NP` sets the MPI ranks (default 24). Needs Docker (`opencfd/openfoam-default:2512`) and `cfd/.venv` (created on first run: numpy, scipy, pillow, trimesh, manifold3d, iapws).
The speeds and times need the 1D temperature profile: `to_json.py` reads `vessel_profile` in `out/loop1d.json` (written by `model1d/loop1d.py`; `run.sh` calls `loop1d.py --profile-only` when it is missing).

## Files
- `make_geometry.py`: fluid-domain surface with CSG (manifold3d) from `data/geometry.json`, written as STL with regions `inlet_1..4`, `outlet_1..4`, `walls`.
- `make_case.py`: writes `case/system`, `case/constant`, `case/0` and the seed lists (`seeds.json`). Computes water properties (IAPWS-97), the porous coefficients and the core porosity, stored in `params.json` (`computed`, `porosity_core`). `--seeds-only` refreshes only the porosity and the seeds.
- `track.py`: streamline tracking in Python on the converged cell-centre velocity.
- `case/`: generated OpenFOAM case (mesh, processors, logs are git-ignored).
- `to_json.py`: runs the tracking, segment tagging, density-corrected speeds and residence times, hero line, `summary.md`, cut-plane PNGs (VTK from OpenFOAM).
- `params.json`: values that are not in `geometry.json`, format `{v, st, src}`.

## Model
- Domain: vessel inner wall (hemispherical bottom head, cylinder), core barrel as a 57 mm solid shell from `barrel_bottom_z` up, 4 inlet nozzles opening into the downcomer, 4 outlet nozzles crossing the downcomer and the barrel. Top closed at `upper_support_plate_z0` (upper head excluded). Nozzle end planes at `nozzle_end_radius` are the inlet/outlet patches.
- Outlet nozzle tube in the downcomer: solid wall 0.10 m thick (assumption, `estimated`), so the downcomer annulus is closed around it.
- Plates and internals above and below the core (lower support plate, flow skirt, guide tubes, support columns, neutron pads) are ignored: the lower plenum is open to the bottom head, the upper plenum is empty. Simplifications, no flow redistribution devices.
- Steady incompressible RANS (`simpleFoam`), k-omega SST, wall functions (no layers), water at 300 degC and 15.51 MPa. Inlets: uniform velocity (`volumetric_flow_loop_design` / nozzle area, same on the 4 loops). Outlets: fixed pressure.
- Core: `explicitPorositySource` (Darcy-Forchheimer) in a cylinder of the equivalent core radius between `lower_core_plate_z` and `upper_core_plate_z0`. Axial coefficient calibrated so the core pressure drop is 50 % of `dp_vessel` (assumption). Lateral resistance is 10 times the axial one. The annulus between the core and the barrel is a second porous zone (bypass) with the Forchheimer coefficient that gives the bypass fraction `core_bypass_fraction` at the same pressure drop.
- Core porosity is derived, not assumed: core flow area (264 rods and 25 thimbles removed from 193 assembly cells, the data of `model1d/params.json`, 5.03 m2) divided by the equivalent core section (pi r^2 with `core.equivalent_radius`, 8.92 m2) = 0.564 (`porosity_core`, `st: derived`). It only converts the superficial speed into the interstitial speed in the fuel zone for the residence times (`speed` and `time_s` in the JSON are interstitial there); the porous source does not use it.

## Streamlines
Tracking is done in Python (`track.py`) on the converged cell-centre velocity (inverse distance interpolation of the 8 nearest cells, RK2, 2 cm steps), not with the OpenFOAM `streamLine` function object: the latter drops the lines that hit the core barrel or a wall at a stagnation point (only 39 % of the inlet seeds reached an outlet on the coarse mesh). The tracker uses the analytic signed distance of the fluid domain and slides along the walls.
80 seeds are spread over the loop 1 inlet nozzle section **on the nozzle end plane** (depth 0, r = `vessel.nozzle_end_radius`, exactly where `cold_leg` ends), and 40 seeds on a plane 0.12 m above the lower core plate. Lines are resampled every 0.05 m. A line "reaches an outlet" when it ends on an outlet nozzle end plane; `exit_outlet` gives which one (1 = loop 1). Segment names come from the position of each point (rules in `to_json.py`: the outlet nozzle starts at the barrel inner radius, the core is between the core plates, the inlet nozzle ends at the vessel inner radius).
- `hero_index` (top level of the JSON): the inlet line that exits through outlet_1 and has the smallest sqrt(start offset^2 + end offset^2) to the nozzle axes (offsets in `hero_offsets_m`). It is the line the molecule follows.
- Density: the CFD is incompressible at the cold density, so `to_json.py` multiplies the speed by rho_cold / rho(T) with T from the 1D model (`vessel_profile` of `out/loop1d.json`: cold in the inlet nozzle, downcomer, lower plenum and bypass, chopped-cosine heating in the fuel zone, `t_hot` after the core), then integrates `time_s`. `temp_c` holds the temperature used at each point.
- `outlet_1_segment_stats` (JSON): median length and time per segment of the lines that exit through outlet_1; `model1d` uses these lengths.

## Results (fine mesh, see out/cfd/summary.md after a run)
- 2.80 M cells (snappyHexMesh, 0.03 m in the downcomer, 0.06 m in the plena), 24 ranks. Meshing 5 min, **1500 iterations** in 88 min (about 3.5 s per iteration; `end_iterations_fine` is 1500, the run on disk was stopped at 1500 and the fields at time 1500 are the ones used). Coarse check mesh: 0.67 M cells, 1500 iterations in 15 min (`bash cfd/run.sh coarse`).
- Total pressure drop 346 kPa (reference dp_vessel 336 kPa), mass balance 0.01 %, 100 % of inlet seeds and 100 % of core seeds reach an outlet, residence time inlet to outlet (density corrected) median 3.82 s, min 2.47 s, max 13.8 s; the 21 lines that exit through outlet_1: median 3.28 s.

## Known limits
- Residuals do not reach the controls: U residuals stalled at about 2e-2 (3e-3 on p) at iteration 1500. The lower plenum is unsteady (impinging jets and swirl, no lower internals modelled), so the steady solver keeps oscillating there. Flows, pressure drop and the large-scale pattern are stable; the path of a single line in the lower plenum (and where it enters the core) is not converged, medians over many lines are much less sensitive.
- The lower plenum shows a net swirl because the loop 1 inlet nozzle (-32 deg) is close to the outlet nozzle tube on one side (estimated azimuths).
- No plates, no flow skirt, no guide tubes, no neutron pads, no upper head flow; the barrel thickness and the outlet tube wall are meshed as solids; wall functions without layers; no energy equation.
- No energy equation: temperatures and the density correction of the speeds come from the 1D model.
- Inlet area in the mesh is 0.2 % below the exact circle (STL facets), so the inlet flow is 5.694 m3/s per loop instead of 5.70.
