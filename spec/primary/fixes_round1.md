# Fixes after the first review (round 1)

Work directly in /home/user/Projects/pwr-loop-3d (uncommitted working tree that already contains model1d/, cfd/, blender/). Do NOT commit. Do not edit data/ or spec/ (the integrator already changed `data/geometry.json` → steam_generator tube data, and `data/palette.json` → temperature_range_c [290, 330]).
The OpenFOAM results are already in cfd/case (fine mesh, time 1500): do NOT rerun OpenFOAM; only the Python tracking and post-processing.

## A. CFD post-processing (cfd/)
1. Seeds: seed the inlet lines on the inlet nozzle end plane (depth 0, r = `vessel.nozzle_end_radius` = 2.97 m), not 0.1 m inside (`cfd/make_case.py:422` seed_depth). Lines must start exactly where `cold_leg` ends.
2. Molecule line: in `out/cfd/streamlines.json`, add a top-level `"hero_index"`: the index of the inlet line that exits through `outlet_1` (loop 1 outlet, azimuth 0) and stays closest to the nozzle axes at both ends (report the offsets in m).
3. Density: `to_json.py:140` integrates ds/|U| with a constant density. Correct the speed by rho_cold / rho(T) where T comes from the 1D model (`out/loop1d.json`: core temperature profile vs z, `t_hot` after the core), so `time_s` and `speed` are right on the hot side. Document it in cfd/README.md and out/cfd/summary.md.
4. Residuals: keep the run, but state clearly in summary.md that U residuals stalled at about 2e-2 (unsteady lower plenum, no lower internals modeled) and what it means for the lines.
5. Porosity: derive the core porosity from the same data as model1d (core flow area / core section), in cfd/params.json with `st: derived` and the src.
6. Minor: cfd/run.sh must use `cfd/.venv` (contract), cfd/README.md must say tracking is done by track.py (not streamLine) and the real iteration count (1500). Replace the hard-coded dimensions at make_case.py:230 and make_geometry.py:80,82 by values from geometry.json or cfd/params.json (do not remesh; just make the code consistent).

Regenerate `out/cfd/streamlines.json`, `summary.md`, the PNGs (`bash cfd/run.sh` must still work from geometry to json; you may add a `post` mode that only reruns tracking and to_json).

## B. 1D model (model1d/)
1. Lengths inside the vessel: replace the estimated `lengths_in_vessel` by the median lengths per segment of the CFD lines that exit through outlet_1 (read from `out/cfd/streamlines.json`), so the 1D and CFD vessel times agree. Same segment boundaries as the CFD: say in the README which boundaries are used (outlet_nozzle starts at the barrel inner radius in the CFD; core = between the plates).
2. SG tubes: length = `steam_generator.mean_tube_length_above_tubesheet` + 2 x `tubesheet_thickness` (no more derivation from primary_volume).
3. Pump path length: take it from `out/loop_paths.json` (pump segment arc length) instead of 3.0 m; fix the src text and `dt_s` status.
4. Bends: use the same rule as Blender (`blender/lib3d.py:390`) so hot_leg and crossover lengths match `out/loop_paths.json` (hot leg about 7.07 m).
5. Fix the stale numbers in model1d/README.md (volume 40.5 → actual, "5.3 m2" core area: check against the USAR ch. 4 if available in plans-publics/pwr, otherwise flag it as estimated).
Rerun: `model1d/.venv/bin/python model1d/loop1d.py` → `out/loop1d.json`; all checks must pass or be explained.

## C. Blender (blender/)
1. Representative U-tube (molecule path, `sg_tubes` in out/loop_paths.json): the mean tube, bend radius `steam_generator.ubend_radius_mean`, straight legs from the tubesheet so its length above the tubesheet = `mean_tube_length_above_tubesheet`. The drawn bundle uses the new `bundle_height_above_tubesheet` (8.55 m) and `ubend_radius_max`, the shells use the new `cone_z0/cone_z1`.
2. Colors: no hard-coded normalisation (`build_loop.py:886`): temperature → color with `P("temperature_range_c")` and the temperatures of `G("thermal_hydraulics.t_cold/t_hot")` (or out/loop1d.json if present). `finish.py:52-53` legend labels from `P("temperature_range_c")`. Font path: use `/home/user/Projects/gas-plant-3d/assets/fonts/Inter-Medium.ttf` only as a fallback after a repo-local `assets/fonts/Inter-Medium.ttf` (copy the font file into the repo, it is OFL).
3. Pump path (`build_loop.py:599-605`): from `pump.casing_center_z` / `pump.suction_z`, no hard-coded z.
4. Re-render the 3 stills (2160x2700 → finish.py → 1080x1350) into out/stills/ and look at them yourself (Read the PNGs, zoom on the SG): no regression.

## Report (under 400 words, French)
Per item: done / not done and why, with the new numbers (1D vessel time vs CFD median, loop time, hero line offsets, U-tube length). No commit.
