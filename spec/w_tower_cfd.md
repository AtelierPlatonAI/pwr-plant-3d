# Worker task: 3D CFD of the natural draft cooling tower and its plume (OpenFOAM)

Read `spec/plant.md` first, then `data/plant.json` (`cooling_tower`, `ambient`, `site`), `pwr/geom.py` (`tower_radius(h)`: the shell
shape, shared with the 3D model) and the vessel case in `cfd/` (same Docker conventions; `cfd/track.py` is the custom streamline tracker
we wrote because OpenFOAM's streamLine loses lines at walls).

## Deliverables (all in `cfd_tower/`, outputs in `out/cfd_tower/`)
- Scripts: geometry and mesh, case setup, run, tracking, export; `cfd_tower/run.sh` runs everything (`FROM=track` reruns the post only),
  `cfd_tower/params.json` (`{v, st, src}`), `cfd_tower/README.md` (physics, choices, limits).
- `out/cfd_tower/streamlines.json`: air streamlines seeded on a polar grid at the top of the fill inside the tower (at least 40 lines,
  plus one seeded exactly at the point `m3_evaporation` if `out/paths_site.json` exists, else at 0.6 x the fill radius on the side facing
  -80 deg azimuth). Each line: `{"seed": [x,y,z], "points": [[x,y,z]...], "time_s": [...], "temp_c": [...], "q_kgkg": [...], "rh": [...],
  "segment": ["tower_air" | "plume", ...]}` in the site frame of `spec/plant.md` (z = `site.grade_z` + height). Split: `tower_air`
  below the exit plane, `plume` after. Stop at 600 m from the tower or 300 s.
- `out/cfd_tower/plume_points.json`: `{"cell_m": h, "points": [[x, y, z, lwc_g_per_kg], ...]}` for the cells with visible plume
  (liquid water = q - q_sat(T, p) > 0), at most 200 k points (decimate far cells). The 3D worker turns it into a volume.
- `out/cfd_tower/summary.md`: air mass flow, exit velocity, draft, temperatures and humidity at the fill exit and the tower exit,
  plume length, comparison with `out/tertiary1d.json → for_cfd` if present and with typical values (exit velocity 3 to 5 m/s),
  residuals, mesh, run time, limits. PNG slices (vertical plane through the tower axis along the wind: velocity, temperature, visible
  plume), made with PIL or a local `.venv` matplotlib.

## Physics (keep it simple and honest)
- Air side only, steady RANS (buoyantSimpleFoam, or buoyantPimpleFoam to a steady state), k-omega SST or k-epsilon, perfect gas.
- Fill and spray/rain zones: porous zone with a pressure loss (film fill + drift eliminators + rain drag, typical loss coefficients,
  document them) and volumetric sources of heat and water vapor. Heat duty: `for_cfd` of `out/tertiary1d.json` if present, else
  NSSS thermal power - gross power from `data/plant.json` / `geometry.json`, split about 75 % latent / 25 % sensible (document).
- Humidity: specific humidity as a transported scalar with the fill source (function object or fvModels). Moist air buoyancy: if the
  solver cannot couple humidity to density, carry it through a virtual temperature and say so.
- Ambient: `ambient.*` (dry bulb, humidity, wind with a power-law profile toward `wind_toward_deg`), neutral or standard lapse rate.
- Domain about 1.2 km downwind x 0.8 km x 0.6 km high, tower shell as a thin wall from `tower_radius(h)`, open air inlet ring under the
  shell (columns ignored or as a porous ring, say so), basin as the floor inside. 2 to 4 M cells, refined in the tower and the plume.
- Run budget: a coarse debug run first, then the final run, at most about 2 h on 24 cores (28 on the machine; leave some for others).

## Constraints
- Ownership: you only create or modify files in `cfd_tower/` (and `out/cfd_tower/`). Case data stays git-ignored (`.gitignore` covers
  `cfd_tower/case/...`; commit only scripts, params, README, small results).
- Docker: always `--user $(id -u):$(id -g)` and `cd /work`. Every wait loop checks that the solver process is still alive.

## Acceptance
- `bash cfd_tower/run.sh` reproduces the outputs; mass balance within 1 %; at least 90 % of the lines leave the tower through the top;
  exit velocity and air flow plausible (state the comparison); the visible plume exists and drifts with the wind.
- Look at your PNG slices yourself before reporting. Commit on your branch (no Claude trailer).

## Report (French, under 300 words)
Mesh, solver, run time, key numbers (air flow, exit velocity, draft, exit temperature and humidity, plume length), checks, limits.
