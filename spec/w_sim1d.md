# Worker task: 1D models of the secondary and tertiary circuits

Read `spec/plant.md` first, then `data/plant.json`, `data/geometry.json` (core power, primary temperatures), `model1d/loop1d.py`
(the primary 1D model: same style, IAPWS densities) and `data/primary/loop1d.json`.

## Deliverables
- `fuel/run.py` → `out/fuel1d.json` (fuel rod at mid-height of the core, see Physics); `secondary/run.py` → `out/secondary1d.json`; `tertiary/run.py` → `out/tertiary1d.json`. Run with `secondary/.venv/bin/python`
  (create the venv, `pip install iapws numpy scipy`; tertiary may use the same venv). `secondary/README.md` and `tertiary/README.md`:
  physics, assumptions, limits, how to run.
- Both scripts read `data/plant.json` at run time and must be re-run after the data worker and the 3D modules update their outputs:
  segment lengths come from `out/paths_<module>.json` (arclength of each segment) when the file exists, otherwise from your own
  estimates in `secondary/params.json` / `tertiary/params.json` (`{v, st, src}`); write in the output which source was used per segment.

## Physics (choose the simplest model that gives honest numbers, document it)
Fuel rod (where the heat comes from, opening of the film):
- Average and hot-rod linear heat rate from the core power, rod count and active height (`plant.json → fuel`, `geometry.json → core`),
  axial chopped cosine as in `model1d/loop1d.py`. Radial conduction at mid-height: UO2 pellet with a temperature dependent conductivity
  (standard correlation, cite it), helium gap conductance, Zircaloy cladding, convection to the water (Dittus-Boelter at the local
  primary temperature and velocity of `data/primary/loop1d.json`). Output the radial profile (r, T) for the average rod and the
  hot rod, pellet centerline, pellet surface, cladding inner and outer temperatures, heat flux at the cladding surface.
- Fission numbers: fissions per second in the core (power / 200 MeV), fission fragment range in UO2 (about 10 micrometres), energy
  per fission split (fragments, neutrons, gammas, betas, neutrinos), one line on plutonium (formed from U-238 during the cycle, gives
  a growing share of the fissions). Values with sources or `physics` status. Output `out/fuel1d.json`:
  `{"profile_avg": [[r_m, t_c]...], "profile_hot": [...], "points": {...}, "headline": {...}, "checks": [...]}`.
Secondary:
- Heat balance at full power with IAPWS-97: NSSS thermal power (core power of geometry.json + pump heat), SG outlet steam, HP
  expansion, moisture separation and reheat (MSR), LP expansion, condenser, extractions to the feedwater heaters, pumps, feedwater
  back at `sg_secondary.feedwater_temperature`. Outputs: gross power, efficiency, condenser duty, flows, state points.
- SG secondary side (recirculation, 1D homogeneous or drift flux): downcomer, tube bundle with the axial heat flux of the primary
  (hot side hotter), circulation ratio, quality and void fraction along the bundle, separators, dryers, steam dome, outlet nozzle
  and flow restrictor velocity.
- M2 story: the molecule evaporates at `m2_start` (height of `handoff_1`, about 30 % of the U-tube length from the hot side inlet) and
  then moves at the vapor velocity (drift flux) up the bundle, through one swirl separator, the dryers and the outlet.
- Main steam line: velocity from flow, density and pipe area.
- Turbines: stage by stage mean line (stage counts from plant.json), pressure split between stages, isentropic efficiency, absolute
  and axial velocities (nozzle exit velocity from the stage enthalpy drop, reaction about 0.5), moisture per stage, transit time
  per stage and per row. Write a `stages` table (per stage: p_in, p_out, t, quality, mean radius, blade height, axial length,
  absolute velocity, swirl angle, transit time) that the 3D turbine worker can use for blade heights and the passage path.
- MSR: moisture removed, reheat, residence time (volume / flow). Condenser shell side: steam velocity into the bundle.
- Return path (hotwell, condensate pumps, LP heaters, feed pumps, HP heaters, feedwater line, SG feedring and downcomer): residence
  times from volumes and flows (estimate the volumes, say so) → secondary loop time.
Tertiary:
- Condenser tubes: velocity, temperature rise, time in the tube from `m3_start`. Circulating water pipes (length from the site paths or
  site coordinates). Tower water side: riser, distribution, spray drop flight, film flow time through the fill, evaporation with a
  Merkel / e-NTU model at `ambient` (evaporation fraction, air mass flow needed, air outlet temperature and humidity, sensible vs latent
  split), rain zone fall time, basin residence, pumps → liquid loop time; mean number of passes before a molecule evaporates.
- Write the numbers the tower CFD needs in `tertiary1d.json → for_cfd`: fill heat duty (sensible and latent), vapor mass flow,
  expected air mass flow, inlet water temperature.

## Output format (both files)
```json
{"segments": [{"name": "...", "label_fr": "...", "length_m": 0.0, "length_source": "paths_nuclear|params",
               "t_enter_s": 0.0, "t_exit_s": 0.0, "p_in_pa": 0.0, "p_out_pa": 0.0, "t_in_c": 0.0, "t_out_c": 0.0,
               "x_in": 0.0, "x_out": 0.0, "v_mean_ms": 0.0, "followed": true}],
 "molecule": {"columns": ["t_s", "segment_index", "s_frac", "temp_c", "p_pa", "quality", "speed_ms"], "samples": [...]},
 "headline": {"...": "numbers for captions, rounded, with units in the key name"},
 "checks": [{"name": "...", "ok": true, "value": "..."}]}
```
Segment names, order and `label_fr`: exactly the M2 / M3 tables of `spec/plant.md` (followed part first, then the return with
`followed: false`). `s_frac` is the position along the segment (0..1); sample densely where things change fast (turbine stages:
sub-millisecond), coarsely in slow parts. secondary1d also holds `cycle` (state points, flows, powers) and `stages`; tertiary1d holds
`tower` and `for_cfd`.

## Constraints
- Ownership: you only create or modify files in `fuel/`, `secondary/` and `tertiary/`. Do not edit `data/`, `pwr/`, `blender/`, `cfd_tower/`.
- Code and comments in English. No matplotlib needed; plots are optional (PIL).

## Acceptance
- `secondary/.venv/bin/python fuel/run.py && secondary/.venv/bin/python secondary/run.py && secondary/.venv/bin/python tertiary/run.py` run without error and all checks pass:
  energy balance closes within 1 % (thermal in = gross + condenser + losses), gross power within 5 % of `turbine.gross_power`, condenser
  duty consistent with circulating flow x temperature rise, evaporation fraction between 1 and 2.5 %, times continuous and positive.
- Commit on your branch (no Claude trailer).

## Report (French, under 300 words)
Headline numbers (pellet centerline and cladding temperatures, fissions per second, gross power, efficiency, steam speed, turbine transit, loop times, evaporation, air flow), what is estimated, limits.
