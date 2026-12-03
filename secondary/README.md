# secondary and fuel: 1D models

Run (venv: `python3 -m venv secondary/.venv && secondary/.venv/bin/pip install iapws numpy scipy`):

    secondary/.venv/bin/python fuel/run.py        # out/fuel1d.json
    secondary/.venv/bin/python secondary/run.py   # out/secondary1d.json
    secondary/.venv/bin/python tertiary/run.py    # out/tertiary1d.json (reruns the secondary model for the condenser duty)

Re-run after `data/plant.json` or `out/paths_<module>.json` change: every segment length is the arclength of the matching segment of
`out/paths_nuclear.json` / `paths_turbine.json` when it exists (`length_source: paths_<module>`), otherwise the estimate of
`secondary/params.json` (`length_source: params`). Turbine segment times always come from the stage table; if a 3D path length differs,
`v_mean_ms` = 3D length / model transit time. All values read from `data/plant.json` at run time (heater, stage and shell counts included).

## Secondary physics
- Water and steam: IAPWS-IF97. Heat from the primary: core power (geometry.json) + 4 pump heats (flow x head x rho x g / 0.85) - 3 MW losses.
- Steam flow from the SG energy balance (steam at 1 - carryover, feedwater at `feedwater_temperature`, blowdown 5.7 kg/s per SG to the condenser).
- SG recirculation (one SG): feedwater mixes with (CR - 1) x steam of saturated liquid, enters under the wrapper, heated along the real U-tube of
  `data/primary/loop_paths.json`: tube UA constant, saturated secondary, primary temperature exponential in the heated length, heat released per height
  from both legs. Drift flux (Zuber-Findlay C0 = 1.13, V_gj Zuber) gives void and vapour speed; riser pressure from the mixture head.
  m2_start = 30 % of the tube arclength (`paths_nuclear` point `m2_start` when present). Separators (16, swirl), dryers, dome, nozzle with flow restrictor throat.
- Turbines: stage mean line (`secondary/turbine.py`). Stage isentropic drops proportional to U^2 (equal loading), scaled to the exhaust pressure;
  Baumann moisture correction; nozzle speed from the stage drop (reaction 0.5, coefficient 0.97); axial speed by continuity on the mean annulus;
  rotor exit swirl from the Euler work; row and stage transit times. LP exhaust loss = 0.5 c_ax^2 of the last stage exit.
- Extraction taps: pressure from the heater outlet temperatures (`heater_outlet_temperatures_c`, TTD 2.8 K, 5 % line loss), not from the stage numbers of the
  USAR text; `cycle.taps` gives the stage that contains each tap (HP heaters 7/6/5 fall in stages 5/7/9 instead of 3/5/7, because equal loading puts the
  pressure drop later). Linear system for the 7 extraction flows + 2 reheater flows (first reheater from the heater 7 tap, second with live steam);
  separator drains to the highest LP heater, drains cascade to the condenser.
- Condenser: multipressure, 3 shells, one under each LP turbine, circulating water in series through the three single-pass shells (WC-USAR 10.4.1.2.1 and
  Table 10.4-1, same text in CAL-FSAR). Each LP turbine (own chain, 1/3 of the steam and of the extractions) exhausts at the pressure of its own shell; the duty of
  a shell is its LP exhaust plus a third of the heater drains and the blowdown. The shell pressure follows the water leaving the shell: with the water profile of
  `cw_profile` (flow, 26.7 C inlet of plant.json) and the NTU of each shell at the design point (`pressure_per_shell` of plant.json, design duty split equally),
  T_sat = T_in + (T_out - T_in) / (1 - exp(-NTU)), i.e. the terminal temperature difference T_sat - T_out stays 4.5 to 6.7 K. Fixed point iteration (3 passes).
  The water leaves the last (hottest) shell at 43.4 C, the steam of that shell condenses at 48.0 C; the 43.3 C of `lp_exhaust` is the middle (followed) shell, whose
  water leaves at 37.8 C. Checks: terminal difference at least 2 K in every shell, pressures within 5 % of CAL-FSAR Table 10.4-1 (2.06/2.56/3.22 in Hga at 80 F).
  Stage table, transit times and 3D path use the chain of the followed shell (2); extraction steam enthalpy is the mean of the three LP chains.
- Return path: residence times from estimated volumes (hotwell 200 m3 x 0.5, heater tube volumes, headers) over the flow; the sum reproduces the 700 t inventory.

## Output (`secondary1d.json`)
`segments` (19, spec order), `molecule` (t = 0 at m2_start, non uniform samples, dense in turbine rows), `headline`, `cycle` (state points, flows,
powers, heaters, taps, MSR), `stages` (HP then LP: pressures, temperatures, quality, mean radius, blade height, axial length, absolute speed, axial speed,
swirl angle, transit time, path length), `sg` (profiles along the bundle and key numbers), `checks`.

## Limits and choices
- Many values are estimates (see `secondary/params.json`, each with `st` and `src`). The condenser steam flow of the table (1000 kg/s) is 9 % under the model
  (1089 kg/s) while the duty matches (2327 vs 2306 MW).
- At the table pressure of 6.69 MPa the implied SG overall U is 8400 W/m2K (real SGs about 5500): the table pressure and temperatures leave only 8 K of cold side approach.
- The followed molecule leaves the SG at its first pass (evaporates at m2_start); the SG mean residence of water (inventory / flow, 93 s) is in the headline
  (`secondary_loop_time_mean_s`).
- Feed pumps are assumed motor driven; no deaerator; no gland steam; LP stage 13 moisture removal not modelled.

## Fuel (`fuel/run.py`)
Beginning of life, chopped cosine (extrapolation 0.3 m), 97.4 % of the power in the fuel, hot rod F_dH 1.55. UO2: Fink 2000 conductivity with 5 % porosity;
helium gap: MATPRO conductivity, hot gap from expansion minus 30 % relocation; Zircaloy MATPRO; Dittus-Boelter on the unit cell hydraulic diameter at the primary
1D velocity and temperature, wall capped by Jens-Lottes boiling. Fission numbers: power / 200 MeV, energy split of Lamarsh (207 MeV, 200 deposited), fragment range 10 um,
plutonium about a third of the fissions at end of cycle. Flat radial power (no rim effect), no burnup.
