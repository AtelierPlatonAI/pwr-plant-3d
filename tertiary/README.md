# tertiary: circulating water and cooling tower (1D)

Run: `secondary/.venv/bin/python tertiary/run.py` (writes `out/tertiary1d.json`; it first runs the secondary model for the condenser duty).
Lengths come from `out/paths_turbine.json` / `paths_site.json` when they exist (`length_source`), otherwise from `tertiary/params.json` and the coordinates of
`data/plant.json` (pipe lengths = routing factor x distance). `tower_air` and `plume` (cfd_tower) use params estimates.

## Physics
- Condenser: 3 shells in series (multipressure), circulating water through the tubes of the shells one after the other, duty of each shell from the secondary model
  (its own LP exhaust, 772 to 780 MW). Water temperatures from the duties (`secondary.model.cw_profile`, the same profile that sets the shell pressures there),
  per shell e-NTU with the implied NTU (tube temperature exponential), compared with an overall U computed from Dittus-Boelter inside, Kern film condensation outside,
  stainless wall, cleanliness 0.85 (implied U is 1.3 to 1.6 times the computed one: the table data are tight, the check band is 0.5 to 2).
  Tube velocity 3.7 m/s (19932 tubes per shell, flow 33.44 m3/s), 3.8 s per tube. m3_start is halfway along the tube of shell 2.
- Pipes: 2 pipes of 3.02 m, 2.3 m/s. Pressures from hydrostatics and friction around the loop; the pump head closes the loop (about 49 m, mostly the 3 tube passes).
- Tower: Merkel with Lewis factor 1, counterflow integration from the cold water outlet up (state T_w, air enthalpy, humidity ratio), at the film ambient
  (15 C, 70 %). Supply characteristic Me = (1.0 per m x 1.5 m + 0.12 spray + 0.25 rain) (L/G)^-0.6 (estimates); L/G is the root of demand = supply.
  Zones (rain, fill, spray) share the integral in proportion to their characteristics, which gives the water temperature at each zone boundary.
- Water side times: riser and distribution from velocities, spray drop (3 mm) and rain drop (5 mm) by drag ODE, fill by a Nusselt film on vertical sheets (2 cm pitch),
  basin by volume / flow (mean residence, well mixed), pumps, supply pipe, boxes.
- Air: speed from the Merkel air flow, the density and the shell section `tower_radius(h)` (hyperbolic shell), 5 K/km saturated cooling, plume decay 150 m.
- Natural draft balance: buoyancy pressure over the tower height versus the fill velocity pressure gives the loss coefficient K needed (about 80, high end of the range).

## Output
`segments` (15: 9 followed, then the 6 liquid fate segments, `t_enter_s` of the liquid chain starts at the end of the fill), `molecule` (evaporation fate, t = 0 at m3_start),
`molecule_liquid` (liquid fate, same clock), `headline`, `tower`, `for_cfd` (heat duty split, vapour flow, air flow, inlet/outlet temperatures and humidity), `checks`.

## Limits
- Fill, spray and rain characteristics are estimates: the air flow (18600 m3/s) is only 0.57 of the hot summer design flow, as expected at 15 C.
- The evaporation fraction at the film ambient is 2.18 % (design value of plant.json 2.47 %, hot summer from the Callaway Unit 2 COLA).
- The Le = 1 Merkel path leaves the air 6 % supersaturated (mist), as in real plumes.
- The `quality` column of the molecule is 0 in water and 1 in the air (vapour); humidity ratio is in `tower.air` and `for_cfd`.
