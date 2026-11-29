# model1d: 1D model of loop 1

Run: `python3 -m venv model1d/.venv && model1d/.venv/bin/pip install iapws numpy`, then
`model1d/.venv/bin/python model1d/loop1d.py` (writes `out/loop1d.json`, prints the table and the checks).
Order of the whole chain: `blender/build_loop.py --no-render` (writes `out/loop_paths.json`), `bash cfd/run.sh` (or `FROM=track`, writes
`out/cfd/streamlines.json`; it needs only the key `vessel_profile` of `out/loop1d.json`, added by `loop1d.py --profile-only`), then `loop1d.py`.

Water properties: IAPWS-IF97 (`iapws`) at 15.51 MPa. Vessel segments (downcomer, lower plenum, core, upper plenum)
use the full vessel flow area and total flow; nozzles and loop piping use the loop flow.
Core: chopped cosine axial power over the active height, enthalpy rise integrated analytically. Bypass (6.5 %) is assumed to stay at
t_cold and mixes back in the upper plenum. The heat used in the core is the one that brings the mixed outlet exactly to `t_hot`
(3548 MW, 0.5 % under 3565 MW).

## Where the lengths come from

- Vessel segments (inlet nozzle, downcomer, lower plenum, core, upper plenum, outlet nozzle): median path length of the CFD lines of
  `out/cfd/streamlines.json` that start on the loop 1 inlet nozzle and exit through outlet_1 (21 of 80 lines; key `outlet_1_segment_stats`).
  Boundaries are the CFD ones (`cfd/to_json.py` `segment_of`): the inlet nozzle runs from the nozzle end plane (r = 2.97 m) to the vessel inner radius,
  the outlet nozzle starts at the barrel inner radius (1.88 m, so it includes the crossing of the barrel and downcomer), the core is the path between the
  lower core plate and the upper core plate (heat is released only over the active height inside it), the lower plenum is everything below the plates
  inside the vessel, the upper plenum is above the upper core plate inside the barrel.
- Pump: arc length of the `pump` centerline of `out/loop_paths.json` (3.81 m).
- Hot leg, crossover leg, cold leg: polylines of `geometry.json` with the bend rule of `blender/lib3d.py` `fillet_polyline` (tangent length limited to
  0.999 x the free straight part: a whole end segment, half of an inner one). They match `out/loop_paths.json` to 0.01 m (hot leg 7.07 m).
- SG tubes: `mean_tube_length_above_tubesheet` (16.54 m) + 2 x `tubesheet_thickness` (0.534 m) = 17.61 m. The primary volume (27.2 m3) is only a cross-check.
- Vessel flow areas: downcomer = full annulus; core = 5.03 m2 (see below); lower plenum and upper plenum areas are volume / length (water fraction 0.65 of the
  geometric volume below the plates, 0.6 of the barrel section above), so their transit time does not depend on the length, only on these two estimated fractions.

## Results

| segment | L (m) | A (m2) | V (m3) | u in/out (m/s) | T in/out (C) | transit (s) | t enter to exit (s) |
|---|---|---|---|---|---|---|---|
| pump | 3.81 | 0.918 | 3.50 | 6.21 / 6.21 | 291.0 / 291.0 | 0.61 | 0.00 to 0.61 |
| cold_leg | 5.33 | 0.383 | 2.04 | 14.87 / 14.87 | 291.0 / 291.0 | 0.36 | 0.61 to 0.97 |
| inlet_nozzle | 0.75 | 0.383 | 0.29 | 14.87 / 14.87 | 291.0 / 291.0 | 0.05 | 0.97 to 1.02 |
| downcomer | 7.05 | 3.380 | 23.82 | 6.75 / 6.75 | 291.0 / 291.0 | 1.04 | 1.02 to 2.07 |
| lower_plenum | 4.85 | 3.702 | 17.95 | 6.16 / 6.16 | 291.0 / 291.0 | 0.79 | 2.07 to 2.85 |
| core | 3.90 | 5.029 | 19.61 | 4.24 / 4.83 | 291.0 / 329.4 | 0.86 | 2.85 to 3.72 |
| upper_plenum | 2.20 | 6.659 | 14.65 | 3.65 / 3.86 | 329.4 / 327.2 | 0.59 | 3.72 to 4.30 |
| outlet_nozzle | 1.09 | 0.426 | 0.46 | 15.08 / 15.08 | 327.2 / 327.2 | 0.07 | 4.30 to 4.38 |
| hot_leg | 7.07 | 0.426 | 3.01 | 15.08 / 15.08 | 327.2 / 327.2 | 0.47 | 4.38 to 4.85 |
| sg_inlet_plenum | 1.60 | 2.665 | 4.25 | 2.41 / 2.41 | 327.2 / 327.2 | 0.66 | 4.85 to 5.51 |
| sg_tubes | 17.61 | 1.053 | 18.55 | 6.10 / 5.41 | 327.2 / 291.0 | 3.08 | 5.51 to 8.59 |
| sg_outlet_plenum | 1.60 | 2.665 | 4.25 | 2.14 / 2.14 | 291.0 / 291.0 | 0.75 | 8.59 to 9.33 |
| crossover_leg | 8.61 | 0.487 | 4.19 | 11.71 / 11.71 | 291.0 / 291.0 | 0.74 | 9.33 to 10.07 |

Loop time 10.07 s. N-16 fraction remaining (reference 1.0 at core exit, decay only, half-life 7.13 s):
outlet nozzle 0.94, SG inlet (end of hot leg) 0.90, SG outlet 0.58, pump 0.51, vessel inlet 0.49.

## Checks

1. Volume: 4 x loop segments + table vessel water volume (104.8 m3) = 267.0 m3 vs 292.6 m3 (RCS 343.6 minus
   pressurizer 51): -8.7 %, PASS. The path-only variant (vessel segments only, 76.0 m3) gives -18.6 %: the molecule
   path does not cross the core bypass, the upper head dome and the gaps, so the table vessel volume is the fair
   comparison. Nozzles are counted in the loop part (about 2.5 m3 possibly double counted). Piping model (cold, hot,
   crossover x4) is 37.0 m3 vs 34.7 m3 in the table (crossover leg points are estimates).
2. Energy: m_total x (h_hot - h_cold) = 3548 MW vs 3565 MW: -0.48 %, PASS.
3. Loop time 10.07 s: PASS (low end of 10 to 15 s).
4. Vessel time (inlet nozzle to outlet nozzle): model 3.40 s vs CFD median 3.28 s (21 outlet_1 lines, density corrected): +3.7 %, PASS.
   The total agrees but not segment by segment (model / CFD, s): downcomer 1.04 / 0.70, lower plenum 0.79 / 0.57, core 0.86 / 0.84, upper plenum 0.59 / 0.91.
   The 1D uses a mean speed over the full flow area, the CFD lines cross the jet regions faster in the downcomer and lower plenum and slower in the upper plenum:
   the errors compensate. Use the 1D segment times for the timeline of the whole loop and the CFD line (`hero_index`) for the motion inside the vessel.
5. Pipe lengths vs `out/loop_paths.json`: hot leg 7.074 / 7.074 m, crossover 8.613 / 8.612 m, cold leg 5.330 / 5.330 m: PASS.
   SG primary volume (2 water boxes + tubes) 27.1 m3 vs 27.2 m3 in the table (information).

## Estimates (all in `params.json`)

- Core flow area 5.03 m2: 264 rods + 25 thimbles per assembly (BEAVRS), gross cell = assembly pitch squared, grids not subtracted. It is an estimated value:
  no core flow area could be found in the public documents of `plans-publics/pwr` (checked IP2 FSAR ch. 4, Wolf Creek and STP USAR ch. 5, NRC WTSM 3.1 and 3.2,
  NUREG-1922). The "5.3 m2" quoted in an earlier version of this file had no source and is dropped. The CFD core porosity is derived from the same area
  (5.03 / 8.92 m2 equivalent core section = 0.564).
- Chopped cosine extrapolation length 0.3 m each side; bypass water stays at t_cold until mixing.
- Lower plenum water fraction 0.65, upper plenum fill factor 0.6 (they set the transit time of these two segments).
- Pump: internal volume 3.5 m3 (no public figure), path length from the 3D model.
- SG water boxes: half hemisphere of the channel head radius, path length = radius.
- N-16 is referenced to the core exit; recirculation of earlier laps is ignored.
- `sampling.dt_s` (0.02 s) and the pressurizer volume (51 m3) are design choices, not plant data.
