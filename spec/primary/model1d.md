# Worker task: 1D thermal-hydraulic model of loop 1

Read `spec/contracts.md` first. Work only in `model1d/` (+ outputs in `out/`).

## Goal
A small Python model that turns the plant data into the timeline of one water molecule going once around loop 1, with temperatures and the N-16 decay. It feeds the animation (where the molecule is at each instant) and the post (numbers).

## What to compute
For each segment of `spec/contracts.md`, in flow order starting at the pump discharge:
- path length along the representative streamline/centerline (m), flow area (m2), volume (m3)
- density in/out (IAPWS-IF97 at `thermal_hydraulics.pressure`; use the `iapws` or `CoolProp` package in `model1d/.venv`)
- mean velocity in/out (m/s) from the loop mass flow `thermal_hydraulics.mass_flow_loop`
- temperature in/out (degC): cold everywhere from the SG outlet to the core inlet; core heating with a chopped-cosine axial power shape; bypass (`core_bypass_fraction`) does not cross the core, so the core outlet is hotter than the vessel outlet and mixes back in the upper plenum to `t_hot`; SG tubes cool linearly in enthalpy from `t_hot` to `t_cold`.
- transit time (s), time of entry and exit.

Geometry you will need that is not in `geometry.json` (core flow area: rods and thimbles per assembly, rod OD; SG plenum volumes; pump internal volume; lengths inside the vessel): take it from the PDFs listed in `geometry.json` → `sources` (or a clearly flagged estimate) and store it in `model1d/params.json` with `{v, st, src}`. Lengths inside the vessel are estimates now; they will be replaced by the CFD streamline lengths later, so read them from params with a clear name.

Sanity checks to print and keep in the report:
- sum of segment volumes x 4 loops + vessel-only volumes vs `rcs_volume` (minus a pressurizer of about 51 m3, flagged estimate): within 15 %
- energy balance: mass_flow_total x (h_hot - h_cold) vs `core.thermal_power`: within 3 %
- loop time (expected order of magnitude: 10 to 15 s)

N-16: produced only in the core; give the fraction remaining (exp decay, `n16.half_life`) at the core exit, outlet nozzle, SG inlet, SG outlet, pump, vessel inlet.

## Output contract: `out/loop1d.json`
```json
{
  "loop_time_s": 12.3,
  "mass_flow_loop_kg_s": 4242.5,
  "segments": [
    {"name": "pump", "label_fr": "pompe primaire", "length_m": 0, "area_m2": 0, "volume_m3": 0,
     "rho_in": 0, "rho_out": 0, "u_in_ms": 0, "u_out_ms": 0, "t_in_c": 0, "t_out_c": 0,
     "transit_s": 0, "t_enter_s": 0, "t_exit_s": 0}
  ],
  "molecule": {"dt_s": 0.02, "samples": [[0.0, 0, 0.0, 291.0]]},
  "n16": {"half_life_s": 7.13, "fraction_remaining": {"core_exit": 1.0, "sg_inlet": 0.0}}
}
```
`molecule.samples` rows are `[t_s, segment_index, s_frac (0..1 along the segment), temp_c]` every `dt_s`. Inside the core, `s_frac` must follow the real velocity profile (the molecule speeds up as water expands), not a uniform speed.

## Deliverables
- `model1d/loop1d.py` (runs with `model1d/.venv/bin/python model1d/loop1d.py`, writes `out/loop1d.json`, prints a table)
- `model1d/params.json`
- `model1d/README.md`: how to run, the table of results, the sanity checks, every estimate listed.
- Commit on your branch. Code identifiers and comments in English.
