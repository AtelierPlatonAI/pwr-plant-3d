# cfd_tower: 3D CFD of the natural draft cooling tower and its plume

One command: `bash cfd_tower/run.sh fine` (or `coarse` for a 0.5 M cell check, 6 min). Needs Docker (`opencfd/openfoam-default:2512`) and system `python3` (numpy, scipy, PIL). Outputs in `out/cfd_tower/`: `streamlines.json`, `plume_points.json`, `summary.md`, `slice_*.png`.
`FROM=geometry|mesh|fields|solve|post|track` resumes from a stage (`FROM=track` = Python post-processing only, no Docker, about 1 minute). `NP` sets the MPI ranks (default 24). `STOP=geometry|mesh|fields` stops early. Everything geometric is read from `data/plant.json` through `pwr/geom.py` (`tower_radius(h)`), so a change of dimensions is one rerun.

## Files
- `params.json`: values that are not in plant.json (`{v, st, src}`): loss coefficients, source shares, wind exponent, lapse rate, mesh levels, seeds.
- `common.py`: parameters, tower geometry, local <-> site frame, ambient atmosphere, moist air.
- `make_case.py`: `geometry` (STL of the shell, blockMesh / snappyHexMesh / createBaffles dictionaries, numerics, thermo), `zones` (cell zones from the cell centres), `fields` (fvOptions with the loss coefficients, `constant/towerProperties` with the sources, boundary conditions, initial atmosphere through `setExprFields`).
- `solver/towerFoam/`: custom steady solver, copy of `buoyantSimpleFoam` with moist air (see below). Compiled by `run.sh` into `bin/` (git-ignored).
- `post.py`, `fields_io.py`: streamlines, plume points, summary, PNG.
- `case/`: generated OpenFOAM case (git-ignored).

## Frame
Local frame of the CFD: x' downwind (toward `ambient.wind_toward_deg`, azimuth measured from site +x toward +y), y' crosswind, z above grade, origin on the tower axis. Outputs are rotated and translated to the site frame of `spec/plant.md` (z = `site.grade_z` + height).

## Physics
- Steady RANS, k-omega SST, compressible (density from the moist ideal gas law), SIMPLE. Domain x' from -200 to 1000 m, y' +-400 m, z 0 to 608 m. Inlet: power-law wind (`wind_exponent` 0.16) and a standard atmosphere (lapse 6.5 K/km, constant mixing ratio from the ambient relative humidity at ground, hydrostatic pressure). Outlet: fixed hydrostatic pressure; sides and top: slip walls (a rigid lid at 608 m, the plume rises close to it); ground: rough wall (z0 = 0.1 m).
- Tower shell: zero thickness wall (snappyHexMesh baffle from `tower_radius(h)`, thickness ignored), air inlet ring under the shell open (columns ignored), basin = ground.
- Zones (cell zones inside the shell): rain (grade to fill bottom), fill, spray, drift eliminators. Each is a Darcy-Forchheimer porous zone with `dp = K rho v^2 / 2` on the vertical superficial speed (K in params.json: rain 4, fill 12, spray 1.5, eliminators 3.5, typical of Kroger-type correlations for a 1.5 m film fill under water load). The coefficient per metre is K divided by the resolved zone thickness (octree layers, the limits of the zones are snapped to the cell layers of the ring refinement). Lateral resistance: 5x vertical in fill and eliminators, 0.03x in the rain zone.
- Heat duty: `condenser.duty_w` (or `out/tertiary1d.json -> for_cfd` when it has `latent_w` and `sensible_w`), 75 % latent (vapour source = latent / 2.45 MJ/kg) and 25 % sensible. Shares per zone: rain 12 %, fill 80 %, spray 8 %. Within a zone the source is distributed in proportion to the local upward air mass flux (every air parcel crossing the zone gains the same enthalpy and water); a uniform power per volume overheated the dead cells along the shell (500 K). The sources ramp up over 300 iterations.
- Moist air, `towerFoam`: transported variables are the moist enthalpy `Hm` (conserved by condensation) and the total water `qt`. A local saturation adjustment (Newton, Sonntag saturation) gives T, vapour `qv` and liquid `ql` in every cell, so latent heat release of the condensation is included. Density `rho = p / (Rd T (1 + 0.608 qv - ql))`: vapour buoyancy (virtual temperature) and liquid load are in the momentum equation. Moist enthalpy and water diffuse with the same turbulent diffusivity.
- Not modelled: the water vapour mass added by the fill in the continuity equation (about 3 % of the tower air flow, air mass is conserved), droplet fall-out and drift, wind effects on the fill, the heat exchange as a Merkel model (the duty is imposed), unsteady plume dispersion, solar heating.

## Streamlines and plume
`post.py` tracks lines in Python (RK2, 0.5 m steps in the tower, 2 m outside) on the cell-centre velocity, like `cfd/track.py`. 72 seeds on a polar grid (6 rings x 12) just above the top of the fill, plus the hero line at `m3_evaporation` (`out/paths_site.json`) or, if the file is absent, at 0.6 x fill radius toward -80 deg azimuth. Inside the tower the lines slide along the shell. `segment` is `tower_air` below the exit plane (z = tower height), `plume` above; the lines stop at 600 m from the axis or 300 s. `lwc_gkg` (liquid water) is added to the requested keys. `plume_points.json`: cells with liquid water > 0.005 g/kg, averaged on a voxel grid (`cell_m`) so that there are at most 200 k points.
