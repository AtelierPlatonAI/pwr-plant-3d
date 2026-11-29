# Worker task: site and cooling tower in Blender (tower, plume, circulating water, ground, switchyard, sky)

Read `spec/plant.md` first (contract), then `data/palette.json → plant`, `blender/plant/common.py`, `pwr/geom.py` (`tower_radius`)
and `blender/lib3d.py` (helpers; do not edit).

## Deliverables
- `blender/plant/site.py` (+ `blender/plant/params_site.json`): `build(mats)` adds the site; `setup_world_exterior(sc)` sets the
  blue-hour world of the palette (`plant.sky`, `plant.sun`: sky gradient, a sun lamp just below or at the horizon giving a warm rim
  light, soft ambient) and is used by the video for the exterior shots. Standalone run writes `out/paths_site.json` and renders stills.
- For the stills only, simple placeholder masses of the reactor building (cylinder and dome of `plant.json → containment`) and the
  turbine hall (box) so you can judge the composition; they are NOT part of `build()`.

## What to build
1. Cooling tower (`plant.json → cooling_tower`, Callaway): the hyperbolic shell from `tower_radius(h)` with its thickness tapering from
   base to top, the ring of diagonal column pairs (instanced), the basin wall and the water surface, a top ring beam, red aviation lights.
   Inside: hot water riser and distribution headers, spray nozzles grid, drift eliminators, counterflow film fill (corrugated sheets in
   blocks, instanced), rain zone. Exterior in `site_exterior_kept`; the sector facing the south cameras in `site_exterior_removable`.
   Concrete `concrete_tower`, the brightest large surface of the exterior shots, subtle vertical streaks.
2. Detail insert `m3_evaporation` (`site_detail`): real-size fill sheets (corrugated, a few cm apart) around the point, a falling water
   film on them, a few droplets; the point `m3_evaporation` on the film surface, on a sheet visible from the camera.
3. Plume: a volume that reads as a real cooling tower plume (dense white at the exit, billowing, thinning and bending downwind toward
   `ambient.wind_toward_deg`). Driven by `out/cfd_tower/plume_points.json` when it exists (points with liquid water content → volume
   density, for example Geometry Nodes Points to Volume with a noise for billows), else by a parametric placeholder of the same shape.
   Must render in Eevee and Cycles; animatable drift (the video moves a noise offset).
4. Circulating water: pumphouse near the tower basin, buried pipes from `site.connections.cw_return_exit` to the tower riser and from
   the basin through the pumps to `cw_supply_entry`, depth `site.cw_pipe_depth_below_grade`, with a ground strip above them in
   `site_exterior_removable` so the reveal can show them in their trench.
5. Ground and site: large ground (subtle relief far away, gravel and grass zones, never flat CG), roads with markings, parking,
   perimeter fence with a gate on the road south of the site (the passer-by view), main transformers next to the turbine hall
   (+y side), switchyard (`site.switchyard_center_xy`) with transmission pylons and lines leaving the site, a few lights.

## Paths (`out/paths_site.json`)
M3: `cw_return_pipe` (from `cw_return_exit`), `tower_riser`, `tower_distribution`, `tower_spray` (through one nozzle, drop flight),
`tower_fill` (down one sheet film, ends at `m3_evaporation`); liquid fate: `tower_rain`, `tower_basin`, `cw_pumps`, `cw_supply_pipe`
(ends at `cw_supply_entry`). Points `m3_evaporation`, `tower_exit_center`, `cw_return_exit`, `cw_supply_entry`. Consecutive segments
share their end points.

## Stills (`--still NAME`, look at them yourself, zoom x3)
`street` (from the road south of the site, eye height 1.7 m, whole plant with the placeholders, tower and plume, blue hour),
`aerial` (overview from the south, azimuth about -80 deg), `tower_cut` (tower open, fill, sprays, basin), `fill_detail`
(field of view about 20 cm), `plume` (tower top and plume).

## Constraints
- Ownership: `blender/plant/site.py`, `blender/plant/params_site.json`. Nothing else.
- Values from `PL` / `tower_radius` at run time (they change while you work); your own values in `params_site.json`.
- Performance and look: `spec/plant.md`. The tower is huge (about 170 m): instance columns, sheets and nozzles; full detail only in
  the inserts.

## Acceptance
`blender ... -P blender/plant/site.py -- --no-render` writes a valid `out/paths_site.json` (contiguous segments, connection points equal
to plant.json); the 5 stills exist and you looked at them. Commit on your branch (no Claude trailer).

## Report (French, under 300 words)
What is built, stills paths, triangle count and build time, estimated shapes, known defects.
