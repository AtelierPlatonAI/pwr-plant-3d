# Film v2: readable camera, water vs heat, visible 1D and 3D physics

Thomas's review of v1 (2026-12-02). Read `spec/story_plant.md` first: everything there still holds (format, molecules.json, texts in
English, HUD, honesty rules) EXCEPT what this file changes. Where they disagree, this file wins.

## What Thomas said about v1
- Liked: the opening (street view, aerial, reveal) and the fuel part. Up to the secondary circuit it is "about OK".
- After that: camera far too fast, shots too close, "on ne comprend plus grand chose". The camera crosses walls ("not 5 walls in
  2 seconds"). Too many close views inside tubes.
- One does not understand that the dot is a WATER molecule, nor why it is alone.
- Wants: a wide shot at each change of circuit to know where we are; water and heat shown differently, with the passage from one to
  the other; see what is simulated in 3D and that the 1D and 3D models are physical: pauses where the mesh draws itself, beautiful
  results appear, then fade away when the molecule moves on. Mostly for 3D (vessel, tower), 1D at 1 or 2 places.
- The current design (palette, typography, HUD, looks) is good: keep it.

## Duration
About 140 s (30 fps, 4200 frames). Same format and outputs as v1.

## Visual language (new)
1. WATER = a water molecule, drawn as a small ball-and-stick H2O: one oxygen sphere (CPK red, slightly desaturated to fit the palette),
   two hydrogen spheres (warm white, radius 0.6 of the O), H-O-H angle 104.5 deg, short bonds. Symbolic size (about 4 to 6 % of the pipe
   diameter), constant world size per scene so it reads as a molecule (target 2.5 to 4 % of the frame height in follows, so the H2O
   shape is legible). Its temperature shows as a soft halo and the short comet trail (existing temperature palette). It tumbles slowly.
2. The hero is NEVER alone: a crowd of the same molecules, dimmer (about 35 % luminance), smaller (0.8), no trail, flows around it at
   the local 1D speed, only inside the visible cut-away volume (instancing, a few hundred to 2 000 at most). Liquid = dense crowd;
   steam = sparse crowd (spacing x3), faster. The hero keeps a thin ring the first 2 s of each follow.
3. First appearance of each hero: caption "Follow this water molecule" (m1), "Another water molecule, on the other side" (m2),
   "A third one, in the cooling water" (m3), with a 1 s ring highlight in the crowd.
4. HEAT = no matter, a flow of energy: thin glowing wavefronts (short arcs or chevrons, palette `heat_relay` orange-red, additive glow)
   moving in the direction of the heat flux, through solids and across walls: pellet → cladding → water; primary water → SG tube wall
   → secondary water; steam → condenser tube wall → cooling water; warm water film → air in the tower (evaporation). They never look like
   molecules (no spheres). At each relay: waves leave the hero's side, cross the wall, enter the other side; the old hero's halo cools,
   the new hero's halo warms.

## Showing the physics
5. 3D CFD moments (2 pauses, about 6 to 8 s each, camera slow drift on a cut-away):
   - Vessel (start of m1, after "Follow this water molecule" or just before): cut-away of the vessel; the CFD mesh of a slice through the
     axis draws itself progressively (sweep from bottom to top with a slightly brighter leading edge, thin lines, cool grey-blue); then the
     computed field fades in on the slice (velocity magnitude, sequential palette that fits the film); then animated streamlines from
     `data/primary/streamlines.json` flow (thin glowing lines, dashes moving at the real time_s scaled); label
     "3D simulation · OpenFOAM · {cells} cells"; then mesh, field and streamlines fade to opacity 0 (no residue) as the molecule moves on.
   - Tower (m3, the main 3D showcase): same choreography on a slice through the tower axis and the plume region: mesh, temperature or
     velocity field, air streamlines from `out/cfd_tower/streamlines.json` rising, plume; label
     "3D simulation · OpenFOAM · 1.66 M cells · 55 min on 24 cores".
   Mesh and fields come from `out/mesh/` (format below).
6. 1D moments (2 pauses, about 4 to 5 s each):
   - Fuel rod (already liked): the cut rod shows its radial 1D model: concentric rings = radial nodes of `out/fuel1d.json`, drawn one by
     one, colored by computed temperature, plus the profile curve (centre 1,253 °C → surface 339 °C); label
     "1D physical model · heat conduction · {n} radial nodes". Then fade out.
   - HP turbine: the 9 stages light up one by one as boxes (cut-away), each with its computed pressure (and temperature) from
     `out/secondary1d.json`; label "1D physical model · 9 stages · mass and energy balance". Then fade out.
7. 1D strip (compose, 2D overlay, bottom of frame above the HUD, discreet, same style): during follows, the current circuit drawn as a
   horizontal line split into the model's cells, colored by the computed temperature, with a dot = the hero; label "1D model" at its
   left. In 3D zones the matching part of the strip is hatched/labelled "3D CFD". Hidden during overviews, CFD pauses and the street.

## Camera v2 (overrides "Follow the molecule closely")
- Default framing: medium shots on cut-aways seen from OUTSIDE the equipment. At most two shots inside a tube in the whole film (the two
  relays). No shot inside a pipe or a turbine casing otherwise.
- Speed limits (check them per frame, report the max): camera position speed ≤ 0.35 × (distance camera-target) per second; view direction
  rotation ≤ 20 deg/s; zoom (lens) change ≤ 15 %/s. Ease in and out of every move (no linear starts).
- Walls: a camera move may cross at most ONE wall or shell, and only when it is clearly useful. If going from A to B would cross more,
  use a cut with a 0.4 s crossfade (or a dip through the overview). Check with ray casts between consecutive camera positions and report
  the crossings per move.
- Transitions between circuits = WIDE SHOT (about 4 s each, 3 in the film: start of m1 after the fuel part, after relay 1, after relay 2):
  the plant in cut-away (reveal state) with the three circuits drawn as colored loops following the real pipes (primary orange, secondary
  amber, cooling teal, the palette of the cards on the page), the active one bright, the others at 25 %, and a "you are here" marker
  (pulsing ring) at the hero's position; label of the active circuit. Then a slow continuous zoom (or cut) to the medium shot.
- Follows: molecule in the central third, more space ahead, smoothed target. Clock factors may vary per shot, the HUD shows them.
  Visible ≥ 90 % of the frames of a follow (projection + ray test).
- Remove the fast fly-through from the generator to the condenser (v1 at 68 to 71 s): replace with generator wide shot → crossfade →
  condenser cut-away.

## Storyboard v2 (video seconds, adjust lightly)
1. 0 to 7: street + rise (as v1).
2. 7 to 15: reveal (as v1), the three circuit loops draw themselves with their labels (this is also the look of the transition shots).
3. 15 to 31: fuel (as v1) + fission schematic + 1D fuel rod moment; heat waves leave the pellet, cross the cladding into the water.
4. 31 to 35: transition wide shot 1 (primary lit, marker in the core).
5. 35 to 40: the subchannel cut-away, crowd flowing up, heat waves entering the water, "Follow this water molecule".
6. 40 to 48: 3D CFD vessel moment (the hero keeps moving slowly in the slice, clock slowed).
7. 48 to 58: m1 to the SG: upper plenum, hot leg (medium, from outside), SG inlet plenum, U-tube (cut-away).
8. 58 to 64: relay 1 (one of the two inside-tube shots): heat waves cross the tube wall, boiling outside, m2 appears in the crowd,
   "Another water molecule, on the other side".
9. 64 to 68: transition wide shot 2 (secondary lit).
10. 68 to 92: m2: riser and separators (cut-away), steam line (medium, from outside, crowd sparse), HP turbine with the 1D stage moment,
    MSR, LP (cut-away), generator wide shot "1,258 MW of electricity", crossfade to the condenser cut-away.
11. 92 to 98: relay 2 (second inside-tube shot): steam molecule joins a droplet on the cold tube, heat waves into the tube water, m3
    appears, "A third one, in the cooling water".
12. 98 to 102: transition wide shot 3 (cooling lit).
13. 102 to 128: m3: waterbox, buried pipe (accelerated, wide with ground ghosting), riser, sprays, fill, evaporation (heat waves leave
    the film into the air, the H2O detaches from the film), 3D CFD tower moment, rise with the air, plume.
14. 128 to 140: final wide at blue hour with the three loops and three heroes; end card as v1, plus the line
    "Simulated: 1D models (fuel rod, loops, turbines, condenser, cooling water) · 3D CFD (reactor vessel, cooling tower)".

## Contract: out/mesh/ (written by the mesh worker, read by the video worker)
- `out/mesh/vessel_slice.json`, `out/mesh/tower_slice.json`:
  ```json
  {"zone": "vessel", "frame": "<same frame as the zone's streamlines.json: geometry.json for the vessel, site for the tower>",
   "solver": "simpleFoam", "cells_total": 1234567, "plane": {"origin": [x, y, z], "normal": [nx, ny, nz]},
   "vertices": [[x, y, z], ...], "edges": [[i, j], ...], "faces": [[i, j, k, ...], ...],
   "fields": {"U_mag": [per face], "T_c": [per face, if solved]}, "units": {"U_mag": "m/s", "T_c": "C"},
   "ranges": {"U_mag": [lo, hi]}, "reveal_axis": [0, 0, 1]}
  ```
  Coordinates in meters, already in the same frame as the zone's existing streamlines.json so that the video code places them with the
  same transform. At most 60 000 edges per slice (keep the real cells; crop the far field of the tower domain to the region seen by the
  camera rather than decimating).
- `out/mesh/summary.md`: cell counts, solver, what was cropped, the transform used, a PNG preview of each slice (`out/mesh/*_preview.png`).

## Round 2: decisions after the phase-1 test stills (Thomas + coordinator, 2026-12-02)
Where this section disagrees with the sections above, this section wins.

### Three shot scales (Thomas)
- A PLANT: the whole plant in cut-away (reveal state). Uses: reveal, the 3 transitions, final. The plant fills at least 75 % of the
  frame width (test c was too small and too dark).
- B SYSTEM: one circuit in frame. Primary = containment cut-away (vessel, the followed loop, SG, pump). Secondary = SG top, steam line,
  turbine hall (HP, MSR, LP, generator). Cooling = condenser, buried pipe, tower. Default framing for follows whenever the hero is fast
  (hot leg, steam line, turbines, buried pipe, tower riser).
- C CLOSE: one equipment or a part of it, ONLY where the hero is slow on screen: core subchannel, the 2 CFD pauses, the 2 1D pauses,
  relay 1 (U-tube), relay 2 (condenser tube), tower fill, film and evaporation.
- Rule: hero speed on screen at most 0.15 frame heights per second in C and 0.30 in B (after the clock factor). If a C shot exceeds it,
  slow the clock (the HUD shows it) or use B.
- Per circuit: A (transition) → B (where we are, the hero and its path) → C (slow parts) → B when it speeds up → C (relay) → A.
  Change of scale = slow dolly within the speed limits, or a 0.4 s crossfade when the move would cross more than one wall or break a
  limit. Never A → C in one fast move.
- Camera report per shot: scale, max position-speed ratio, max rotation deg/s, max lens change %/s, walls crossed, hero visibility %,
  hero max on-screen speed.

### Wide shots (test c)
- Loop tubes twice as thick, active loop 100 % with glow, inactive loops 50 % (not 25 or 40). Labels at least 30 px at 1080. The
  "you are here" label never overlaps a loop (offset with a thin leader line).

### 3D CFD moments v2: volume mesh in cut-away, then results in colour
Thomas found the flat mesh "a bit like a fence" and expected something more 3D and more colourful. Look:
- Context: the equipment shell stays as a ghost (fresnel rim, about 15 % opacity), never hidden. No stray objects (hide whatever is
  not the equipment or the CFD within the frame: test f1 had a row of dots and a floating hot-leg piece).
- Quarter cut: the CFD domain is shown with one quarter removed, facing the camera. Half-plane A (existing slice) and half-plane B
  (new perpendicular slice, `{zone}_slice_b.json`) meet on the axis and form an open corner facing the camera. The wall surface mesh
  (`{zone}_wall.json`) covers the remaining three quarters (faces in the removed quarter dropped).
- Panels: the half-planes are dark glass panels (background colour, about 70 % opacity) carrying their grid lines, so the wall mesh
  behind them is occluded and lines do not pile up.
- Lines: real cell edges, 1.2 to 1.5 px at 1080. Opacity fades with camera distance and with cell size (big far-field cells fade out:
  no fence). Cool blue-grey #8FB3C9 on the planes, 40 % on the wall.
- Choreography, about 8 s, camera slow orbit (at most 6 deg/s) for parallax:
  - 0.0 to 0.6 s: shell to ghost.
  - 0.6 to 2.4 s: the wall mesh draws itself along the reveal axis with a glowing leading edge.
  - 1.2 to 3.2 s: the planes' cells draw the same way; label "3D simulation · OpenFOAM · {cells} cells" fades in.
  - 3.0 to 4.6 s: results: a colour front sweeps the same way, each cell fills with its computed value and its edges take a darker
    shade (about 60 %) of the cell colour. The mesh stays readable inside the colours: never grey lines over colours (test g2).
  - 4.2 to 7.0 s: streamlines as thin emissive 3D tubes, coloured by local speed with the same palette, light pulses moving along at
    the real speed scaled; lines inside the removed quarter at 60 %.
  - 7.0 to 8.0 s: everything to opacity 0 (no residue), shell back to normal, the hero moves on.
- Field palette (matches the page cards): low → high #1E4E5C, #2A9D8F, #E9C46A, #F4A261, #F08A4B, #FFF1D6. Vessel: U_mag from 0 to its
  99th percentile. Tower: T_c from 12 to 34 °C, alpha 0.35 at ambient rising to 1 in the plume so the plume shape reads.
- Tower: planes kept within about 1.4 tower radii of the axis up to the top of the shell, plus the plume region downstream on plane A
  only, faded out with the distance from the tower (soft radial falloff, never a hard rectangle).

### 1D fixes
- Fuel rod: keep the cut-rod context liked in v1 (pellet stack, neighbours ghosted): the moment happens on that rod, not in a black
  void. Strong ring ramp, centre → surface: #FFF6D8, #FFD27A, #F4A261, #E0602A, #8A2A12. Cladding zircaloy silver-grey (not gold),
  dark gap. Rings drawn one by one outward.
- HP turbine: open view (hide or ghost the pipes in front of the rotor during the moment). The 9 stage boxes light up one by one,
  coloured with the temperature palette mapped 200 → 282 °C (strong contrast, no pale stages). Only 3 large labels (stages 1, 5, 9:
  p and T), at least 30 px at 1080.

### Water and heat fixes
- Heat waves: fewer (3 to 4 visible at a time per path), wider soft arcs (gaussian glow, bright core), gently curved, fading in and out
  along the path. They must not read as ")" glyphs.
- Relay 1 (test b): the tube wall is a clearly lit solid section (metal, rim light) so both sides read; a slightly wider C shot so m2
  has room (not squeezed between tubes).
- 1D strip (test h): 1.5 times taller, on a soft dark backing in the bottom band above the HUD, never over the hero's pipe. Add the
  secondary and cooling strips.

### Text
- No text under 30 px at 1080 (60 px on the 2160 master) except the HUD clock. Captions as v1.

### Review package before the full render (for the coordinator, not for publication)
1. `out/video/v2_camera_report.md`: the per-shot camera report above.
2. Keystills: one image every 2 s at 1080 (downscaled from the 2160 master), plus contact sheets.
3. Motion strips: 8 frames (every 4 frames) for each CFD moment, each 1D moment, each transition and each relay.
4. A low-resolution motion preview of the whole film (540x675, low samples) to check the camera motion.

### Contract additions: out/mesh/ (mesh worker)
- `out/mesh/{zone}_slice_b.json`: same schema as `{zone}_slice.json`, plane B through the axis, perpendicular to plane A. Vessel normal
  [1, 0, 0]. Tower normal = the downwind direction in the site frame (rotation of x' by wind_toward); crop |y'| ≤ 150 m, z ≤ 300 m
  above grade. Same small offset trick if the plane runs along cell faces. Same fields (U_mag, and T_c for the tower).
- `out/mesh/{zone}_wall.json`: `{"zone", "frame", "kind": "wall", "solver", "cells_total", "patches": [names], "vertices", "edges",
  "faces"}`, the real boundary faces of the walls that give the equipment its shape (vessel: the fluid domain walls, nozzles included,
  core barrel if it is a patch; tower: the shell, no ground, no far field). Same frame as the slices. At most 80 000 edges: if more,
  crop to the visible region and say so; never decimate silently.
- `summary.md` and previews updated (A, B and wall on each preview).
