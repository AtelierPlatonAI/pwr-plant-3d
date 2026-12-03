# Film v3: Thomas's review of the v2 film (2026-12-03)

Read `spec/story_plant_v2.md` first: everything there still holds EXCEPT what this file changes. Where they disagree, this file wins.
Times below are v2 video seconds (out/video/plant-1080x1350.mp4 of v2, kept in out/video/v2_backup/).

## 0. General rules (Thomas asked to apply each remark to every similar place, not only where he saw it)
R1. The crowd and the hero are particles of the SAME flow. Every crowd molecule moves along its pipe at the local 1D speed (same law as
    the hero, ±10 % spread, slow lateral wander). The hero never moves while the water around it stays still, or the reverse. Check per
    frame in every follow, relay and boiling shot: on-screen hero velocity vs median on-screen velocity of the crowd within 4 hero
    diameters, difference ≤ 15 % of the hero speed (+ the thermal jiggle of R5). Report the worst value per shot.
R2. The crowd is ALWAYS inside the visible fluid volume of its pipe or equipment, tested against the rendered geometry (inside the
    inner wall, not only "near the track axis"). Never a molecule outside a pipe, in the void, or beyond a pipe end.
R3. Molecule size (hero and crowd) is a WORLD size fixed per zone (from the local pipe inner diameter, about 5 %), never derived from
    the camera framing. Between zones it changes over at least 1.5 s; check |ΔR_world| / R ≤ 2 % per frame over the whole film.
    (v2: 66 to 68 s, the crowd jumps big → small → big.)
R4. No line on screen that is not a physical object or a labelled diagram. Remove the lit track path (`hall_aids` path_layer) and any
    line drawn along the molecule track, everywhere (v2: 69 to 72 s steam line, 110 to 115 s cooling pipe and riser, 129 to 133 s plume).
    The glass sleeve stays only if it is exactly the real pipe (never wider, never outside it); otherwise remove it too.
R5. HEAT = MOLECULAR AGITATION (replaces the heat-wave arcs everywhere: fuel 20 to 29 s, subchannel 35 to 38 s, relay 1, relay 2,
    evaporation). See section 2.
R6. Every label that names a region sits IN or NEXT TO that region with a thin leader line ending in a small dot inside it, in the
    circuit colour (primary orange, secondary amber, cooling teal: the colours of the loops in the wide shots). No region legend in a
    frame corner.
R7. Every equipment the hero crosses says in plain words what it does, the first time we see it (caption or label with leader):
    steam generator, separators, HP turbine, moisture separator reheater, LP turbines, generator, condenser, cooling tower.
R8. Nothing covers the subject of a shot: the hero, or the equipment named in the caption, is never hidden by a foreground object over
    more than 10 % of its screen area (ray grid over its projection, report per shot). Ghost or hide occluders, or move the camera.
    (v2: 15 to 17 s, a dark vertical cylinder in front of the reactor vessel.)
R9. Captions speak with "we"/"let's" for the molecules and the "we are here" markers.

## 1. Texts (exact wordings; numbers always read from the outputs, never hard-coded)
- Wide shots marker: "we are here" (was "you are here"), all three wide shots and any other marker.
- m1: "Let's follow this water molecule"
- relay1: "Heat is molecular agitation: it crosses the tube wall, the water stays on its side."
- m2: "Now we follow another water molecule, on the other side"
- s1: "Here the water boils at {t_sat} °C and becomes steam" (with the boiling of section 3 visible at that moment)
- separators (new, sec_b1 or sec_b2 when the hero is in the dryer region): "Separators and dryers: only dry steam goes up"
- s3: "High-pressure turbine: the steam pushes the blades and spins the shaft"
- s3b (new, end of the hp shot): "Heat becomes motion here: {hp_shaft} MW on the shaft, crossed in {t_hp} s"
  (`powers_mw.hp_shaft` of out/secondary1d.json)
- s4: "Moisture separator reheater: the droplets are removed, the steam is reheated to {t_after_second_reheater} °C"
- s5: "Low-pressure turbines: {lp_shaft} MW more"
- s5b (new): "The steam leaves at {p_cond} bar, {ratio} times below atmospheric pressure" (ratio = 1.013 / p_cond, rounded)
- s6: "{gross} MW of electricity" (unchanged)
- condenser (new, condenser shot, before relay 2): "Condenser: thousands of tubes carry cold water. The steam touches them."
- relay2: "The steam turns back into liquid water on a cold tube, and heats the cooling water inside it."
- m3: "A third molecule we follow, in the cooling water"
- k2: "{evap}% of the water evaporates, this molecule with it. The rest stays in the cooling circuit."
- Captions stay at most 2 lines at 1080, at least 30 px. Shorten nothing else.
- Numbers: out/secondary1d.json and out/tertiary1d.json may be regenerated once during this round (condenser fix by another worker):
  the plan reads them at build time, so a rerun of `render_video.sh plan` picks the new values up.

## 2. Heat = molecular agitation (Thomas: "find another way to visualize the heat")
- Every molecule (hero and crowd) jiggles: smooth band-limited noise (sum of 3 sines with random phases, or curl noise), NEVER a
  per-frame random offset (no flicker at 30 fps). Agitation level a in [0, 1] from the molecule's temperature, mapped per scene
  (relay 1: 230 → 327 °C; relay 2: 27 → 43 °C; fuel: 290 → 340 °C water; tower: 20 → 43 °C):
  amplitude 0.06 + 0.34 a hero diameters, frequency 1 + 3 a Hz on screen (after the clock factor: the jiggle is symbolic, keep it in
  this screen range whatever the slow motion), tumble speed x(1 + 2a). Halo colour = temperature (existing palette, unchanged).
- Walls (fuel cladding, SG tube wall, condenser tube wall): drawn as a solid section with a warm-to-cold colour gradient across its
  thickness (hot side colour → cold side colour, low emission), and a lattice of metal atoms (small grey spheres in 3 to 4 regular
  rows, symbolic) that vibrate more on the hot side. A slow "vibration front" (period about 1.5 s) runs from the hot side to the cold
  side: the heat crosses, no matter crosses.
- At each relay, in this order (about 1 s each): the hot-side molecules near the wall jiggle hard → the wall lattice vibrates, front
  crossing → the cold-side molecules near the wall start to jiggle more and their halos warm. The new hero shows a small temperature
  tag next to it with a thin leader, its temperature rising (m2 at relay 1: from the 1D value of the water entering the bundle, the
  downcomer mix, up to t_sat; m3 at relay 2: from the cooling water inlet temperature up to its 1D value; all values from the outputs,
  never invented), visible 3 s, ≥ 30 px. The old hero's agitation and halo cool down.
- Fuel part: the pellet stack hot, the cladding with its gradient and lattice, the water molecules near the rod jiggle more than the
  far ones. The fission schematic stays as in v2.
- No arcs, chevrons or ")" glyphs anywhere.

## 3. Boiling (v2 63 to 66 s, "we don't understand it is boiling water")
- On the SG tube bundle outside the tubes (where m2 is after relay 1): vapour bubbles nucleate on the tube surfaces (thin ring outline,
  a few sparse molecules inside, the same bubble look as v2), grow, detach and rise. The hero, more and more agitated, leaves the dense
  liquid crowd into a bubble, then rises with it. Above: sparse crowd (steam). Labels with leaders (R6): "liquid water" below,
  "steam" above, 2.5 s. Camera C or B, slow, hero speed limits of v2.
- Then the separators/dryers as a B cut-away with the caption of section 1.

## 4. Relays 1 and 2 (v2 54 to 59 s and 98 to 102 s)
- R1 and R5 apply: the crowd inside the tube flows with the hero (relay 1 inside: primary flow down or up the U-tube; outside:
  secondary water rising); the camera tracks at the flow speed so everyone stays in frame, with the jiggle on top.
  m2 rises with the outside crowd; m3 flows with the tube water. Nobody frozen.
- Regions (R6): remove the two corner tags. Label "Primary water, inside the tube" with a leader into the tube interior,
  "Secondary water, outside" with a leader into the outside water (relay 2: "Cooling water, inside the tube", "Steam, outside").
  Tint each water region very lightly with its circuit colour (8 to 12 % wash, behind the molecules), so the two sides read apart.
- Relay 2: the steam hero meets the cold tube, its agitation drops, it joins a liquid film/droplet on the tube (steam → liquid
  water, said by the caption). m3 inside warms (tag).

## 5. Condenser (v2 91 to 97 s, "no idea what this condenser is really")
- Replace the teal boxes by a readable cut-away of one condenser shell under its LP turbine: steel shell cut open, the tube bundle as
  real tubes seen end-on through a cut tube sheet (instanced tubes, a few thousand, bevelled, the cold water teal inside, no blocky
  look), the steam coming down from the LP exhaust (sparse crowd moving down between the tubes, R1), the liquid water collecting in
  the hotwell at the bottom (dense crowd). Labels with leaders: "steam from the turbine", "cold water tubes", "liquid water".
  Caption of section 1. Then the existing close relay 2 on one tube. Camera B, slow.

## 6. Turbines: where the energy is produced (v2 76 to 90 s)
- HP moment: the shaft visibly turns (a marking on the shaft, or a curved arrow around it, emissive, turning at a readable speed
  matched to the clock), the 9 stages light up as in v2, captions s3 then s3b. LP: same shaft cue during s5, then s5b.
- Generator: keep "1,258 MW of electricity" (number from the outputs).

## 7. Cooling tower
- Fill (v2 115.6 to 121.6 s, "the part where the molecule goes down is not clear, and maybe unnecessary"): REMOVE the descent between
  the spray cones. After the hot water distribution: one short B/C shot (about 3 to 4 s) of the water film on the fill seen from
  outside in cut-away, air coming from below; the hero at the film surface jiggles hardest and leaves the film into the air (it
  evaporates); caption k2. Then the tower CFD moment as in v2. The film gets about 3 s shorter: fine.
- Plume (v2 0 to 15 s, 134 to 145 s, all views of the tower): the plume must leave the WHOLE top opening as a rising column (exit air
  about 4 to 6 m/s) that bends progressively with the wind, with a soft irregular lower edge. Never a straight edge, never a right
  angle with the shell, never a sharp line cutting the fields behind. Fix it at the source (`site.py` plume VDB: density ramp at the
  exit, the column above the opening, noise on the boundary) and check from the street, aerial, reveal, wide and final viewpoints.

## 8. 1D / 3D strip (v2 34 to 53 s and 106 to 133 s, "1D model and 3D CFD both on the left, the dot on the right of both?")
- Each label sits centered above ITS segment: "3D CFD" above the hatched part, "1D model" above the coloured part (secondary: one
  "1D model" label centered). The label of the segment holding the dot is bright, the other at 45 %.
- Unchanged otherwise (size, backing, position).

## 9. Primary start (v2 15 to 17 s)
- The containment shot must show the vessel free (R8): change the azimuth or ghost the SG lower shell and the pipes in front.

## Review package before the full render (for the coordinator)
1. `out/video/v3_checks.md`: per shot R1 worst speed difference, R2 crowd outside count (must be 0), R3 max size step, R8 worst
   occlusion of the subject, the v2 camera limits (speed ratio, rotation, lens, walls), hero visibility.
2. Keystills every 2 s at 1080 + contact sheets; motion strips (8 frames every 4 frames) for: relay 1, relay 2, boiling, condenser,
   HP with shaft, fill evaporation, every shot where the crowd moves (one strip each), plume from the street and the final shot.
3. Low-resolution motion preview of the whole film (540x675, low samples, the compose overlay included).
