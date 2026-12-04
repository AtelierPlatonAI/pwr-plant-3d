# Film v4: Thomas's review of the v3 film (2026-12-04)

Read `spec/story_plant_v3.md` (and through it v2): everything there still holds EXCEPT what this file changes. Its general rules R1 to
R9 apply to every change below. Times are v3 video seconds (`out/video/plant-1080x1350.mp4` on main 63159a4, raw frames in
`out/video/raw/`, plan in `out/video/plan.json`). Thomas liked v3: this is a fix round, change nothing he did not ask for.

## 0. Render budget rule (new)
Only re-render the frames whose 3D image changes. A shot that only moves in time keeps its raw frames: rename them to the new index,
after checking on 3 frames per moved shot (start, middle, end) that a fresh render matches the renamed one (mean abs diff < 2 on
8-bit). Label-only changes are compose-only (`render_video.sh encode`). Replaced raw frames go to `out/video/raw_replaced_v4/`,
never deleted. Keep the total length and every shot boundary after 39 s unchanged when you can, so the later raw frames stay valid.

## 1. Opening order (v3 15 to 39 s): "28 then 29 is odd: we were already in the primary circuit"
Thomas: start with the presentation of the three circuits (the reveal, as now), THEN highlight the primary circuit with "we are
here", THEN the whole explanation of the pellet that heats, THEN the molecule that heats. "Make it smooth, it must flow."
New order:
1. street, rise, reveal (0 to 15 s, unchanged).
2. wide1 (v3 29.6 to 33.2): the primary loop lit, the other two dimmed, caption "Primary circuit", the "we are here" marker on the
   reactor. It now follows the reveal directly: start from the reveal's last camera, no cut, no jump in look or exposure.
3. containment, core_dolly, fuel_assembly, fission, fuel1d (v3 15 to 29.6, unchanged inside), right after wide1. The wide1 to
   containment link is one continuous, decelerating camera move (A to B scale, v2 speed limits) or a crossfade of at most 0.6 s,
   never a hard cut between two different places.
4. Drop prim_b1 (v3 33.2 to 34.6, the B shot of the vessel with a ring in the core). fuel1d links to sub (the water between the rods,
   "Let's follow this water molecule"), which starts 1.4 s earlier: from the heated rod to the water around it, as one move or a
   crossfade, so the viewer sees that the water next to the hot rod is where the molecule starts and heats up. The HUD and the
   1D/3D strip appear with sub.
5. Everything from cfd_vessel (39 s) on is unchanged. Opening total stays 39.0 s.
Check: a 540x675 motion preview of 0 to 42 s with the overlay; R8 (nothing in front of the vessel) on the new links.

## 2. Hero marker cut by the scene (v3 ~34 s core, 46.6 to 48 s hot leg, 52 to 54 s U-tube): "planes crushing each other"
The white ring and the hero halo are 3D objects inside the geometry: the rods, the pipe and the tube walls cut them. At 34 s only half
of the ring shows and the halo is a wedge clipped by the fuel grid; at 47.5 s the pipe hides the lower part of the ring; at 53.5 s the
U-tube wall cuts both. Plus small white arcs and a vertical line on top of the hero at 34 s: a pile of layers.
Rule (every frame where the ring or the halo shows): ONE marker, a complete ring plus a round halo, never cut, never with other strokes
on it. Either move them along the camera ray toward the camera (a `ring_lift` already exists) until they are in front of every surface
of their pipe or equipment, scaled to keep the same apparent size, or draw them in compose from the projected hero. Choose what
re-renders the fewest frames. Add a check: per frame, the ring is fully visible (ray test on points of the ring) and the halo is not
clipped; report the worst value per shot.

## 3. Crowd above the hot leg (v3 46.6 to 53.8 s, prim_b2): "the molecules on the left look raised compared with those further right,
it does not follow the pipe"
At 47.5 s the crowd near the vessel (left) floats above the pipe, while further right it is inside. The v3 R2 check reported 0
molecules outside: the check is wrong for this pipe (it tests something other than the rendered hot leg, nozzle included). Fix both:
- crowd and hero follow the real axis of the rendered hot leg, from the vessel outlet nozzle to the SG inlet;
- R2 tested against the rendered meshes (ray casts from the molecule to the pipe inner wall), and on screen: the projected crowd band
  stays centred on the projected pipe axis within 15 % of the pipe's projected diameter, along the whole visible length.
Run that same corrected check on every shot with a crowd and report it.

## 4. Labels that point at nothing (rule R10, new, every leader in the film)
- Boiling (v3 66.8 to 69.3 s): "steam" has its dot up near the caption, "liquid water" has its dot at the very bottom of the frame,
  behind the HUD. Thomas does not understand what they point at.
- Relay 2 (v3 112.5 to 116.1 s): the "Steam, outside" leader runs down into the 1D strip; it points at nothing visible.
R10: the dot of a leader sits ON the thing named, in that frame, and follows it (project the actual 3D object: one given steam bubble,
one given steam molecule, the liquid region between bubbles, the water surface of the hotwell). The dot and the label are inside the
frame and outside the HUD boxes (caption block, 1D strip, bottom HUD). Leader at most 15 % of the frame width; label right next to its
dot; no label that wraps with one orphan word ("inside the / tube": rewrap or shorten). Add this to `video_checks.py` for every
frame with a leader and report the worst per label.
In the boiling shot, a steam bubble must not look like the hero marker (today both are thin white rings): give the bubbles a pale,
translucent fill with a soft rim, a few molecules inside and far apart, so "steam" obviously points at a bubble.

## 5. Condenser (v3 105 to 112.2 s)
- 108 to 110.2 s: the hero (cyan) is pressed against the top right corner, against the shell. Put it in the middle of the steam
  space, in the central third of the frame, in the crowd, while it goes down toward the tubes.
- "liquid water" on the hotwell (111.3 to 112.2 s) shows 0.8 s: too short. The hotwell moment with its label must last at least
  3 s, the label readable at least 2.5 s. Take the time from the condenser shot itself if it stays readable (relay 2 then keeps its
  start at 112.2 s and every later frame stays valid); otherwise lengthen the film and shift the later raw frames by renaming (rule 0).

## 6. Separators, dryers, dome (v3 ~72 to 77 s, sec_b1): "all the molecules going up make a kind of twist"
Cause: the crowd follows the hero's own track with a time offset (flow.track_crowd), and in the SG that track is a 4-turn helix in one
separator (nuclear.py, sg.swirl_turns) then a zigzag through the dryer chevrons. Every molecule replays that same helix: the crowd reads
as one twisted rope from the deck up to the nozzle.
- The hero keeps its swirl in its separator (real: swirl vanes throw the droplets to the wall).
- The crowd does not replay the hero's helix or zigzag: the molecules rise through the neighbouring separators (or straight up),
  spread over the whole dryer section, then converge toward the outlet nozzle. No rope, no shared twist.
- Check every other crowd shot whose track is not a pipe axis (bundle, dryers, turbine stages, condenser) for the same effect and fix it
  the same way. Add keystills every 0.5 s and a preview for 70 to 78 s to the review package.

## 7. Liquid water vs steam, in the whole film: "no clear visual difference between liquid water and steam"
Boiling (v3 64 to 71 s): "we don't understand why molecules leave from nowhere". Today the space around the tube is black with sparse
molecules (liquid looks like steam) and the bubbles are thin white rings floating in the middle. Look to build in Blender, no fluid
simulation, procedural and deterministic per frame (any frame range renders alone, rule 0):
- Liquid is a medium: translucent, slightly blue volume (refraction IOR 1.33, light absorption, a soft refraction pattern that drifts at
  the local 1D speed along the flow), in every liquid region shown: vessel and core between the rods, primary pipes in cut, SG downcomer
  and bundle, feedwater, condenser hotwell, tower fill film and basin. ONE liquid colour for the whole film; temperature stays on the
  molecules (colour, agitation).
- Steam is a hole in that medium: bubbles with a bright silvery rim (total reflection at the interface) and a clear inside. Steam spaces
  (SG dome, steam lines, turbines, condenser shell): no medium, at most a faint pale haze.
- Molecule density from the 1D outputs: liquid about 20 times denser than steam (about 745 vs 35 kg/m3 at 67 bar; primary about
  705 kg/m3). Liquid crowds packed, molecules almost touching, but only in a thin slice at the cut plane with the medium behind, so the
  screen stays readable; the hero keeps its ring. Steam crowds: few molecules, far apart, faster.
- Boiling: bubbles are born at fixed nucleation sites on the outer wall of the tube, grow, detach and rise. The hero sits in the liquid
  at the wall, a bubble grows on its site and takes it in. No molecule appears from nowhere.
- Cutaway shots (e.g. the SG over the U-bends, "primary heat boils the secondary water"): the water is cut by the SAME plane as the
  steel. It is the inner volume of the equipment (minus tubes and internals), clipped by the existing cut, so its flat cut face lies in
  the cut plane: a lightly lit, translucent blue face through which the tubes behind are seen, fading with depth. Nothing in front of
  the cut plane, neither water nor molecules: the crowd sits in the thin slice just behind the cut face. Bubbles crossing the cut face
  show as rings with a bright rim; their number grows with height along the bundle (void fraction from the 1D model if available),
  up to the water level, steam above it.
- Core, optional and very faint: the blue Cherenkov glow of the water around the fuel rods (real in any operating core). No
  sensational effect.
- Pressurizer, if a shot shows it: liquid at the bottom, steam at the top (the only place of the primary with steam, on purpose).
Test stills review (Thomas, 2026-12-04): core OK. Boiling: "two kinds of blue, at first I thought it was what separated steam from
liquid water". ONE blue for all liquid, same tone and brightness inside and outside the tube (the primary water inside is liquid too);
only the hot tube walls separate them. Tubes and metal seen through the water stay neutral steel grey, never a second blue. No double
ring (hero marker + bubble rim) when the hero is inside a bubble. Bubbles rise to the frame edge instead of fading mid-way. SG cutaway
test rejected (close-up of the U-bends, bubbles bigger than the tube pitch and laid out like a grid): keep the v3 framing of the whole SG
in cut, blue water inside the cut shell up to the water level, small random bubbles more numerous with height, steam above the level.
Round 2 (Thomas OK, 2026-12-04): boiling approved. SG wide cutaway: framing approved, but bubbles of 1 to 2 px read as noise and will
sizzle in motion. In wide shots (a real bubble is below one pixel there) draw NO individual bubbles: the water gets whiter/milkier with
height along the bundle (void fraction from the 1D model), with a soft, slow upward drift; no per-pixel speckle, no flicker. Individual
bubbles only in close-ups (bubble at least ~12 px wide at 1080).
ORDER: before applying this to the film, make three test stills at 1080 with the overlay, each next to the v3 frame: the boiling close-up
(~67 s), a core close-up between the rods, and the SG cutaway over the U-bends (~71 s). Then STOP and report: the coordinator shows them to Thomas first. This section changes most
shots: give the re-render estimate.

## 8. Other remarks on the v3 film (Thomas, 2026-12-04, v3 times)
a. Relay 1 (53.8 to 61.2 s), wide2 (61.2 to 64.8 s), boil (64.8 to 71.2 s): the first and third shots are the same tube close-up, cut
   apart by the wide shot. Chain relay 1 and the boiling in ONE continuous close-up (the new molecule is already at the outer wall, it
   boils there), then pull out to the wide "Secondary circuit / we are here" shot, then the SG.
b. End of prim_b2 (~50.5 to 53.8 s): only the hero is left. The crowd lives only in fx.pipe = hot_leg, so when the hero enters the SG
   inlet plenum and its U-tube, the crowd stays behind in the hot leg. The crowd goes with the hero into the plenum and the tube.
c. sec_b1 -> sec_b2 (cut at 76.6 s, "1:16"): two nearly identical views with a jump of view and camera. One continuous camera move.
d. Condenser (105 to 112.2 s): the tube bundles are a flat 2D lattice of dots while the steam molecules move in 3D and stop in the void
   about 1 cm above the tubes. Apply the cut rule of section 7: the tubes are 3D cylinders cut by the same plane (circles on the cut face,
   tubes running back in depth), the molecules in the slice behind it; they reach the tube surface and condense ON it (liquid film of
   section 7, drops falling toward the hotwell).
e. wide3 (119.2 to 123.4 s): "Cooling tower: the water cools by evaporating" is too early, the hero only starts the cooling circuit.
   There, at most name the tower; the explanation comes when the hero reaches the tower (cool_b1, fill).
Add keystills every 1 s and previews for 53 to 84 s and 119 to 124 s to the review package.

## Review package before the full-resolution render (for the coordinator)
1. `out/video/v4_checks.md`: per changed shot the ring/halo check (2), the corrected crowd check (3) on every crowd shot, R10 for every
   leader of the film, R1, R8, camera limits on the new links, and the list of frames to re-render vs renamed vs unchanged.
2. Keystills every 1 s at 1080 for 13 to 42 s, 45 to 56 s, 64 to 72 s, 104 to 118 s (overlay included), with contact sheets.
3. 540x675 motion previews with the overlay of 0 to 42 s, 45 to 56 s, 64 to 72 s, 104 to 118 s.
Then stop and report. The full render comes after the coordinator's review.
