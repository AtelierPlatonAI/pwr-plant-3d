# Story of the whole plant film (video, molecules, texts)

Read `spec/plant.md` first. Numbers in the texts come from the outputs (`out/fuel1d.json`, `data/primary/loop1d.json`,
`out/secondary1d.json`, `out/tertiary1d.json`, `out/cfd_tower/summary.md`), rounded; `{...}` marks a value to fill in.

## Format
4:5, master 2160x2700 then lanczos 1080x1350, 30 fps, about 100 s, no audio, Eevee (look of the stills: AgX Medium High Contrast,
bloom). h264 yuv420p TV range (`-crf 16` or nvenc `-cq 17`). Outputs `out/video/plant-1080x1350.mp4`, master, poster 1200x628,
thumbnail 1080x1350.

## out/molecules.json (built by tools/molecules.py)
```json
{"molecules": [{"name": "m1", "circuit": "primary", "t0_s": 0.0,
                "segments": [{"name": "core", "label_fr": "cœur", "t_enter_s": 0.0, "t_exit_s": 0.85}],
                "events": [{"name": "handoff_1", "t_s": 4.4}],
                "columns": ["t_s", "x", "y", "z", "temp_c", "p_pa", "speed_ms", "segment_index", "phase"],
                "samples": [[...]]}, ...]}
```
- On-screen texts are in ENGLISH (Thomas, 2026-12-01): video_plan.py and compose.py hold the translations, numbers in English format.
- m1: `data/primary/molecule_path.json` from the core inlet to `handoff_1`, snapped smoothly onto `core_subchannel` around `fuel_insert`
  (blend over about 0.5 m, as `tools/molecule_path.py` does for the pipe ends). m2: from `m2_start` to `handoff_2`, positions from
  `out/paths_nuclear.json` + `out/paths_turbine.json`, timing (s_frac(t), temperature, pressure, quality) from `out/secondary1d.json`.
  m3: from `m3_start` along `out/paths_turbine.json` + `out/paths_site.json` to `m3_evaporation`, then the CFD line of
  `out/cfd_tower/streamlines.json` seeded at `m3_evaporation` (blended), timing from `out/tertiary1d.json` then the CFD times.
- `phase`: 0 liquid, 1 vapor, 2 inside a plume droplet. Each molecule has its own simulated clock starting at 0.
- Dense sampling where things are fast (turbine: sub-millisecond), coarse in slow parts; the video interpolates.

## Storyboard (video seconds, adjust lightly; captions sequential, one at a time, at least 2.2 s each, never on objects)
1. 0 to 7 s, the plant from outside, what passers-by see. Street view from the road south of the site at blue hour (eye height
   1.7 m, slow lateral dolly), then the camera rises to the aerial overview. Title « Le voyage de l'eau dans une centrale nucléaire »,
   then subtitle « Centrale de Wolf Creek (Kansas) et sa jumelle Callaway · données publiques de la NRC ».
2. 7 to 15 s, reveal. The removable shells leave cleanly (containment quadrant, turbine hall roof and south wall, tower sector, ground
   strip over the circulating water pipes), the interiors light up circuit after circuit with their label beside them:
   « Circuit primaire », « Circuit secondaire », « Circuit de refroidissement ».
3. 15 to 28 s, where the heat comes from. Dive into the containment and the vessel cut, the core with its blue Cherenkov glow, then
   the fuel insert: assembly corner, the cut rod, the pellets. Captions:
   « Le combustible : des pastilles d'oxyde d'uranium, dans 51 000 crayons »
   « Un neutron casse un noyau d'uranium 235 : les deux morceaux, freinés dans la pastille, la chauffent » (fission schematic: neutron,
   nucleus splits in two, two warm fragments stop within a short distance with a warm glow; small line « schéma, pas à l'échelle »)
   « {centre} °C au centre de la pastille, {gaine} °C à la surface du crayon » (radial temperature of the cut face from fuel1d).
4. 28 to 45 s, m1, primary. The molecule appears in the subchannel next to the cut rod, takes the heat (its color warms), rises out of the
   core, upper plenum, outlet nozzle, hot leg, SG inlet plenum, up the U-tube. Captions « Circuit primaire : 155 bar, l'eau ne bout
   jamais », « {t_hot} °C à la sortie du cœur ».
5. 45 to 50 s, relay 1. Close-up on the tube wall: one warm pulse crosses the wall (palette `heat_relay`), then m2 lights up outside,
   in a bubble. Caption « La chaleur traverse la paroi du tube. L'eau, elle, reste de son côté. »
6. 50 to 72 s, m2, secondary. Rise in the bundle, swirl separator, dryers, steam outlet (« Circuit secondaire : l'eau bout à
   {t_sat} °C »), main steam line (« {v_steam} m/s vers la salle des machines »), HP turbine at a slow-motion clock
   (« Turbine haute pression : traversée en {t_hp} s », rotor visibly turning), MSR (« Séchée puis réchauffée »), LP turbine
   (« Détendue jusqu'au vide : {p_cond} bar »), a short look at the generator (« {gross} MW d'électricité »), condenser.
7. 72 to 77 s, relay 2. The steam becomes a droplet on a cold tube, warm pulse into the tube water, m3 lights up inside.
   Caption « Elle redevient de l'eau sur un tube froid, et chauffe l'eau du tube. »
8. 77 to 93 s, m3, cooling water. Condenser tube, outlet waterbox, the long pipe to the tower at an accelerated clock
   (« {t_pipe} min de conduite jusqu'à la tour »), riser, spray, the film on the fill, evaporation (« {evap} % de l'eau s'évapore :
   celle-ci en fait partie »), rise with the air in the tower (« L'air chaud monte seul : pas de ventilateur, c'est le tirage
   naturel »), out of the top into the plume (« Le panache blanc, c'est cette vapeur qui redevient gouttelettes. Pas de fumée. »).
9. 93 to 100 s, pull back to the overview at blue hour, all three molecules keep moving in their circuits. End card:
   « Un tour de circuit : primaire {T1} s · secondaire {T2} min · refroidissement {T3} min »
   « Sur 3 unités de chaleur, 1 devient de l'électricité » (from the heat balance, rounded honestly)
   small honesty line « Implantation reconstituée · tour : Callaway, jumelle de Wolf Creek · simulations 1D et CFD OpenFOAM ».

## HUD (bottom left, Inter, discreet, same style as the primary film)
Circuit name, simulated time of the current molecule « t = 3,2 s », its temperature « 312 °C », pressure « 155 bar », and the clock
factor when it is not about real time: « ralenti ×1000 », « accéléré ×20 ». Hidden during the street view and the overviews.

## Camera rules (Thomas, validated on the previous films, motion-design skill §13)
- Follow the molecule closely: molecule in the central third, more space ahead than behind, smoothed target, anticipated turns,
  visible on at least 90 % of the frames of a follow (check by projecting the molecule for every frame, and by a ray test for walls).
- Slow the video clock, never the molecule: positions stay on the simulation; the clock factor may vary per shot (HUD shows it).
- No camera shake, no sudden cuts inside a follow; transitions between scales are continuous zooms (site to core is a long dive).
- Overviews: a real pause (3 to 5 s, slow drift) so the viewer can place the units.

## Honesty rules
- The fission schematic is labelled « schéma, pas à l'échelle ». A molecule does not "carry" a fission: say the pellet heats the water.
- Evaporation: one possible fate (about {evap} % per pass); say « celle-ci en fait partie ».
- Never claim the three waters mix: the primary and secondary are separated by the tube wall, the secondary and cooling water by the
  condenser tube wall.
