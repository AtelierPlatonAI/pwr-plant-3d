# Story, molecule path and N-16 event (shared by the video and the web page)

## out/molecule_path.json (built by tools/molecule_path.py, owned by the integrator)
```json
{"loop_time_s": 10.2, "dt_s": 0.02,
 "segments": [{"name": "pump", "label_fr": "pompe primaire", "t_enter_s": 0.0, "t_exit_s": 0.6}],
 "events": [{"name": "n16_birth", "t_s": 3.1, "label_fr": "..."}, {"name": "n16_decay", "t_s": 6.9, "label_fr": "..."}],
 "samples": [[t_s, x, y, z, temp_c, speed_ms, segment_index, state]]}
```
- One full loop of loop 1, starting at the pump discharge, in the frame of `data/geometry.json`.
- Inside the vessel the path is the CFD hero line (`out/cfd/streamlines.json` → `hero_index`), with its own times; elsewhere the centerlines of `out/loop_paths.json` with the 1D timing (`out/loop1d.json`).
- `state`: 0 = water (oxygen-16), 1 = its oxygen atom is nitrogen-16 (between `n16_birth` and `n16_decay`).

## The N-16 event (physics, keep it honest)
- In the core, a fast neutron (above about 10 MeV) can knock a proton out of the oxygen-16 nucleus: O-16(n,p)N-16. Rare for one given molecule, but it happens all the time in the core as a whole: N-16 is the main source of radiation of the primary loop in operation.
- N-16 has a half-life of 7.13 s. It decays (beta) back to oxygen-16 and emits a 6.1 or 7.1 MeV gamma ray.
- We show ONE possible fate: birth in the upper half of the core, decay in the steam generator tubes (about 3.8 s later). Say "un destin possible" somewhere (web page) and never claim the H2O molecule stays chemically intact (talk about "son atome d'oxygène").
- From the 1D model: 88 % of the N-16 is still there at the steam generator inlet; that is why plants watch for tube leaks with N-16 detectors on the steam lines.

## Visual grammar (data/palette.json)
- Molecule: bright warm white point with a short comet trail colored by its temperature. While `state` = 1, the point is magenta `n16_event` (the only magenta of the whole film).
- Birth: a short magenta flash on the molecule. Decay: a magenta flash + one thin expanding spherical shell (the gamma), fading in less than 1 s. No cartoon rays, no particles popping.
- Streamlines: CFD lines in the vessel, thin and dim, colored by temperature; molecule always brighter than everything else; no semi-transparent line in front of the molecule when the camera is close.

## French texts (captions / labels), use these exact wordings
- Title: « Le voyage d'une molécule d'eau dans un réacteur nucléaire »
- Subtitle: « Boucle primaire d'un REP 4 boucles (centrale de Wolf Creek, données publiques NRC) »
- Units: « Cuve du réacteur », « Générateur de vapeur », « Pompe primaire »
- Segments: `label_fr` of out/loop1d.json
- Birth: « Un neutron rapide transforme son oxygène en azote 16 »
- Decay: « L'azote 16 redevient oxygène et émet un rayon gamma »
- End card: « Un tour de boucle : 10 s · 291 °C → 327 °C · 17 tonnes d'eau par seconde » (use the real numbers of out/loop1d.json, rounded)
- Honesty line (end card, small): « Implantation reconstituée : les plans d'implantation ne sont pas publics »
