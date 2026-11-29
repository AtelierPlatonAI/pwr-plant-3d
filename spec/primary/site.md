# Worker task: the web page (3D loop + replay of the simulation)

Read spec/contracts.md, spec/story.md, data/palette.json first. Reference implementation (validated, published): /home/user/Projects/gas-plant-3d — docs/index.html, docs/viewer.js, docs/viewer.css, scripts/build_site.py, blender/export_glb.py. Reuse its structure and look (fonts in docs/fonts), do not edit that repo.

## Deliverable: a static site in `docs/` for GitHub Pages
- `blender/export_glb.py`: exports the loop scene of `blender/build_loop.py` (import it, do not edit it) to `docs/scene.glb` with web-friendly materials (same colors, cutaways kept, Draco or meshopt compression if it keeps the file under about 25 MB; pitfall seen on the gas plant: set `export_current_frame` or the export takes frame 0).
- `tools/build_site.py`: copies and slims the data into docs/ (molecule_path.json, CFD streamlines decimated, loop1d summary, the video if present in out/video/), writes `docs/viewer.json`.
- `docs/index.html`, `docs/viewer.js`, `docs/viewer.css`: three.js pinned from a CDN (exact version, as in the gas plant page), relative paths only.

## Features
- Orbit view of the loop on the dark background of the palette, soft lights, cutaways visible.
- Replay of one loop of the molecule (out/molecule_path.json): play/pause, speed x0.25 / x0.5 / x1 / x2, time slider 0 to loop_time; molecule = bright point + short trail colored by temperature, magenta while it is N-16 (spec/story.md), flashes at birth and decay.
- « Suivre la molécule » toggle (camera follows smoothly) and « Vue d'ensemble ».
- Live panel: current segment (`label_fr`), simulated time, temperature, speed, N-16 state; the event texts of spec/story.md appear at the events.
- CFD streamlines of the vessel toggle (thin, temperature colors), temperature legend 290 to 330 °C.
- An « À propos » panel (French): what is simulated (1D model of the loop + OpenFOAM CFD of the vessel), the sources (NRC Wolf Creek USAR ch. 5, NRC Westinghouse Technology Systems Manual, MIT BEAVRS, NUREG-1922) with links, what is estimated (loop layout not public, steam generator shapes), « un destin possible » for the N-16, link to the GitHub repo https://github.com/AtelierPlatonAI/pwr-loop-3d and to the video.
- Works on a phone (4:5 portrait friendly, touch orbit), loads in a few seconds.

## Checks
- Serve docs/ locally (`python3 -m http.server`) and check it in a headless browser screenshot or with the Chrome tools if available; no console errors; molecule loop plays; the follow camera keeps the molecule visible.
- Report (under 300 words, French): features done, file sizes, what you checked, known defects. Do not commit.
