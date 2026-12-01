# Worker task: the whole plant video (camera, animation, captions, HUD, render)

Read `spec/story_plant.md` (storyboard, texts, HUD, camera and honesty rules: follow it), `spec/plant.md`,
`blender/plant/README.md` (assembled scene, looks, reveal, clip helpers) and the previous film's pipeline (`blender/animate.py`,
`blender/video_plan.py`, `blender/compose.py`, `blender/render_video.sh`: reuse its ideas: camera smoothing, visibility checks,
caption drawing, two Blender instances, compose).

## Deliverables
- `blender/plant/video_plan.py` (shots, video time ↔ simulated time per molecule, camera keys), `blender/plant/animate.py`
  (scene from `build_plant`, molecules from `out/molecules.json`, reveal, looks, rotor spin at the right speed for the clock,
  plume drift, bubbles and droplets of the handoffs, heat relay pulses, fission schematic, captions and HUD),
  `blender/plant/render_video.sh` (one command), compose with `blender/compose.py` or a copy in `blender/plant/`.
- `out/video/plant-1080x1350.mp4`, `out/video/plant-master-2160x2700.mp4`, `out/video/plant-poster-1200x628.jpg`,
  `out/video/plant-thumbnail-1080x1350.jpg`.

## Method (Thomas's rules)
- Fill the `{...}` numbers of the captions from the outputs (`out/fuel1d.json`, `data/primary/loop1d.json`, `out/secondary1d.json`,
  `out/tertiary1d.json`, `out/cfd_tower/summary.md`), French formatting (comma decimal, thin spaces not needed).
- Before the full render: render the key moments as stills (street, reveal, fuel + fission, m1 hot leg, relay 1, separator, HP turbine,
  relay 2, fill evaporation, plume, end card), look at them yourself, zoom x3, fix anything cheap.
- Molecule visibility: project it for every frame of each follow (central third, in frame) and ray test for walls; report the
  percentage per follow (at least 90 %).
- Render budget: measure Eevee on 3 frames, announce the total; 2 Blender instances in parallel if memory allows; supersampled master
  then lanczos 1080x1350; h264 yuv420p TV range. Every wait loop checks that the processes are alive.

## Constraints
- Ownership: `blender/plant/video_plan.py`, `blender/plant/animate.py`, `blender/plant/render_video.sh`, `blender/plant/compose.py`
  (if you copy it), `out/video/`. Small fixes elsewhere only if needed, listed in the report.
- Code and comments in English, texts on screen in French with the exact wordings of `spec/story_plant.md`.
- Commit the code on your branch (no Claude trailer), not the video.

## Report (French, under 350 words)
Shots and timings, clock factors, render method and time, what you checked on the stills, visibility per follow, known defects, paths.
