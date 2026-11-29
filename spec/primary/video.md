# Worker task: the video (Blender animation)

Read spec/contracts.md, spec/story.md, data/palette.json, blender/README.md first. Reference implementation of a validated camera path and video pipeline: /home/user/Projects/gas-plant-3d/blender (camera_path.py, story_v2.py, render_frames.py, compose.py, render.sh) — read it, reuse ideas, do not edit that repo.

## Deliverable
- `out/video/pwr-loop-1080x1350.mp4` (4:5, 30 fps, h264 yuv420p TV range, about 40 to 50 s, no audio) and the master `out/video/pwr-loop-master-2160x2700.mp4`, plus `out/video/poster-1200x628.jpg` and `out/video/thumbnail-1080x1350.jpg`.
- Code: `blender/animate.py` (scene from build_loop.build_scene() + molecule + camera + captions), `blender/render_video.sh` (one command), `blender/compose.py` (frames → mp4, captions if drawn in post). You own `blender/` except color_test.py and export_glb.py (the web worker owns export_glb.py and imports build_loop.py at the same time: keep `build_scene()` working at every save, and only make backward-compatible changes to build_loop.py/lib3d.py). Do not touch docs/ or tools/build_site.py.

## Storyboard (times are video seconds, adjust lightly)
1. 0 to 4 s: overview of the loop, slow drift; title then subtitle (sequential fades).
2. 4 to 8 s: overview pause, unit labels one after the other (Cuve du réacteur, Générateur de vapeur, Pompe primaire), placed beside the units, never on them.
3. 8 to 38 s: follow the molecule along out/molecule_path.json, close and low: pump, cold leg, inlet nozzle, downcomer, lower plenum, core (Cherenkov glow, N-16 birth with caption), upper plenum, hot leg, SG channel head, U-tube (N-16 decay with caption), crossover leg, back to the pump. Video clock slowed: about 1 simulated second per 3 video seconds (never change the molecule speed itself, only the clock; it may vary per shot). Show a small discreet HUD: simulated time « t = 3,2 s » and the molecule temperature « 312 °C » (bottom left, Inter, same style as the legend).
4. 38 to 45 s: pull back to the overview, end card texts (spec/story.md), molecule keeps looping.

## Camera rules (Thomas, validated on the gas plant video)
- Follow the molecule closely: molecule in the central third, more space ahead than behind, smoothed target, anticipated turns, the molecule visible on at least 90 % of the frames of a follow (check it by projecting the molecule into the camera for every frame; cutaways must open toward the camera along the path; change side if a wall hides it).
- No camera shake, no sudden cuts inside a follow (smooth transitions), captions sequential (one at a time, at least 2.2 s each), no label on objects.
- The SG is 20 m tall: in the U-tube, frame the tube bundle so the U-turn is readable.

## Render
- Measure first: Eevee vs Cycles (low samples + OIDN) on 3 key frames at 2160x2700; keep the look of the stills (AgX, bloom, Cherenkov, glossy studio gradient). Pick what keeps the look within a total render budget of about 75 min for the whole video (the RTX 3090 is free; 2 Blender instances in parallel are possible with Eevee). Announce the estimate in your report.
- Before the full render: render stills of the key moments (start, core with N-16 birth, SG U-turn with decay, end card), look at them yourself, zoom x3 on details, fix anything that looks cheap (Thomas's rule).
- Supersampling: render 2160x2700, the 1080x1350 is a lanczos downscale. Encode with h264_nvenc (-preset p7 -tune hq -rc vbr -cq 17) or libx264 -crf 16, yuv420p TV range.
- Every wait loop checks that the process is still alive (never wait forever on a word in a log).

## Report (under 350 words, French)
Shots and timings, render method and time, what you checked on the stills, known defects, paths of the outputs. Do not commit.
