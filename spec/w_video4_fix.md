# Worker brief: film v4, fix round after the coordinator's review (2026-12-04)

Paused on 2026-12-04 22 h 20 (weekly quota). Resume from branch `wk/video4` in the main tree (out/ is git-ignored but complete
there; no worktree). Read `spec/story_plant_v4.md` (sections 0 to 8, test stills reviews) and `out/video/v4_checks.md` first.
State: the whole v4 is implemented and its review package exists (`out/video/review_v4/`: keystills, sheets, p_*.mp4 previews,
`v4_frames.json`, `hero_lift_v4.json`, `v4_verify.json`). The first fix (sub shot `fx.liquid=True` in video_plan.py) is committed
with this file, untested.

## Accepted by the coordinator
Opening 13 to 33 s, CFD vessel, hot leg, relay 1 + boiling chain (55 to 67 s), wide2, steam line and turbine, tower leader.

## Fixes (v4 times)
1. Core sub (33.2 to 39 s): the keystills at 34 to 39 s have the v3 look (dark, sparse crowd, no blue medium), while the approved
   test still `out/video/v4_tests/core_v4.png` (36.5 s) had it. Apply the section 7 look there, same as that still.
2. Keystill at 54.0 s (frame ~1620) is fully black (HUD only), while the 540 preview is fine there (crossfade U-tube to relay).
   Find why the keystill path renders black (alt/crossfade frame?) and make sure the full render cannot produce it; check every
   crossfade frame of the film with a quick mean-brightness test on the renders you have.
3. Condenser (105 to 112 s): sections 7 and 8d are not visible. The tube bundles are still flat squares of cyan dots; the hotwell is
   a pile of molecules. Wanted: a real 3D bundle cut by the plane (cylinders running back in depth, perspective visible), a
   condensate film on the tube surfaces with the steam molecules reaching the tubes, drops falling, and the hotwell as blue liquid
   (section 7 medium, with its surface) with a packed crowd in it. R1 worst 0.84 there: fix it or justify it in v4_checks.md.
4. Relay 2 (112.5 to 119 s): still the v3 look. Cooling water inside the tube = the liquid blue medium with a packed crowd;
   outside = steam (no medium, sparse molecules); a thin condensate film on the outer tube wall where the steam becomes liquid.
5. sec_b1 (73 to 76 s): the camera pulls out so the SG is about a third of the frame while the caption speaks about separators and
   dryers: they are unreadable. Keep the SG large (separators and dryer pack clearly visible, at least the v3 framing) for the whole
   caption, then the continuous move to the steam line. Section 6: the crowd there is still one single line; it must spread over
   the separators and the dryer section, then converge to the nozzle.
6. Boiling R1 5.1: fine if it is the hero's bubble rising faster than the liquid; say so in v4_checks.md.

## Then
Re-run the checks and the keystills/previews ONLY for the changed parts (34 to 39 s, 53.5 to 55 s, 72 to 78 s, 104 to 119 s) plus
a contact sheet, update `v4_frames.json` (re-render vs renamed vs unchanged) and the render estimate (was 2305 frames, about 2.5 h
with 2 instances), then STOP and report (in French, under 200 words). Do not launch the full render: the coordinator reviews first.

## Rules
Blender `$HOME/opt/blender-5.2.5-linux-x64/blender`, Eevee, RTX 3090 (power limit 280 W). Two Blender instances at most. Anything
longer than a few minutes runs DETACHED (`setsid nohup ... > log 2>&1 &`), wait on the pids. Never delete or overwrite the v3 raw
frames (`out/video/raw/`) or `out/video/plan_v3.json`; replaced frames go to `out/video/raw_replaced_v4/`. Code, comments and
on-screen texts in English. Commit on wk/video4 with clear messages and NO Co-Authored-By or Claude trailer; no push; do not touch
main. Never read or print any .env file.
