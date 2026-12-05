# 3D web viewer of the plant: contract (coordinator, 2026-12-05)

An interactive "maquette 3D" of the whole plant on the GitHub page, next to the film: orbit and zoom, open the buildings,
highlight one circuit, click a machine to get a card with its key numbers. English, static files, no build step, served by
GitHub Pages from `docs/`.

## Files and owners (one owner per file)

| Worker | Branch / place | Files it creates or edits |
|---|---|---|
| W1 export (Blender) | branch `wk/viewer-export`, in the MAIN tree `/home/user/Projects/pwr-plant-3d` (it needs the git-ignored `out/`) | `blender/plant/export_viewer.py`, `docs/viewer/plant.glb`, `docs/viewer/scene_report.json` |
| W2 cards | worktree `../pwr-plant-3d-wk-cards`, branch `wk/viewer-cards` | `tools/viewer_cards.py`, `docs/viewer/equipment.json` |
| W3 page | worktree `../pwr-plant-3d-wk-page`, branch `wk/viewer-page` | `docs/viewer/index.html`, `docs/viewer/viewer.js`, `docs/viewer/viewer.css`, `docs/viewer/vendor/**`, one link in `docs/index.html` |

Nobody touches the film code (`animate.py`, `compose.py`, `video_plan.py`, ...) or `out/video/`. Commits without any
Co-Authored-By or Claude trailer. No push (the coordinator pushes).

## Equipment ids (shared by the three workers)

`circuit` is one of `primary`, `secondary`, `cooling`, `site`. Source objects are the Blender object names of
`build_plant.build_plant("exterior")` (collections in parentheses); W1 maps every exported object to exactly one id, a shell
group or a context node, and lists the mapping in `scene_report.json`.

| id | name (card title) | circuit | Blender objects (indicative) |
|---|---|---|---|
| reactor_vessel | Reactor vessel and core | primary | vessel, head, internals, core of loop 1 base objects |
| steam_generators | Steam generators | primary | loop 1 SG + `sg_*` internals, `sg_loop2..4` |
| reactor_coolant_pumps | Reactor coolant pumps | primary | loop 1 pump, `pump_loop2..4` |
| pressurizer | Pressurizer | primary | `pressurizer`, `surge_line` |
| primary_piping | Primary loops | primary | hot, cold and crossover legs, `pipes_loop2..4`, `supports_loop*` |
| main_steam_lines | Main steam lines | secondary | `steam_line_loop1`, `msiv_*`, `steam_piping` |
| hp_turbine | High-pressure turbine | secondary | `hp_casing`, `stator_vanes_hp`, `rotor_hp` |
| moisture_separator_reheaters | Moisture separator reheaters | secondary | `msr_*` |
| lp_turbines | Low-pressure turbines | secondary | `lp_outer_casing*`, `lp_inner_casing*`, `stator_vanes_lp_*`, `rotor_lp_*` |
| generator | Generator | secondary | `generator_*`, `exciter_stator_frame`, `rotor_generator`, `rotor_exciter` |
| condenser | Condenser | secondary | `condenser_*` |
| feedwater | Feedwater train | secondary | `feed_line_loop1`, `feedwater_*`, `heater_shells` |
| circulating_water | Circulating water pipes | cooling | `cw_pipes`, `cw_buried_pipes`, `cw_trench` |
| pumphouse | Circulating water pump house | cooling | `pumphouse_walls`, `pumphouse_interior` |
| cooling_tower | Cooling tower | cooling | `tower_*` (shell kept, columns, basin, fill modules, risers, mains, nozzles, eliminators, basin water) |
| containment | Containment building | site | `cont_shell_kept`, `cont_liner_kept`, `basemat`, `buttress_*`, `dome_mast`, `deck`, `compartment_walls` |
| turbine_hall | Turbine hall | site | `wall_north/west/east`, `hall_*`, `operating_deck`, `deck_columns_rails`, `bridge_crane`, `turbine_pedestal`, `bearing_housings` |
| auxiliary_buildings | Auxiliary, control, fuel and diesel buildings | site | `auxiliary_kept`, `control_kept`, `fuel_kept`, `diesel_kept` |
| switchyard | Switchyard and grid lines | site | `site_switchyard*`, `site_gantries`, `site_transformers`, `site_bushings`, `site_firewalls`, `site_pylons`, `site_lines` |

## glTF contract (W1 writes, W3 reads)

- One binary file `docs/viewer/plant.glb`, Draco mesh compression (Blender's exporter), at most 15 MB and 1.5 M triangles.
- glTF axes (Y up), meters, same origin as the Blender scene.
- Node names never contain `:` `.` `/` `[` `]` (three.js strips them). The viewer reads `userData` (glTF `extras`), never names.
- Top level: one node per equipment, one per shell group, context nodes. Their glTF `extras`:
  - equipment group `eq_<id>`: `{"eq": "<id>", "circuit": "<circuit>"}`;
  - shell group `shell_<group>`: `{"shell": "<group>", "eq": "<id of the building it belongs to>"}`. Groups: `containment`
    (`cont_shell_sector`, `cont_liner_sector`, `buttress_-100`, `equipment_hatch`, `personnel_airlock`), `auxiliary`
    (`auxiliary_removable`), `turbine_hall` (`wall_south_*`, `roof_*`), `tower` (`tower_shell_removable`,
    `tower_columns_removable`), `pumphouse` (`pumphouse_removable`), `ground` (`cw_ground_strip`, `site_*_removable`: the
    ground cut over the buried pipes). Hidden = "buildings open".
  - context `ctx_<name>`: `{"ctx": "<name>"}`, not clickable: ground, apron, roads and marks, fence, guardhouse, lamps,
    trees, cars, tracks, aviation lights.
- Dropped (film only): lights, the plume volume, molecules, `site_detail`, `turbine_detail`, `nuclear_detail`, rain, foam,
  spray cones, distant hills; any outline or cut-line helper (e.g. `lines_kept` if it is one).
- Export every kept object whatever its visibility in the exterior look (interiors are hidden there until the reveal).
- Materials: plain glTF PBR only. Each material becomes base color, metallic, roughness, emissive (lamps, aviation lights,
  windows), and alpha blend only for glass (alpha 0.25 to 0.4). Procedural noise is dropped: take its mean color. Same
  material names, duplicates merged.
- Decimate meshes above about 30 k triangles to meet the budget (pipes and casings first; blades and rotors stay readable).

`scene_report.json`: `{"glb_bytes", "triangles", "nodes": [{"name", "extras", "triangles", "objects": [...]}],
"dropped": [...], "decimated": [{"object", "before", "after"}]}`.

## equipment.json (W2 writes, W3 reads)

```json
{
  "version": 1,
  "circuits": {
    "primary":   {"name": "Primary circuit",   "color": "#F08A4B"},
    "secondary": {"name": "Secondary circuit", "color": "#E9C46A"},
    "cooling":   {"name": "Cooling circuit",   "color": "#5BC0C8"},
    "site":      {"name": "Buildings and grid", "color": "#9AA7B6"}
  },
  "equipment": [
    {"id": "reactor_vessel", "name": "Reactor vessel and core", "circuit": "primary",
     "blurb": "One sentence, at most 140 characters.",
     "numbers": [{"value": "155 bar", "label": "the water never boils"}],
     "source": "Wolf Creek USAR ch. 5; fuel rod 1D model"}
  ]
}
```

Every id of the table, in that order. 2 to 4 numbers per item, values preformatted in English (`1,255 MW`, `1.1 × 10²⁰`),
taken from `data/plant.json` and the model outputs `out/*.json` (never typed by hand). They must agree with the film and the
page: pellet center 1,253 °C, cladding 339 °C, 51,000 rods, 1.1 × 10²⁰ fissions/s, 155 bar, 291 to 327 °C, 10 s per loop,
boiling at 283 °C, 502 kg/s of steam per SG, 46 m/s in the main steam line, HP 9 stages in 0.062 s and 459 MW on the shaft,
LP 7 stages in 0.088 s and 851 MW, 1,255 MW gross, 35.2 %, condenser 0.087 bar and 43 °C (3 shells), 33.4 m³/s heated from
26.7 to 43.4 °C, 2.2 % evaporates per pass, air 32 t/s, exit 5.9 m/s, plume about 640 m long.

## Page (W3)

Look: the tokens of `docs/index.html` (`--bg #0A0E14`, `--panel #111823`, `--line #1E2835`, `--ink #E8EDF3`, `--grey
#9AA7B6`, `--dim #6B7889`, circuit colors above), Inter from `docs/fonts/`, 12 px radius, 1 px borders. Calm and technical,
like the film: no glow effects, no gradients on UI elements, no emoji.

- three.js pinned and vendored in `docs/viewer/vendor/` (three.module.min.js, OrbitControls, GLTFLoader, DRACOLoader and the
  Draco decoder files), loaded through an import map. No CDN at run time, no bundler.
- Scene: background `--bg` with fog to hide the far ground; HemisphereLight + one warm DirectionalLight + RoomEnvironment
  (PMREM, low intensity) for metals; ACES filmic tone mapping, sRGB output; pixel ratio at most 2; render on demand (only
  while the controls move or an animation runs).
- Camera: perspective, fov 35. Initial view: aerial three-quarter view of the whole plant (containment, turbine hall and
  tower all in frame), like the film's wide shots. OrbitControls with damping; no going under the ground; distance and
  target clamped to the site.
- UI:
  - top left: title "The plant in 3D", one grey line "Drag to turn, scroll to zoom, click a machine", link
    "← Back to the film" (`../`);
  - bottom center toolbar (panel style, real `<button>`s with `aria-pressed`): "Open the buildings" (hides the `shell_*`
    groups), then the three circuit chips (colored dot + name: Primary, Secondary, Cooling; one at a time, click again for
    none), then "Reset view";
  - card: right side panel 340 px on desktop, bottom sheet (max 45 vh) on narrow screens: circuit dot and name (small,
    grey), equipment name (20 px, 600), blurb (grey), numbers (value in ink 600, label in grey), source (small, dim), close
    button; Esc closes;
  - loading: centered progress bar with the MB loaded; a plain message if WebGL is missing.
- Interaction:
  - hover (pointer devices): the equipment group gets an emissive tint of its circuit color (about 0.25), cursor pointer,
    small name label near the cursor; clicking a shell selects its building (`extras.eq`);
  - click: selects, opens the card, tint about 0.4, the orbit target eases to the equipment center in 0.8 s (no zoom jump);
  - circuit chip: opens the buildings; that circuit's equipment keeps its materials plus a tint of its color, everything
    else turns grey and translucent (opacity about 0.12, no depth write); materials are restored when cleared.
- `docs/index.html`: one visible link to `viewer/` under the video ("Explore the plant in 3D →"), same style as the page.

## Acceptance

- W1: `blender -b --factory-startup -P blender/plant/export_viewer.py` writes the glb and the report; size and triangle
  budgets met; every id, shell group and context node present with its extras; a check still of the re-imported glb
  (`out/viewer/check_glb.png`, Eevee, aerial view) shows the right materials.
- W2: `python3 tools/viewer_cards.py` rewrites `equipment.json` identically (deterministic), prints for each number the file
  and key it came from, and asserts the values listed above.
- W3: served with `python3 -m http.server -d docs`, headless Chrome screenshots (desktop 1440x900 and mobile 390x844) in
  `out/viewer/`: initial view, buildings open, primary highlighted, a card open (steam generators); no console error; first
  render under 5 s locally.
