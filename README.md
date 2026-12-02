# pwr-plant-3d

A whole pressurized water reactor plant rebuilt in 3D from public documents (NRC) and simulated, then rendered with Blender:
three water molecules, one per circuit, followed from the fuel rod to the cooling tower plume.

Film and key numbers: https://atelierplatonai.github.io/pwr-plant-3d/

- Reference plant: SNUPPS design. Primary and secondary circuits: Wolf Creek (Westinghouse 4-loop, 3565 MWt). Cooling tower:
  Callaway Unit 1, the SNUPPS twin of Wolf Creek (Wolf Creek itself is cooled by a lake).
- Simulation: 1D where it is enough (fuel rod, primary loop, steam generator secondary side, turbines stage by stage, condenser,
  feedwater train, circulating water), 3D CFD with OpenFOAM where the flow is really 3D (reactor vessel, cooling tower and plume).
- Every number lives in `data/geometry.json` (primary) or `data/plant.json` (rest of the plant) with its status
  (`table`, `figure`, `derived`, `estimated`) and source. The site layout is partly reconstructed and flagged `estimated`.
- The primary loop comes from https://github.com/AtelierPlatonAI/pwr-loop-3d (frozen outputs in `data/primary/`).

## Layout
- `spec/plant.md`: shared contracts (segments, files, Blender modules). `spec/w_*.md`: worker tasks. `spec/primary/`: primary loop specs.
- `fuel/`, `secondary/`, `tertiary/`: 1D models → `out/fuel1d.json`, `out/secondary1d.json`, `out/tertiary1d.json`.
- `cfd_tower/`: OpenFOAM cooling tower and plume → `out/cfd_tower/`.
- `blender/plant/`: `nuclear.py`, `turbine.py`, `site.py` (+ `common.py`), on top of the primary scene `blender/build_loop.py`.
- `model1d/`, `cfd/`: primary loop 1D model and vessel CFD (from pwr-loop-3d).

MIT license.
