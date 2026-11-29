#!/bin/bash
# One command from the geometry to out/cfd/streamlines.json.
#   bash cfd/run.sh [coarse|fine]          (default: fine)
#   FROM=mesh|solve|post|report bash cfd/run.sh fine    resume from a stage (geometry stage always cheap)
#   FROM=track bash cfd/run.sh fine      only the Python tracking and to_json (seeds, porosity, streamlines.json, summary.md, PNGs); no OpenFOAM, no docker
#   STOP=mesh stops after the mesh stage
#   NP=24 number of MPI ranks (max 24 on this machine)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CFD="$ROOT/cfd"
QUALITY="${1:-fine}"
NP="${NP:-24}"
FROM="${FROM:-geometry}"
PY="$CFD/.venv/bin/python"
IMAGE=opencfd/openfoam-default:2512
CONTAINER="pwr_cfd_$$"
mkdir -p "$ROOT/out/cfd"

# run a command inside the OpenFOAM container, in /work/case (the entrypoint ignores -w)
of() {
  docker run --rm --name "$CONTAINER" --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e OMPI_MCA_btl_vader_single_copy_mechanism=none -e OMPI_MCA_rmaps_base_oversubscribe=1 \
    -v "$CFD:/work" "$IMAGE" \
    bash -c "cd /work/case && source /usr/lib/openfoam/openfoam2512/etc/bashrc && $*"
}
trap 'docker rm -f "$CONTAINER" >/dev/null 2>&1 || true' INT TERM
stage() { echo "=== [$(date +%H:%M:%S)] $* ==="; }
reached() { case "$FROM" in geometry) return 0;; track) return 1;; mesh) [[ "$1" != geometry ]];; solve) [[ "$1" == solve || "$1" == post || "$1" == report ]];; post) [[ "$1" == post || "$1" == report ]];; report) [[ "$1" == report ]];; esac; }

if [ ! -x "$PY" ]; then
  python3 -m venv "$CFD/.venv"
  "$CFD/.venv/bin/pip" -q install numpy scipy pillow trimesh manifold3d iapws
fi

if reached geometry; then
  stage "geometry and case files ($QUALITY)"
  "$PY" "$CFD/make_geometry.py"
  "$PY" "$CFD/make_case.py" "$QUALITY"
fi

if reached mesh; then
  stage "mesh"
  rm -rf "$CFD"/case/processor* "$CFD"/case/[1-9]* "$CFD"/case/constant/polyMesh "$CFD"/case/postProcessing "$CFD"/case/log.*
  of "blockMesh > log.blockMesh 2>&1"
  if [ "$NP" -gt 1 ]; then
    of "decomposePar -force -no-fields > log.decomposeBg 2>&1 && mpirun -np $NP snappyHexMesh -parallel -overwrite > log.snappy 2>&1 \
        && reconstructParMesh -constant -mergeTol 1e-7 > log.reconstructMesh 2>&1 && rm -rf processor*"
  else
    of "snappyHexMesh -overwrite > log.snappy 2>&1"
  fi
  of "topoSet > log.topoSet 2>&1; checkMesh -allGeometry -allTopology > log.checkMesh 2>&1"
  grep -E "cells:|Mesh OK|Failed" "$CFD/case/log.checkMesh" || true
  if [ "${STOP:-}" = mesh ]; then exit 0; fi
fi

if reached solve; then
  stage "solve (simpleFoam, $NP ranks)"
  rm -rf "$CFD"/case/processor* "$CFD"/case/[1-9]* "$CFD"/case/postProcessing "$CFD"/case/log.simpleFoam
  of "decomposePar -force > log.decompose 2>&1 && mpirun -np $NP simpleFoam -parallel > log.simpleFoam 2>&1"
  tail -n 5 "$CFD/case/log.simpleFoam"
fi

if reached post; then
  stage "post-processing (pressure, cut planes, cell centres)"
  rm -rf "$CFD"/case/postProcessing/sets "$CFD"/case/postProcessing/slices "$CFD"/case/postProcessing/ptot_*
  of "mpirun -np $NP postProcess -parallel -latestTime -fields '(U p phi)' -funcs '(totalP ptot_inlet_1 ptot_inlet_2 ptot_inlet_3 ptot_inlet_4 ptot_outlet_1 ptot_outlet_2 ptot_outlet_3 ptot_outlet_4 slices writeCellCentres)' > log.post 2>&1"
fi

if [ "$FROM" = track ]; then
  stage "seeds and derived parameters"
  "$PY" "$CFD/make_case.py" "$QUALITY" --seeds-only
fi
# the speed correction needs the 1D temperature profile (out/loop1d.json, key vessel_profile); the full 1D run needs streamlines.json and comes after
if ! grep -q '"vessel_profile"' "$ROOT/out/loop1d.json" 2>/dev/null; then
  stage "1D model (temperature profile)"
  "$ROOT/model1d/.venv/bin/python" "$ROOT/model1d/loop1d.py" --profile-only
fi
stage "report (streamlines.json, summary.md, PNG)"
"$PY" "$CFD/to_json.py" "$QUALITY"
echo "done"
