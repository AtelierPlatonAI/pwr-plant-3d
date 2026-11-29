#!/bin/bash
# One command from plant.json to out/cfd_tower/*.
#   bash cfd_tower/run.sh [coarse|fine]        (default: fine)
#   FROM=geometry|mesh|fields|solve|post|track  resume from a stage (track = Python post-processing only, no Docker)
#   STOP=mesh|fields   stop after a stage
#   NP=24   number of MPI ranks (max 24 on this machine)
#   START_FROM=coarse   (solve stage) map the converged coarse solution onto the fine mesh as initial guess
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TW="$ROOT/cfd_tower"
QUALITY="${1:-fine}"
NP="${NP:-24}"
export NP
FROM="${FROM:-geometry}"
IMAGE=opencfd/openfoam-default:2512
CONTAINER="pwr_tower_$$"
mkdir -p "$ROOT/out/cfd_tower" "$TW/bin"

of() {  # run a command in the OpenFOAM container, in /work/case
  docker run --rm --name "$CONTAINER" --user "$(id -u):$(id -g)" -e HOME=/tmp -e FOAM_USER_APPBIN=/work/bin \
    -e OMPI_MCA_btl_vader_single_copy_mechanism=none -e OMPI_MCA_rmaps_base_oversubscribe=1 \
    -v "$TW:/work" "$IMAGE" \
    bash -c "cd /work/case && source /usr/lib/openfoam/openfoam2512/etc/bashrc && export PATH=/work/bin:\$PATH && $*"
}
trap 'docker rm -f "$CONTAINER" >/dev/null 2>&1 || true' INT TERM
stage() { echo "=== [$(date +%H:%M:%S)] $* ==="; }
order=(geometry mesh fields solve post track)
reached() { local f=0 s; for s in "${order[@]}"; do [ "$s" = "$FROM" ] && f=1; [ "$s" = "$1" ] && return $((1 - f)); done; }

if reached geometry; then
  stage "geometry and case dictionaries ($QUALITY)"
  python3 "$TW/make_case.py" geometry "$QUALITY"
  if [ ! -x "$TW/bin/towerFoam" ] || [ -n "$(find "$TW/solver" -newer "$TW/bin/towerFoam" -type f \( -name '*.H' -o -name '*.C' \) | head -1)" ]; then
    stage "compile towerFoam"
    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$TW:/work" "$IMAGE" \
      bash -c "cd /work/solver/towerFoam && source /usr/lib/openfoam/openfoam2512/etc/bashrc && export FOAM_USER_APPBIN=/work/bin && wmake > /work/solver/wmake.log 2>&1" \
      || { tail -30 "$TW/solver/wmake.log"; exit 1; }
  fi
  [ "${STOP:-}" = geometry ] && exit 0
fi

if reached mesh; then
  stage "mesh"
  cd "$TW/case"
  rm -rf processor* [1-9]* 0 constant/polyMesh postProcessing log.*
  of "blockMesh > log.blockMesh 2>&1"
  of "decomposePar -force -no-fields > log.decomposeBg 2>&1 && mpirun -np $NP snappyHexMesh -parallel -overwrite > log.snappy 2>&1 \
      && reconstructParMesh -constant -mergeTol 1e-7 > log.reconstructMesh 2>&1 && rm -rf processor*"
  of "createBaffles -overwrite > log.createBaffles 2>&1; checkMesh -allGeometry -allTopology > log.checkMesh 2>&1"
  grep -E "cells:|Mesh OK|Failed|Mesh non-orthogonality" log.checkMesh || true
  [ "${STOP:-}" = mesh ] && exit 0
fi

if reached fields; then
  stage "fields (zones, fvOptions, initial atmosphere)"
  cd "$TW/case"
  rm -rf 0 processor* [1-9]*
  mkdir -p 0
  of "postProcess -time 0 -funcs '(writeCellCentres writeCellVolumes)' > log.cellCentres 2>&1"
  python3 "$TW/make_case.py" zones "$QUALITY"
  of "topoSet > log.topoSet 2>&1"
  python3 "$TW/make_case.py" fields "$QUALITY"
  of "setExprFields > log.setExprFields 2>&1"
  rm -f 0/C 0/V 0/Cx 0/Cy 0/Cz
  [ "${STOP:-}" = fields ] && exit 0
fi

if reached solve; then
  stage "solve (towerFoam, $NP ranks)"
  cd "$TW/case"
  rm -rf processor* [1-9]* postProcessing log.towerFoam
  of "decomposePar -force > log.decompose 2>&1"
  # background solver + bounded wait: stop if the process died
  of "mpirun -np $NP towerFoam -parallel > log.towerFoam 2>&1" &
  SP=$!
  while kill -0 "$SP" 2>/dev/null; do sleep 30; done
  wait "$SP" || { tail -30 log.towerFoam; exit 1; }
  tail -n 5 log.towerFoam
fi

if reached post; then
  stage "post-processing fields (cell centres)"
  cd "$TW/case"
  of "mpirun -np $NP postProcess -parallel -latestTime -funcs '(writeCellCentres writeCellVolumes)' > log.post 2>&1"
fi

stage "tracking, plume points, summary, PNG"
python3 "$TW/post.py" "$QUALITY"
echo done
