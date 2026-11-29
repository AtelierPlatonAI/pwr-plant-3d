#!/bin/bash
# One command: plan -> frames (2 Blender instances, Eevee) -> composition + encode -> poster and thumbnail.
#
#   blender/render_video.sh            everything (about 35 min on an RTX 3090)
#   SAMPLES=64 JOBS=2 blender/render_video.sh
#   blender/render_video.sh plan       only the camera plan and its checks
#   blender/render_video.sh check      molecule visibility (wall between camera and molecule)
#   blender/render_video.sh frames     only the raw frames (skips the existing ones)
#   blender/render_video.sh encode     composition + mp4 (needs the raw frames)
#   blender/render_video.sh stills     poster and thumbnail
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${BLENDER:-$HOME/opt/blender-5.2.5-linux-x64/blender}"
SAMPLES="${SAMPLES:-64}"
RAW="$ROOT/out/video/raw"
MODE="${1:-all}"
N="$(python3 -c "import json; print(json.load(open('$ROOT/out/video/plan.json'))['meta']['n'])" 2>/dev/null || echo 1485)"

plan() { python3 "$ROOT/blender/video_plan.py"; }

frames() {
  mkdir -p "$RAW"
  N="$(python3 -c "import json; print(json.load(open('$ROOT/out/video/plan.json'))['meta']['n'])")"
  HALF=$((N / 2))
  pids=()
  for part in "0 $((HALF - 1))" "$HALF $((N - 1))"; do
    set -- $part
    "$BLENDER" -b --factory-startup -P "$ROOT/blender/animate.py" -- --range "$1" "$2" --raw "$RAW" \
        --engine EEVEE --samples "$SAMPLES" --skip-existing > "$ROOT/out/video/render_$1.log" 2>&1 &
    pids+=($!)
  done
  # wait for both, each wait fails if its Blender exited with an error (no waiting on log words)
  rc=0
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ "$rc" = 0 ] || { echo "a Blender instance failed, see out/video/render_*.log"; exit 1; }
  [ "$(ls "$RAW" | grep -c '^raw_')" -ge "$N" ] || { echo "missing frames"; exit 1; }
}

case "$MODE" in
  plan) plan ;;
  check) plan; "$BLENDER" -b --factory-startup -P "$ROOT/blender/animate.py" -- --check ;;
  frames) frames ;;
  encode) python3 "$ROOT/blender/compose.py" --encode ;;
  stills)
    "$BLENDER" -b --factory-startup -P "$ROOT/blender/animate.py" -- --poster "$ROOT/out/video/poster_raw.png" --engine EEVEE --samples 96
    python3 "$ROOT/blender/compose.py" --stills ;;
  all) plan; frames; python3 "$ROOT/blender/compose.py" --encode; "$0" stills ;;
  *) echo "usage: render_video.sh [all|plan|check|frames|encode|stills]"; exit 1 ;;
esac
