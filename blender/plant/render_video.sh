#!/bin/bash
# One command: plan -> camera optimizer -> plan -> frames (2 Blender instances, Eevee) -> composition + encode -> poster and thumbnail.
#
#   blender/plant/render_video.sh            everything
#   SAMPLES=64 JOBS=2 blender/plant/render_video.sh
#   blender/plant/render_video.sh plan       only the camera plan (uses out/video/cam_adjust.json when it exists)
#   blender/plant/render_video.sh optimize   candidate cameras tested by ray casts, writes out/video/cam_adjust.json, then re-plans
#   blender/plant/render_video.sh check      molecule hidden by a wall? (writes out/video/occlusion.json)
#   blender/plant/render_video.sh frames     only the raw frames (skips the existing ones)
#   blender/plant/render_video.sh encode     composition + mp4 (needs the raw frames)
#   blender/plant/render_video.sh keystills  key moments as stills (out/video/stills/); KEY_ONLY=street,fission renders only those
#   blender/plant/render_video.sh stills     poster and thumbnail
#   blender/plant/render_video.sh v2tests    film v2 phase 1: test images of the new visual elements (out/video/v2_tests/, contact.png)
#   blender/plant/render_video.sh review_camera|review_keys|review_strips|review_preview   review package (out/video/review/, v2_camera_report.md)
# Every wait checks that the Blender processes are alive (wait on the pids, never on a word in a log).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BLENDER="${BLENDER:-$HOME/opt/blender-5.2.5-linux-x64/blender}"
SAMPLES="${SAMPLES:-64}"
JOBS="${JOBS:-2}"
RAW="$ROOT/out/video/raw"
MODE="${1:-all}"
PLANT="$ROOT/blender/plant"

plan() { python3 "$PLANT/video_plan.py" "$@"; }

gpu_check() { [ "$(nvidia-smi --query-gpu=power.limit --format=csv,noheader)" = "280.00 W" ] || { echo "GPU power limit is not 280 W: not rendering"; exit 1; }; }

frames() {
  mkdir -p "$RAW"
  N="$(python3 -c "import json; print(json.load(open('$ROOT/out/video/plan.json'))['meta']['n'])")"
  pids=()
  for ((j = 0; j < JOBS; j++)); do
    # interleaved chunks of 100 frames so that the slow parts are shared between the instances
    list=""
    for ((a = j * 100; a < N; a += JOBS * 100)); do
      b=$((a + 99)); [ "$b" -ge "$N" ] && b=$((N - 1))
      list="$list $a:$b"
    done
    ( for r in $list; do
        "$BLENDER" -b --factory-startup -P "$PLANT/animate.py" -- --range "${r%%:*}" "${r##*:}" --raw "$RAW" --samples "$SAMPLES" --skip-existing
      done ) > "$ROOT/out/video/render_$j.log" 2>&1 &
    pids+=($!)
  done
  rc=0
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ "$rc" = 0 ] || { echo "a Blender instance failed, see out/video/render_*.log"; exit 1; }
  [ "$(ls "$RAW" | grep -c '^raw_')" -ge "$N" ] || { echo "missing frames"; exit 1; }
}

case "$MODE" in
  plan) plan ;;
  optimize)
    plan --quiet --no-adjust
    "$BLENDER" -b --factory-startup -P "$PLANT/animate.py" -- --optimize
    plan ;;
  check) plan --quiet; "$BLENDER" -b --factory-startup -P "$PLANT/animate.py" -- --check ;;
  frames) frames ;;
  encode) python3 "$PLANT/compose.py" --encode ;;
  keystills)   # the key moments of w_video.md at 2160x2700, composed to out/video/stills/NAME.png (1080x1350)
    plan --quiet
    FR="$(python3 -c "import json; m=json.load(open('$ROOT/out/video/plan.json'))['meta']; only=[x for x in '${KEY_ONLY:-}'.split(',') if x]; print(','.join(str(int(round(t*30))) for n,t in m['key_stills'].items() if not only or n in only))")"
    "$BLENDER" -b --factory-startup -P "$PLANT/animate.py" -- --frames "$FR" --raw "$ROOT/out/video/stills_raw" --samples "$SAMPLES" ${STILLS_ARGS:-}
    KEY_ONLY="${KEY_ONLY:-}" python3 "$PLANT/compose.py" --key-stills ;;
  v2tests)   # H2O crowd, heat waves, circuit loops, 1D moments, CFD moments; every wait is on the Blender process itself
    [ "$(nvidia-smi --query-gpu=power.limit --format=csv,noheader)" = "280.00 W" ] || { echo "GPU power limit is not 280 W: not rendering"; exit 1; }
    plan --quiet
    "$BLENDER" -b --factory-startup -P "$PLANT/animate.py" -- --v2 "${V2_ONLY:-subchannel,relay1,wide2,fuel1d,hp1d,vessel_mesh,vessel_field,tower_mesh,tower_field,follow}" --samples "$SAMPLES"
    python3 "$PLANT/compose.py" --tests all ;;
  review_camera)   # wall ray casts (CPU) then the camera report out/video/v2_camera_report.md
    plan --quiet
    "$BLENDER" -b --factory-startup -P "$PLANT/animate.py" -- --walls
    "$BLENDER" -b --factory-startup -P "$PLANT/animate.py" -- --crowd-check
    plan --report ;;
  review_keys)     # one key still every 2 s: 2160x2700 render, composed, downscaled to 1080x1350, contact sheets
    gpu_check; plan --quiet
    FR="$(python3 "$PLANT/review.py" list keys)"
    "$BLENDER" -b --factory-startup -P "$PLANT/animate.py" -- --frames "$FR" --raw "$ROOT/out/video/stills_raw" --samples "$SAMPLES"
    python3 "$PLANT/compose.py" --key-stills
    python3 "$PLANT/review.py" keysheets ;;
  review_strips)   # motion strips (8 frames, one every 4): CFD moments, 1D moments, relays, transitions; rendered at 1080x1350
    gpu_check; plan --quiet
    FR="$(python3 "$PLANT/review.py" list strips)"
    "$BLENDER" -b --factory-startup -P "$PLANT/animate.py" -- --frames "$FR" --raw "$ROOT/out/video/review/strips_raw" --samples "${STRIP_SAMPLES:-32}" --percent 50
    COMPOSE_W=1080 python3 "$PLANT/review.py" strips ;;
  review_preview)  # low-res preview of the whole film: 540x675, few samples, two Blender instances
    gpu_check; plan --quiet
    mkdir -p "$ROOT/out/video/review/preview_raw"
    N="$(python3 -c "import json; print(json.load(open('$ROOT/out/video/plan.json'))['meta']['n'])")"
    pids=()
    for ((j = 0; j < JOBS; j++)); do
      ( for ((a = j * 100; a < N; a += JOBS * 100)); do
          b=$((a + 99)); [ "$b" -ge "$N" ] && b=$((N - 1))
          "$BLENDER" -b --factory-startup -P "$PLANT/animate.py" -- --range "$a" "$b" --raw "$ROOT/out/video/review/preview_raw" --samples "${PREVIEW_SAMPLES:-8}" --percent 25 --skip-existing
        done ) > "$ROOT/out/video/review_preview_$j.log" 2>&1 &
      pids+=($!)
    done
    rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
    [ "$rc" = 0 ] || { echo "a Blender instance failed"; exit 1; }
    COMPOSE_W=540 python3 "$PLANT/review.py" preview ;;
  stills)
    "$BLENDER" -b --factory-startup -P "$PLANT/animate.py" -- --poster "$ROOT/out/video/poster_raw.png" --samples 96
    python3 "$PLANT/compose.py" --stills ;;
  all) plan --quiet --no-adjust; "$BLENDER" -b --factory-startup -P "$PLANT/animate.py" -- --optimize; plan; frames
       python3 "$PLANT/compose.py" --encode; "$0" stills ;;
  *) echo "usage: render_video.sh [keystills|all|plan|optimize|check|frames|encode|stills]"; exit 1 ;;
esac
