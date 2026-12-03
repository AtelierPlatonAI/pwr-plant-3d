#!/bin/bash
# Review package of film v3 (does NOT render the full resolution film): motion strips, key stills every 2 s, contact sheets, 540x675 preview.
#   setsid nohup blender/plant/review_v3.sh > out/video/review_v3.log 2>&1 &
# Every wait is on the Blender process ids.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BLENDER="${BLENDER:-$HOME/opt/blender-5.2.5-linux-x64/blender}"
PLANT="$ROOT/blender/plant"
REV="$ROOT/out/video/review"
[ "$(nvidia-smi --query-gpu=power.limit --format=csv,noheader)" = "280.00 W" ] || { echo "GPU power limit is not 280 W: not rendering"; exit 1; }
python3 "$PLANT/video_plan.py" --quiet
mkdir -p "$REV"

# render_list RAW_DIR SAMPLES PERCENT "f1,f2,..." : two instances, frames split alternately
render_list() {
  local raw="$1" smp="$2" pct="$3" list="$4"
  mkdir -p "$raw"
  local a b
  a="$(echo "$list" | tr ',' '\n' | awk 'NR%2==1' | paste -sd,)"
  b="$(echo "$list" | tr ',' '\n' | awk 'NR%2==0' | paste -sd,)"
  local pids=()
  for part in "$a" "$b"; do
    [ -n "$part" ] || continue
    "$BLENDER" -b --factory-startup -P "$PLANT/animate.py" -- --frames "$part" --raw "$raw" --samples "$smp" --percent "$pct" >> "$REV/render_$(basename "$raw").log" 2>&1 &
    pids+=($!)
  done
  local rc=0
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  return $rc
}

echo "[review_v3] strips $(date +%T)"
render_list "$REV/strips_raw" 32 50 "$(python3 "$PLANT/review.py" list strips)" || { echo "strips failed"; exit 1; }
COMPOSE_W=1080 python3 "$PLANT/review.py" strips
echo "[review_v3] keys $(date +%T)"
render_list "$REV/keys_raw" 32 50 "$(python3 "$PLANT/review.py" list keys2)" || { echo "keys failed"; exit 1; }
COMPOSE_W=1080 python3 "$PLANT/review.py" keysheets2
echo "[review_v3] preview $(date +%T)"
mkdir -p "$REV/preview_raw"
N="$(python3 -c "import json; print(json.load(open('$ROOT/out/video/plan.json'))['meta']['n'])")"
pids=()
for j in 0 1; do
  ( for ((a = j * 100; a < N; a += 200)); do
      b=$((a + 99)); [ "$b" -ge "$N" ] && b=$((N - 1))
      "$BLENDER" -b --factory-startup -P "$PLANT/animate.py" -- --range "$a" "$b" --raw "$REV/preview_raw" --samples 8 --percent 25 --skip-existing
    done ) > "$REV/review_preview_$j.log" 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ "$rc" = 0 ] || { echo "preview render failed"; exit 1; }
COMPOSE_W=540 python3 "$PLANT/review.py" preview
echo "[review_v3] done $(date +%T)"
