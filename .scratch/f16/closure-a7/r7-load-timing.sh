#!/bin/zsh
# R7 closing review, item 3: scene-load wall clock, base 6861463b vs the R7 binary, on TransmissionTest with --rt on (routed RT
# scene, --transmission raster) and on cost-glass-pane (routed-only featured procedural scene, the row-7 shape).  The engine's
# STARTUP line: "first frame submitted X ms after launch | startup pipelines Y ms" (launch -> first frame, the load included).
# One discarded warm-up run per binary and scene, then 3 runs each, alternating base/new.  Inside ONE tools/gpu_lock.py hold.
# Usage: timing_load.sh NEW_BINARY BASE_BINARY OUT_TXT ["SCENE..."]  (scenes: transmission-test-rt cost-glass-pane ras-blended-pane)
set -u
NEW=$1 BASE=$2 OUT=$3
K=/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16/build/khronos-corpus
COMMON=(--render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi ddgi --reflections off --ao off
        --lighting-denoise custom --post --upscaler native --resolution 1920x1080 --frames 8 --warmup 0 --fixed-timestep --offscreen
        --no-ui --no-vsync --transparency on --transmission raster)
typeset -A SCENES
SCENES[transmission-test-rt]="--bench 4 --scene $K/TransmissionTest/glTF/TransmissionTest.gltf --corpus-rig 0,0"
SCENES[cost-glass-pane]="--scene procedural --bench 2 --material-scenario cost-glass-pane"
SCENES[ras-blended-pane]="--scene procedural --bench 2 --material-scenario ras-blended-pane" # BLEND reachable: the routed load still waits for the BLEND forms
echo "load timing $(date '+%F %T') | new $(shasum -a 256 $NEW | cut -c1-8) base $(shasum -a 256 $BASE | cut -c1-8) | load avg $(sysctl -n vm.loadavg)" | tee -a $OUT
for scene in ${=4:-transmission-test-rt cost-glass-pane}; do
  args=(${=SCENES[$scene]})
  for tag in base new; do bin=$NEW; [[ $tag == base ]] && bin=$BASE  # warm-up (OS and Metal caches), reported, not averaged
    line=$($bin $args $COMMON 2>/dev/null | rg -o 'STARTUP first frame submitted [0-9.]+ ms after launch \| startup pipelines [0-9.]+ ms' | tail -1)
    echo "$scene $tag warm-up: ${line#STARTUP }" | tee -a $OUT
  done
  for i in 1 2 3; do
    for tag in base new; do
      bin=$NEW; [[ $tag == base ]] && bin=$BASE
      line=$($bin $args $COMMON 2>/dev/null | rg -o 'STARTUP first frame submitted [0-9.]+ ms after launch \| startup pipelines [0-9.]+ ms' | tail -1)
      echo "$scene $tag run $i: ${line#STARTUP }" | tee -a $OUT
    done
  done
done
echo "load avg after $(sysctl -n vm.loadavg)" | tee -a $OUT
