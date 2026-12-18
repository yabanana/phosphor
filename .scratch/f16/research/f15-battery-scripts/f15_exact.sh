#!/bin/zsh
# F15 ticket 01 exactness captures: F13 lighting paths, API validation only (no shader
# validation: F14.4 instrumentation defect), fixed timestep, linear PFM + PNG.
# usage: f15_exact.sh BUILD_DIR OUTDIR
set -e
B=$1; O=$2; mkdir -p $O
APP=$B/phosphor
SPONZA=/Users/danielsan/Documents/phosphor/assets/sponza/Sponza.gltf
COMMON=(--fixed-timestep --offscreen --no-ui --no-vsync --no-gpu-timing --render-path visibility)
typeset -A CASE
CASE[sponza-d2]="--scene $SPONZA --bench 4 --geometry-path mesh --rt on --shadows rt --lighting restir --gi ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections rt --ao rtao --lighting-denoise custom --atmosphere on --fog on --clouds on --post --upscaler native --temporal-script --resolution 1280x720 --day-length 64 --warmup 48 --frames 1"
CASE[cornell-restir]="--bench 6 --rt on --shadows rt --lighting restir --gi ddgi --reflections rt --ao rtao --lighting-denoise custom --resolution 960x540 --warmup 48 --frames 1"
CASE[cornell-clustered-ssr]="--bench 6 --rt on --lighting clustered --gi cache --reflections ssr --ao gtao --resolution 960x540 --warmup 48 --frames 1"
CASE[manylights-restir]="--bench 5 --rt on --lighting restir --reflections probes --resolution 960x540 --warmup 48 --frames 1"
CASE[grid-sky]="--bench 2 --atmosphere on --fog on --clouds on --start-hour 15.5 --resolution 960x540 --warmup 48 --frames 1"
for k in ${(k)CASE}; do
  pgrep -x phosphor >/dev/null && { echo "another phosphor running"; exit 3; }
  env -u MTL_SHADER_VALIDATION MTL_DEBUG_LAYER=1 $APP ${=CASE[$k]} $COMMON ${=EXTRA:-} --capture $O/$k.png --capture-linear $O/$k.pfm > $O/$k.log 2>&1 || { echo "$k FAILED (exit $?)"; tail -3 $O/$k.log; continue; }
  echo "$k ok $(grep -c -iE 'validation|error' $O/$k.log) err-lines; $(tail -1 $O/$k.log)"
done
