#!/bin/zsh
# R7 residual: the pipeline requests of route-toggle/hold=K that the committed archive lacks, and those of the plain BLEND-only rig
# (route-toggle/solo=1) for comparison.  Per scenario: one archive run without validation layers (the "Pipeline archive miss" lines)
# and one --harvest-pipelines run, normalised and filtered (--constant 28 --skip-present).  Inside ONE gpu_lock hold (the caller).
# Usage: hold_harvest.zsh BIN OUT
set -u
BIN=$1 OUT=$2
W=/Users/danielsan/Documents/phosphor/.claude/worktrees/agent-acb8f80866a1d8b32
mkdir -p $OUT
BASE=(--scene procedural --bench 2 --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi ddgi
      --gi-grid 16x8x16 --gi-rays 64 --reflections off --ao off --lighting-denoise custom --post --upscaler native --resolution 1280x720
      --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --transparency on --transmission auto
      --material-toggle-every 30 --frames 200 --warmup 20 --offscreen --debug-meshlets 1 --debug-meshlets-corrupt count)
for k in solo trans liquid thick spawn own move rebuild; do
  if [[ $k == solo ]]; then sc=route-toggle/solo=1; else sc=route-toggle/hold=$k; fi
  env -u MTL_DEBUG_LAYER -u MTL_SHADER_VALIDATION $BIN $BASE --material-scenario $sc > $OUT/$k-arch.log 2>&1
  echo "$k arch rc $? | misses $(grep -c 'Pipeline archive miss' $OUT/$k-arch.log) | requested $(grep -c 'Pipeline requested' $OUT/$k-arch.log)"
  env -u MTL_DEBUG_LAYER -u MTL_SHADER_VALIDATION $BIN $BASE --material-scenario $sc --harvest-pipelines $OUT/$k-raw.mtl4-json > $OUT/$k-harv.log 2>&1
  echo "$k harvest rc $?"
done
