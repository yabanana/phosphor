#!/bin/zsh
# F16.46 (WP UNION): the union-change rigs, one rig per call, judged by union_rig_verdict.py (r7_rig_verdict.py's hold judge plus the
# union evidence).  Inside ONE tools/gpu_lock.py hold (the caller).  Usage: union-rigs.sh BINARY OUTDIR RIG
# Every launch: SDL_MAC_BACKGROUND_APP=1 SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0.  r7-rigs.sh's lit hold preset (HB) and forced overflow.
#
#   sheen-new / -d3 / -control   route-toggle/hold=sheen-new: the pane blended with SHEEN, new to the union (a held delta that grows the
#                                union).  API + shader validation, --no-pipeline-archive, asynchronous compiles (decision D1: the gate is
#                                exercised only by pipelines that become final late).  -d3: --debug-pipeline-delay 3 (MIN_HELD 3).
#                                -control: --debug-transparency-corrupt union-unwaited (nothing prewarmed, nothing waited for, no last
#                                final serve: the state before WP UNION) -- must bind a fallback at or after the edit.
#   tt-new / -control            route-toggle/hold=tt-new: the slab's library material gains transmission and per-slot texture transforms,
#                                the texture-transform marker new to the union.  As sheen-new.
#   shrink / -control            route-toggle/hold=shrink: sheen's layout; the edit first removes the unused carrier's SHEEN (an opaque
#                                library edit, never held: the union shrinks), then sheen's held pane edit, whose release grows it back.
#                                API validation only, WITH the pipeline archive (the load's pipelines are archive hits: no all-lobes
#                                reference was ever requested, so the shrunk frames show what serves a smaller union).  -control:
#                                union-unwaited (the last final serve off) -- must bind a fallback at or after the edit.
# Every judged run follows a warm pass of the identical command (the Metal compiler cache never decides a verdict).
# Last line "UNION-RIG <RIG> GREEN | FAILS-AS-REQUIRED | RED"; exit 0 when the rig met its expectation.
set -u
(( $# == 3 )) || { echo "usage: union-rigs.sh BINARY OUTDIR RIG"; exit 2; }
BIN=$1 OUT=$2 RIG=$3
HERE=${0:A:h}
mkdir -p $OUT
HB=(--scene procedural --bench 2 --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi ddgi
    --gi-grid 16x8x16 --gi-rays 64 --reflections off --ao off --lighting-denoise custom --post --upscaler native --resolution 1280x720
    --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --transparency on --transmission auto
    --material-toggle-every 30 --frames 200 --warmup 20 --debug-gpu-scene 10 --offscreen --debug-meshlets 1 --debug-meshlets-corrupt count)
BG=(SDL_MAC_BACKGROUND_APP=1 SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0)
VAL=($BG MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER_WARNING_MODE=nslog PHOSPHOR_TRACE_FALLBACK_USE=1)
API=(-u MTL_SHADER_VALIDATION $BG MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_WARNING_MODE=nslog PHOSPHOR_TRACE_FALLBACK_USE=1)
NPA=(--no-pipeline-archive)
CTRL=(--debug-transparency-corrupt union-unwaited)
run() { # TAG EXPECT MOVE COMMAND...: the warm pass, then the judged run and its judge (MIN_HELD, DELAYED from the environment)
  local tag=$1 expect=$2 move=$3; shift 3
  local w sv=0 npa=0
  for w in "$@"; do [[ $w == MTL_SHADER_VALIDATION=1 ]] && sv=1; [[ $w == --no-pipeline-archive ]] && npa=1; done
  (( sv && !npa )) && { echo "UNION-RIG REFUSED $RIG: shader validation without --no-pipeline-archive (decision D1)"; exit 3; }
  "$@" --report $OUT/$tag-warm.json > $OUT/$tag-warm.log 2>&1
  echo "$tag warm pass: rc $?"
  "$@" --report $OUT/$tag.json > $OUT/$tag.log 2>&1; local rc=$?
  python3 -I $HERE/union_rig_verdict.py $tag $expect $move $rc $OUT/$tag.log $OUT/$tag.json ${MIN_HELD:-1} ${DELAYED:-0}
}
ok=1
case $RIG in
  sheen-new) run U-sheen-new pass grow env $VAL $BIN $HB $NPA --material-scenario route-toggle/hold=sheen-new || ok=0;;
  sheen-new-d3) MIN_HELD=3 DELAYED=1 run U3-sheen-new pass grow env $VAL $BIN $HB $NPA --debug-pipeline-delay 3 --material-scenario route-toggle/hold=sheen-new || ok=0;;
  sheen-new-control) run UC-sheen-new fail grow env $VAL $BIN $HB $NPA $CTRL --material-scenario route-toggle/hold=sheen-new || ok=0;;
  tt-new) run U-tt-new pass grow env $VAL $BIN $HB $NPA --material-scenario route-toggle/hold=tt-new || ok=0;;
  tt-new-control) run UC-tt-new fail grow env $VAL $BIN $HB $NPA $CTRL --material-scenario route-toggle/hold=tt-new || ok=0;;
  shrink) run U-shrink pass shrink env $API $BIN $HB --material-scenario route-toggle/hold=shrink || ok=0;;
  shrink-control) run UC-shrink fail shrink env $API $BIN $HB $CTRL --material-scenario route-toggle/hold=shrink || ok=0;;
  *) echo "unknown rig $RIG"; exit 2;;
esac
case $RIG in
  *-control) (( ok )) && echo "UNION-RIG $RIG FAILS-AS-REQUIRED" || echo "UNION-RIG $RIG RED: the control did not fail";;
  *) (( ok )) && echo "UNION-RIG $RIG GREEN" || echo "UNION-RIG $RIG RED";;
esac
(( ok )) && exit 0 || exit 1
