#!/bin/zsh
# F16.46 (WP UNION): the union-change rigs, one rig per call, judged by union_rig_verdict.py (r7_rig_verdict.py's hold judge plus the
# union evidence).  Inside ONE tools/gpu_lock.py hold (the caller).
#   Usage: [MTL_SHADER_VALIDATION=1] union-rigs.sh BINARY OUTDIR RIG [--no-pipeline-archive]
# Every launch: SDL_MAC_BACKGROUND_APP=1 SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0.  r7-rigs.sh's lit hold preset (HB) and forced overflow.
# Decision D1 (as r7-rigs.sh): a shader-validated rig (sheen-new*, tt-new*, trans-new*) is called with MTL_SHADER_VALIDATION=1 in its environment and
# the 4th argument --no-pipeline-archive (so its battery step's words show both and declare async); shrink* without either.  A mismatch
# exits 3 ("UNION-RIG REFUSED"), and run() refuses any launch under shader validation without --no-pipeline-archive.
#
#   sheen-new / -d3 / -control   route-toggle/hold=sheen-new: the pane blended with SHEEN, new to the union (a held delta that grows the
#                                union).  API + shader validation, --no-pipeline-archive, asynchronous compiles (decision D1: the gate is
#                                exercised only by pipelines that become final late).  -d3: --debug-pipeline-delay 3 (MIN_HELD 3).
#                                -control: --debug-transparency-corrupt union-unwaited (nothing prewarmed, nothing waited for, no last
#                                final serve: the engine half off; SceneStore's half stays) -- must bind a fallback at or after the edit.
#   tt-new / -d3 / -control      route-toggle/hold=tt-new: the slab's library material gains transmission and per-slot texture transforms,
#                                the texture-transform marker new to the union.  As sheen-new.
#   trans-new / -owner-delay / -owner-delay-control
#                                review round 2 (D2): route-toggle/hold=trans-new: nothing blended or transmissive at the load; the
#                                slab's library material becomes blended glass with transmission, so TRANSMISSION and the first blended
#                                casters are new to the union: the owners' term waits for the transmission-dependent kernels
#                                (shadow_temporal, shadow_sun_rt).  -owner-delay also judges that both were waited for (TRANSMISSION=3:
#                                the UNION-GATE lines' transmission-waiting mask).  As sheen-new otherwise.
#   shrink / -control            route-toggle/hold=shrink: sheen's layout; the edit first removes the unused carrier's SHEEN (an opaque
#                                library edit, never held: the union shrinks), then sheen's held pane edit, whose release grows it back.
#                                API validation only, WITH the pipeline archive (the load's pipelines are archive hits: no all-lobes
#                                reference was ever requested, so the shrunk frames show what serves a smaller union).  -control:
#                                union-unwaited (the last final serve off) -- must bind a fallback at or after the edit.
#   never-sheen-new / never-own / never-fwd-sheen-new
#                                review round 3 (L1): no Transparency module (--transparency off on HB's path without the forced overflow;
#                                -fwd: the legacy forward path, no --post), so BLEND never arrives (SceneStore::setBlendNeverArrives):
#                                route-toggle/hold=sheen-new (SHEEN new to the union) and hold=own (an own blended record) apply their
#                                non-BLEND part on the edit frame, nothing held (union_never_verdict.py KIND never; ADDED the bits the
#                                edit brings).  API validation only, WITH the pipeline archive.
#   flex-csm                     review round 3 (LIT): --shadows csm (no RT) with --debug-flexible-pipelines, route-toggle/hold=sheen: the
#                                BLEND gate's terms accept a pipeline usable under fallbackOnly (the CSM transmittance pipelines stay
#                                flexible for the run), so the held edit applies (KIND lit).  API validation only, WITH the archive.
# Every judged run follows a warm pass of the identical command (the Metal compiler cache never decides a verdict).
# Last line "UNION-RIG <RIG> GREEN | FAILS-AS-REQUIRED | RED"; exit 0 when the rig met its expectation.
set -u
(( $# == 3 || $# == 4 )) || { echo "usage: [MTL_SHADER_VALIDATION=1] union-rigs.sh BINARY OUTDIR RIG [--no-pipeline-archive]"; exit 2; }
BIN=$1 OUT=$2 RIG=$3 DECL=${4:-}
[[ -z $DECL || $DECL == --no-pipeline-archive ]] || { echo "usage: the 4th argument is --no-pipeline-archive (got $DECL)"; exit 2; }
case $RIG in
  shrink|shrink-control|never-*|flex-csm) SV=0;;
  *) SV=1;;
esac
if (( SV )); then
  [[ $DECL == --no-pipeline-archive && ${MTL_SHADER_VALIDATION:-} == 1 ]] || {
    echo "UNION-RIG REFUSED $RIG: a shader-validated rig is called with MTL_SHADER_VALIDATION=1 and --no-pipeline-archive (decision D1)"; exit 3; }
else
  [[ -z $DECL && ${MTL_SHADER_VALIDATION:-} != 1 ]] || {
    echo "UNION-RIG REFUSED $RIG: runs without shader validation; called without MTL_SHADER_VALIDATION=1 and --no-pipeline-archive (decision D1)"; exit 3; }
fi
HERE=${0:A:h}
mkdir -p $OUT
HB=(--scene procedural --bench 2 --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi ddgi
    --gi-grid 16x8x16 --gi-rays 64 --reflections off --ao off --lighting-denoise custom --post --upscaler native --resolution 1280x720
    --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --transparency on --transmission auto
    --material-toggle-every 30 --frames 200 --warmup 20 --debug-gpu-scene 10 --offscreen --debug-meshlets 1 --debug-meshlets-corrupt count)
# Review round 3: HB's path without the forced overflow (exit 0), the legacy forward path, and the CSM path without RT.
HB0=(--scene procedural --bench 2 --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi ddgi
     --gi-grid 16x8x16 --gi-rays 64 --reflections off --ao off --lighting-denoise custom --post --upscaler native --resolution 1280x720
     --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --transmission auto
     --material-toggle-every 30 --frames 200 --warmup 20 --debug-gpu-scene 10 --offscreen)
FW=(--scene procedural --bench 2 --render-path forward --geometry-path mesh --rt off --shadows off --lighting legacy --gi off --reflections off --lighting-denoise off --legacy-environment
    --ao off --resolution 1280x720 --fixed-timestep --no-ui --no-vsync --transmission auto
    --material-toggle-every 30 --frames 200 --warmup 20 --debug-gpu-scene 10 --offscreen)
NTC=(--scene procedural --bench 2 --render-path visibility --geometry-path mesh --resolution 1280x720 --rt off --shadows csm --lighting legacy
     --gi off --reflections off --ao off --lighting-denoise custom --post --upscaler native --transmission auto --transparency on
     --fixed-timestep --no-ui --no-vsync --offscreen --material-toggle-every 30 --frames 200 --warmup 0)
BG=(SDL_MAC_BACKGROUND_APP=1 SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0)
VAL=($BG MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER_WARNING_MODE=nslog PHOSPHOR_TRACE_FALLBACK_USE=1)
API=(-u MTL_SHADER_VALIDATION $BG MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_WARNING_MODE=nslog PHOSPHOR_TRACE_FALLBACK_USE=1)
NPA=(--no-pipeline-archive)
CTRL=(--debug-transparency-corrupt union-unwaited)
OD=12 # the owner-delay rigs: the union-keyed owners' pipelines publish 12 frame drains late (the BLEND forms are not delayed)
ODA=(--debug-pipeline-delay $OD --debug-pipeline-delay-scope union)
run() { # TAG EXPECT MOVE COMMAND...: the warm pass, then the judged run and its judge (MIN_HELD, DELAYED, OWNER_DELAY, TRANSMISSION)
  local tag=$1 expect=$2 move=$3; shift 3
  local w sv=0 npa=0 unset_sv=0
  [[ ${MTL_SHADER_VALIDATION:-} == 1 ]] && sv=1
  for w in "$@"; do [[ $w == MTL_SHADER_VALIDATION=1 ]] && sv=1; [[ $w == --no-pipeline-archive ]] && npa=1; done
  for (( w = 1; w < $#; ++w )); do [[ ${@[w]} == -u && ${@[w+1]} == MTL_SHADER_VALIDATION ]] && unset_sv=1; done
  (( unset_sv )) && sv=0
  (( sv && !npa )) && { echo "UNION-RIG REFUSED $RIG: shader validation without --no-pipeline-archive (decision D1)"; exit 3; }
  "$@" --report $OUT/$tag-warm.json > $OUT/$tag-warm.log 2>&1
  echo "$tag warm pass: rc $?"
  "$@" --report $OUT/$tag.json > $OUT/$tag.log 2>&1; local rc=$?
  python3 -I $HERE/union_rig_verdict.py $tag $expect $move $rc $OUT/$tag.log $OUT/$tag.json ${MIN_HELD:-1} ${DELAYED:-0} ${OWNER_DELAY:-0} ${TRANSMISSION:-0}
}
run_never() { # TAG KIND EXPECT ADDED COMMAND...: the warm pass, then the judged run and union_never_verdict.py (review round 3)
  local tag=$1 kind=$2 expect=$3 added=$4; shift 4
  "$@" --report $OUT/$tag-warm.json > $OUT/$tag-warm.log 2>&1
  echo "$tag warm pass: rc $?"
  "$@" --report $OUT/$tag.json > $OUT/$tag.log 2>&1; local rc=$?
  python3 -I $HERE/union_never_verdict.py $kind $tag $expect $rc $OUT/$tag.log $OUT/$tag.json $added
}
ok=1
case $RIG in
  sheen-new) run U-sheen-new pass grow env $VAL $BIN $HB $NPA --material-scenario route-toggle/hold=sheen-new || ok=0;;
  sheen-new-d3) MIN_HELD=3 DELAYED=1 run U3-sheen-new pass grow env $VAL $BIN $HB $NPA --debug-pipeline-delay 3 --material-scenario route-toggle/hold=sheen-new || ok=0;;
  sheen-new-control) run UC-sheen-new fail grow env $VAL $BIN $HB $NPA $CTRL --material-scenario route-toggle/hold=sheen-new || ok=0;;
  tt-new) run U-tt-new pass grow env $VAL $BIN $HB $NPA --material-scenario route-toggle/hold=tt-new || ok=0;;
  tt-new-d3) MIN_HELD=3 DELAYED=1 run U3-tt-new pass grow env $VAL $BIN $HB $NPA --debug-pipeline-delay 3 --material-scenario route-toggle/hold=tt-new || ok=0;;
  tt-new-control) run UC-tt-new fail grow env $VAL $BIN $HB $NPA $CTRL --material-scenario route-toggle/hold=tt-new || ok=0;;
  sheen-new-owner-delay) MIN_HELD=$OD DELAYED=1 OWNER_DELAY=$OD run UO-sheen-new pass grow env $VAL $BIN $HB $NPA $ODA --material-scenario route-toggle/hold=sheen-new || ok=0;;
  sheen-new-owner-delay-control) DELAYED=1 OWNER_DELAY=$OD run UOC-sheen-new fail grow env $VAL $BIN $HB $NPA $ODA $CTRL --material-scenario route-toggle/hold=sheen-new || ok=0;;
  tt-new-owner-delay) MIN_HELD=$OD DELAYED=1 OWNER_DELAY=$OD run UO-tt-new pass grow env $VAL $BIN $HB $NPA $ODA --material-scenario route-toggle/hold=tt-new || ok=0;;
  tt-new-owner-delay-control) DELAYED=1 OWNER_DELAY=$OD run UOC-tt-new fail grow env $VAL $BIN $HB $NPA $ODA $CTRL --material-scenario route-toggle/hold=tt-new || ok=0;;
  trans-new) run U-trans-new pass grow env $VAL $BIN $HB $NPA --material-scenario route-toggle/hold=trans-new || ok=0;;
  trans-new-owner-delay) MIN_HELD=$OD DELAYED=1 OWNER_DELAY=$OD TRANSMISSION=3 run UO-trans-new pass grow env $VAL $BIN $HB $NPA $ODA --material-scenario route-toggle/hold=trans-new || ok=0;;
  trans-new-owner-delay-control) DELAYED=1 OWNER_DELAY=$OD run UOC-trans-new fail grow env $VAL $BIN $HB $NPA $ODA $CTRL --material-scenario route-toggle/hold=trans-new || ok=0;;
  shrink) run U-shrink pass shrink env $API $BIN $HB --material-scenario route-toggle/hold=shrink || ok=0;;
  shrink-control) run UC-shrink fail shrink env $API $BIN $HB $CTRL --material-scenario route-toggle/hold=shrink || ok=0;;
  never-sheen-new) run_never U-never-sheen-new never pass 0x4 env $API $BIN $HB0 --transparency off --material-scenario route-toggle/hold=sheen-new || ok=0;;
  never-own) run_never U-never-own never pass 0x0 env $API $BIN $HB0 --transparency off --material-scenario route-toggle/hold=own || ok=0;;
  never-fwd-sheen-new) run_never U-never-fwd-sheen-new never pass 0x4 env $API $BIN $FW --material-scenario route-toggle/hold=sheen-new || ok=0;;
  flex-csm) run_never U-flex-csm lit pass 0x0 env $API $BIN $NTC --debug-flexible-pipelines --material-scenario route-toggle/hold=sheen || ok=0;;
  *) echo "unknown rig $RIG"; exit 2;;
esac
case $RIG in
  *-control) (( ok )) && echo "UNION-RIG $RIG FAILS-AS-REQUIRED" || echo "UNION-RIG $RIG RED: the control did not fail";;
  *) (( ok )) && echo "UNION-RIG $RIG GREEN" || echo "UNION-RIG $RIG RED";;
esac
(( ok )) && exit 0 || exit 1
