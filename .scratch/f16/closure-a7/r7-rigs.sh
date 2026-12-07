#!/bin/zsh
# R7 (closure attempt 7): the overflow-skip and BLEND-reachability rigs of the R7 report, one rig per call, judged by r7_rig_verdict.py.
# Inside ONE tools/gpu_lock.py hold (the caller).  Usage: r7-rigs.sh BINARY OUTDIR RIG
#   solo-vo / solo-vn / solo-ao   route-toggle/blend=1/solo=1: API + shader validation with forced overflow / without / archive (no
#                                 validation layers) with forced overflow: verdict PASS (none without overflow), 0 misses, drawn holds,
#                                 fallbacks, 0 measured fallback draws.
#   solo-vc                       solo-vo + --debug-transparency-corrupt no-full-twins: must FAIL (verdict FAIL + OVERFLOW-SKIP FAIL line).
#   late-lit                      route-toggle/late=1, lit (RT shadows, ReSTIR, DDGI: the three overflow-skip owners), forced overflow, no
#                                 archive (asynchronous compiles), API + shader validation: no miss, no skipped draw, the BLEND add held.
#                                 500 frames: a cold compile cache (first run after a shader change) kept feature-pipeline fallbacks
#                                 to frame 177 of 200 on 09805ce5, and the gate holds the add until its pipelines are final.
#   late-lit-control              late-lit + blend-gate-off (gate open, no run-time TRANSPARENCY_BLEND requests): the un-routing
#                                 frame requests the forms itself and must miss or skip.
#   late-identity                 non-temporal (tools/f16_raster_toggle_check.py's APP), forced overflow, no archive, API validation:
#                                 late=1 judged as late-lit, late=1/declared=1 as the reference, HDR frame 239 byte-identical (cmp).
#   late-control                  late-identity's late=1 + blend-gate-off (as late-lit-control): must miss or skip.
# Last line "R7-RIG <RIG> GREEN | FAILS-AS-REQUIRED | RED"; exit 0 when the rig met its expectation, 1 otherwise, 2 usage.
set -u
(( $# == 3 )) || { echo "usage: r7-rigs.sh BINARY OUTDIR RIG"; exit 2; }
BIN=$1 OUT=$2 RIG=$3
HERE=${0:A:h}
mkdir -p $OUT
SOLO=(--scene procedural --bench 2 --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi ddgi
      --gi-grid 16x8x16 --gi-rays 64 --reflections off --ao off --lighting-denoise custom --post --upscaler native --resolution 1280x720
      --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --transparency on --transmission auto
      --material-scenario route-toggle/blend=1/solo=1 --material-toggle-every 30 --frames 200 --warmup 20 --debug-gpu-scene 10 --offscreen)
LIT=(--scene procedural --bench 2 --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi ddgi
     --gi-grid 16x8x16 --gi-rays 64 --reflections off --ao off --lighting-denoise custom --post --upscaler native --resolution 1280x720
     --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --transparency on --transmission auto --material-scenario route-toggle/late=1
     --material-toggle-every 30 --frames 500 --warmup 0 --debug-gpu-scene 10 --offscreen --no-pipeline-archive)
NT=(--scene procedural --bench 2 --render-path visibility --geometry-path mesh --resolution 1280x720 --rt off --shadows off --lighting legacy
    --gi off --reflections off --ao off --lighting-denoise custom --post --upscaler native --transmission auto --transparency on
    --fixed-timestep --no-ui --no-vsync --offscreen --no-pipeline-archive --material-toggle-every 20 --frames 240 --warmup 0)
OVF=(--debug-meshlets 1 --debug-meshlets-corrupt count)
VAL=(MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER_WARNING_MODE=nslog PHOSPHOR_TRACE_FALLBACK_USE=1)
API=(MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_WARNING_MODE=nslog PHOSPHOR_TRACE_FALLBACK_USE=1)
ARCH=(-u MTL_DEBUG_LAYER -u MTL_SHADER_VALIDATION PHOSPHOR_TRACE_FALLBACK_USE=1)
run() { # KIND TAG EXPECT COMMAND...: one engine run and its judge; returns the judge's status
  local kind=$1 tag=$2 expect=$3; shift 3
  "$@" --report $OUT/$tag.json > $OUT/$tag.log 2>&1; local rc=$?
  python3 -I $HERE/r7_rig_verdict.py $kind $tag $expect $rc $OUT/$tag.log $OUT/$tag.json
}
ok=1
case $RIG in
  solo-vo) run solo VO pass env $VAL $BIN $SOLO $OVF || ok=0;;
  solo-vn) run solo VN pass env $VAL $BIN $SOLO || ok=0;;
  solo-ao) run solo AO pass env $ARCH $BIN $SOLO $OVF || ok=0;;
  solo-vc) run solo VC fail env $VAL $BIN $SOLO $OVF --debug-transparency-corrupt no-full-twins || ok=0;;
  late-lit) run late LA pass env $VAL $BIN $LIT $OVF || ok=0;;
  late-lit-control) run late LC fail env $VAL $BIN $LIT $OVF --debug-transparency-corrupt blend-gate-off || ok=0;;
  late-identity)
    rm -f $OUT/nl.pfm $OUT/nd.pfm
    run late NL pass env $API $BIN $NT $OVF --material-scenario route-toggle/late=1 --capture-linear $OUT/nl.pfm --capture-linear-frame 239 || ok=0
    run late ND ref env $API $BIN $NT $OVF --material-scenario route-toggle/late=1/declared=1 --capture-linear $OUT/nd.pfm --capture-linear-frame 239 || ok=0
    if [[ -s $OUT/nl.pfm && -s $OUT/nd.pfm ]] && cmp -s $OUT/nl.pfm $OUT/nd.pfm; then echo "frame 239 HDR: late=1 and late=1/declared=1 byte-identical"
    else echo "frame 239 HDR: late=1 and late=1/declared=1 DIFFER (or a capture is missing)"; ok=0; fi
    rm -f $OUT/nl.pfm $OUT/nd.pfm;;
  late-control) run late NC fail env $API $BIN $NT $OVF --material-scenario route-toggle/late=1 --debug-transparency-corrupt blend-gate-off || ok=0;;
  *) echo "unknown rig $RIG"; exit 2;;
esac
case $RIG in
  solo-vc|late-lit-control|late-control) (( ok )) && echo "R7-RIG $RIG FAILS-AS-REQUIRED" || echo "R7-RIG $RIG RED: the control did not fail";;
  *) (( ok )) && echo "R7-RIG $RIG GREEN" || echo "R7-RIG $RIG RED";;
esac
(( ok )) && exit 0 || exit 1
