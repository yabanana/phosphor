#!/bin/zsh
# R7 (closure attempt 7): the overflow-skip and BLEND-reachability rigs of the R7 report, one rig per call, judged by r7_rig_verdict.py.
# Inside ONE tools/gpu_lock.py hold (the caller).  Usage: [MTL_SHADER_VALIDATION=1] r7-rigs.sh BINARY OUTDIR RIG [--no-pipeline-archive]
#
# Decision D1 refined (2026-12-06; R7 final review 2): every rig run under shader validation passes --no-pipeline-archive (Metal rejects
# archive lookups under MTL_SHADER_VALIDATION) and keeps its asynchronous compiles (the gate is exercised only by pipelines that become
# final late: no --pipeline-sync; the steps declare async).  The caller declares it: a shader-validated rig (every rig but solo-ao,
# late-identity, late-identity-d3 and late-control) is called with MTL_SHADER_VALIDATION=1 in its environment and the 4th argument
# --no-pipeline-archive; the four others without either.  A mismatch exits 3.  run() refuses (exit 3, "R7-RIG REFUSED") to launch any
# command that runs under MTL_SHADER_VALIDATION=1 (its words or the inherited environment) without --no-pipeline-archive.
# R7_RIGS_SELFTEST_DROP_NPA=1 (test_r7_rig_verdict.py only): run() drops --no-pipeline-archive first, to prove the refusal.
#
# Controls (every value of --debug-transparency-corrupt the rigs use, and the delay):
#   no-full-twins      the visibility load does not prewarm the full-union twins it serves and requests no run-time TRANSPARENCY_BLEND
#                      twin; the gate does not wait for that twin either (third closing review, item 6).  Must FAIL the solo verdict.
#   blend-gate-off     gate only: the BLEND gate is always open (a held edit applies at once); every request stays (third closing review,
#                      item 2: the request-dropping variant of 1d is gone, the delay makes this control deterministic).
#   --debug-pipeline-delay 3   host only: the pipelines whose constant 28 carries TRANSPARENCY_BLEND (skip twins, kernels, lit pair)
#                      publish their results 3 frames late; waits (scene loads) are exempt.  The fixed gate must still pass with it,
#                      blend-gate-off must fail with it.
#
#   solo-vo / solo-vn / solo-ao   route-toggle/blend=1/solo=1: API + shader validation with forced overflow / without / archive (no
#                                 validation layers) with forced overflow: verdict PASS (none without overflow), 0 misses, drawn holds,
#                                 fallbacks, 0 measured fallback draws.
#   solo-vc                       solo-vo + no-full-twins: must FAIL (verdict FAIL + OVERFLOW-SKIP FAIL line).
#   blend-only / blend-only-d3    route-toggle/solo=1 (third closing review, item 4): a BLEND-only load whose toggles route the pane
#                                 through a new BLEND edit, API + shader validation, forced overflow, delay 0 / 3: the first routing edit
#                                 held by the routed half of the gate (applies 1, held-frames >= 1 / >= 3), then the solo pass checks,
#                                 no skipped draw, no list-deferred fallback use.
#   blend-only-control            blend-only-d3 + blend-gate-off (both halves open): must miss, skip or defer the list.
#   late-lit / late-lit-d3        route-toggle/late=1, lit (RT shadows, ReSTIR, DDGI: the three overflow-skip owners), forced overflow, no
#                                 archive (asynchronous compiles), API + shader validation, delay 0 / 3: no miss, no skipped draw, the
#                                 add held then applied once (applies 1), the routed instances destroyed the frame after the apply.
#                                 500 frames: a cold compile cache kept fallbacks to frame 177 on 09805ce5; the bench's bound is 400.
#   Every judged run follows a warm pass of the identical command (run()): the verdicts never depend on the Metal compiler cache.
#   late-lit-control              late-lit-d3 + blend-gate-off: the add applies at once, the un-routing frame finds the TRANSPARENCY_BLEND
#                                 forms not final: must miss or skip.
#   late-identity / -d3           non-temporal (tools/f16_raster_toggle_check.py's APP), forced overflow, no archive, API validation,
#                                 delay 0 / 3: late=1 judged as late-lit, late=1/declared=1 as the reference, HDR frame 239 byte-identical.
#   late-control                  late-identity's late=1 + blend-gate-off + delay 3: must miss or skip.
#   hold-K / hold-K-d3            (R7 residual review) route-toggle/hold=K, K in trans liquid thick spawn own move rebuild: a BLEND-only
#                                 load (blend-only's lit preset), one routed delta at update 30 that the generalised routed half holds
#                                 until its routed kernels, lit pair at the target union, twins, BLEND forms (and, for liquid, the
#                                 opaque depth copy) are final; API + shader validation, forced overflow, delay 0 / 3: the hold kind's
#                                 checks (applies 1, held-frames >= 1 / >= 3, ROUTE-HOLD applied line, TRANSPARENCY-ROUTE-HOLD count, no
#                                 skipped draw, no list-deferred fallback use, solo pass checks).
#   hold-K-control                hold-K-d3 + blend-gate-off (the routed half open too: the delta applies at once): must miss, skip or
#                                 defer the list, with the delta made.
#   hold-sheen / hold-tt (+ -d3, -control)  R7 residual review items 1 and 3: the same, for hold=sheen (the pane blended with SHEEN: a new
#                                 BLEND record adding a routed form) and hold=tt (per-slot texture transforms; --debug-gpu-scene 10).
#   hold-sheen-lag                R7 residual review 1: hold-sheen-d3 with --debug-blend-gate-lag 40 -- the BLEND gate closed for 40 syncs
#                                 while the routed half decides alone: the delta held whole until both allow it (BLEND-GATE-LAG split >= 1).
#   drawn-K[-raster][-d3|-control]  R7 residual review 2, K in nb-spawn nb-rebuild: a load without any blended material (the slab a
#                                 routed liquid; -raster: --transmission raster, the pane routed too), one delta that adds no form to what
#                                 is drawn routed (a sphere of the drawn liquid; a rebuild): never held (judge kind drawn); delay 0 / 3; the
#                                 control (drawn-held: what is drawn ignored, the BLEND forms required) must hold it.
#   hold-nb-glass (+ -d3, -control)  R7 residual review N1: a liquid-only load (nb-*'s), the drawn liquid edited into blended glass (a new
#                                 BLEND bit, no routed form added): held whole by the BLEND gate, the slab drawn as the routed liquid until
#                                 applied (judge kind glass: hold's checks, no routed-rule count, the routed instances unchanged on every
#                                 held frame); delay 0 / 3.
#   hold-nb-glass-unroute / hold-nb-glass-control  N1's control (held-unroute: BLEND stripped alone, the state before the fix), delay 0 /
#                                 3: the held delta must move the route ("ROUTE-HOLD FAIL nb-glass the route moved while held").
#                                 blend-gate-off is no control here: the forms the BLEND gate waits for (TRANSPARENCY_BLEND alone) serve
#                                 no frame of this rig -- its list bits are BLEND | RASTER_TRANSPORT, final from the load, before and
#                                 after the apply -- so applying at once misses nothing (measured on de96ac5b: DID-NOT-FAIL, applied at
#                                 the edit's frame, held-frames 0, PIPELINE-DELAY delayed 11, no miss, skip or list-deferred use).
#   hold-nb-liquid-rebuild / -d3  R7 final review 2: nb-*'s load, the drawn liquid edited into a plain blended material (held whole by
#                                 N1), then a run-time rebuild at the first held update: judge kind rebuild (glass's checks, the rebuild
#                                 line, >= 1 route check after it).  The hold must last past the rebuild: -d3 by the pipeline delay, the
#                                 delay-0 rig by --debug-blend-gate-lag 10 (the BLEND gate closed for the first 10 syncs of the hold).
#   hold-nb-liquid-rebuild-control  rebuild-unroute + delay 3 (N1's term dropped in the rebuild's restore only: the state before the
#                                 fix): the route must move after the rebuild (fail-route, the move's frame after the rebuild's).
#   Every hold rig (R7 residual review N1) also requires the route line: no held frame saw the routed instances move.
#   Every -d3 rig and every control (delay 3) also requires "PIPELINE-DELAY ... delayed D" with D > 0 (the delay acted).
# Last line "R7-RIG <RIG> GREEN | FAILS-AS-REQUIRED | RED"; exit 0 when the rig met its expectation, 1 otherwise, 2 usage, 3 refused (D1).
set -u
(( $# == 3 || $# == 4 )) || { echo "usage: [MTL_SHADER_VALIDATION=1] r7-rigs.sh BINARY OUTDIR RIG [--no-pipeline-archive]"; exit 2; }
BIN=$1 OUT=$2 RIG=$3 DECL=${4:-}
[[ -z $DECL || $DECL == --no-pipeline-archive ]] || { echo "usage: the 4th argument is --no-pipeline-archive (got $DECL)"; exit 2; }
case $RIG in
  solo-ao|late-identity|late-identity-d3|late-control) SV=0;;
  *) SV=1;;
esac
if (( SV )); then
  [[ $DECL == --no-pipeline-archive && ${MTL_SHADER_VALIDATION:-} == 1 ]] || {
    echo "R7-RIG REFUSED $RIG: a shader-validated rig is called with MTL_SHADER_VALIDATION=1 and --no-pipeline-archive (decision D1)"; exit 3; }
else
  [[ -z $DECL && ${MTL_SHADER_VALIDATION:-} != 1 ]] || {
    echo "R7-RIG REFUSED $RIG: runs without shader validation; called without MTL_SHADER_VALIDATION=1 and --no-pipeline-archive (decision D1)"; exit 3; }
fi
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
BO=(--scene procedural --bench 2 --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi ddgi
    --gi-grid 16x8x16 --gi-rays 64 --reflections off --ao off --lighting-denoise custom --post --upscaler native --resolution 1280x720
    --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --transparency on --transmission auto
    --no-pipeline-archive --material-scenario route-toggle/solo=1 --material-toggle-every 30 --frames 200 --warmup 20 --debug-gpu-scene 10 --offscreen)
HB=(${BO[1,-12]} --material-toggle-every 30 --frames 200 --warmup 20 --debug-gpu-scene 10 --offscreen) # BO without its scenario (hold-K)
OVF=(--debug-meshlets 1 --debug-meshlets-corrupt count)
D3=(--debug-pipeline-delay 3)
VAL=(MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER_WARNING_MODE=nslog PHOSPHOR_TRACE_FALLBACK_USE=1)
API=(MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_WARNING_MODE=nslog PHOSPHOR_TRACE_FALLBACK_USE=1)
ARCH=(-u MTL_DEBUG_LAYER -u MTL_SHADER_VALIDATION PHOSPHOR_TRACE_FALLBACK_USE=1)
NPA=(--no-pipeline-archive) # decision D1: every shader-validated launch (SOLO's VAL call sites; BO, HB and LIT carry it)
refuse_unarchived() { # COMMAND...: exit 3 when it runs under MTL_SHADER_VALIDATION=1 without --no-pipeline-archive (decision D1)
  local w sv=0 npa=0 unset_sv=0
  [[ ${MTL_SHADER_VALIDATION:-} == 1 ]] && sv=1
  for w in "$@"; do
    case $w in
      MTL_SHADER_VALIDATION=1) sv=1;;
      MTL_SHADER_VALIDATION=*) sv=0;;
      --no-pipeline-archive) npa=1;;
    esac
  done
  for (( w = 1; w < $#; ++w )); do [[ ${@[w]} == -u && ${@[w+1]} == MTL_SHADER_VALIDATION ]] && unset_sv=1; done
  (( unset_sv )) && sv=0
  (( sv && !npa )) && { echo "R7-RIG REFUSED $RIG: a shader-validated launch without --no-pipeline-archive (decision D1): $*"; exit 3; }
  return 0
}
record() { # LOG COMMAND...: F16.46 23.1 (attempt 7b): the launch's words beside its log, `<log>.status.json` {"command", "env"} -- the env
  # assignments before the binary (tools/f16_battery.py o7_env_prelude exports the non-MTL ones to the O7 twin)
  python3 -I -c 'import json, os, re, sys
words = sys.argv[2:]
at = next((i for i, w in enumerate(words) if "/" in w and os.path.basename(w) == "phosphor"), len(words))
env = dict(w.split("=", 1) for w in words[:at] if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", w))
open(sys.argv[1] + ".status.json", "w").write(json.dumps({"command": words, "env": env}) + "\n")' "$@"
}
run() { # KIND TAG EXPECT COMMAND...: a warm pass, then the judged engine run and its judge (MIN_HELD from the environment, default 1)
  local kind=$1 tag=$2 expect=$3; shift 3
  if [[ ${R7_RIGS_SELFTEST_DROP_NPA:-} == 1 ]]; then set -- ${@:#--no-pipeline-archive}; fi
  refuse_unarchived "$@"
  # Warm pass (not judged): the identical command first, so the judged run never meets a cold Metal compiler cache.  Measured on
  # 1e367c1a, the first validation runs after a shader change compiled for seconds (solo-vo: 178 compiler calls in 14.6 s, max 3.3 s,
  # against 0.24 s warm): feature-pipeline fallbacks past the warm-up, and the late add held 402 frames (beyond the bench's 400-update
  # bound) while its TRANSPARENCY_BLEND forms compiled -- no miss, applied once.  Its captures are deleted before the judged run.
  record $OUT/$tag-warm.log "$@" --report $OUT/$tag-warm.json
  "$@" --report $OUT/$tag-warm.json > $OUT/$tag-warm.log 2>&1
  echo "$tag warm pass: rc $? | $(grep -oE 'compiler calls [0-9]+ \([0-9.]+ ms, max [0-9.]+ ms\)' $OUT/$tag-warm.log | tail -1)"
  local i
  for (( i = 1; i < $#; ++i )); do [[ ${@[i]} == --capture-linear ]] && rm -f ${@[i+1]}; done
  record $OUT/$tag.log "$@" --report $OUT/$tag.json
  "$@" --report $OUT/$tag.json > $OUT/$tag.log 2>&1; local rc=$?
  python3 -I $HERE/r7_rig_verdict.py $kind $tag $expect $rc $OUT/$tag.log $OUT/$tag.json ${MIN_HELD:-1} ${DELAYED:-0} ${SPLIT:-0}
}
identity() { # SUFFIX DELAY-ARGS...: late=1 and late=1/declared=1, both judged, frame 239 compared
  local sfx=$1; shift
  rm -f $OUT/nl$sfx.pfm $OUT/nd$sfx.pfm
  DELAYED=${IDELAY:-0} run late NL$sfx pass env $API $BIN $NT $OVF "$@" --material-scenario route-toggle/late=1 --capture-linear $OUT/nl$sfx.pfm --capture-linear-frame 239 || ok=0
  run late ND$sfx ref env $API $BIN $NT $OVF "$@" --material-scenario route-toggle/late=1/declared=1 --capture-linear $OUT/nd$sfx.pfm --capture-linear-frame 239 || ok=0
  # (the reference requests no run-time TRANSPARENCY_BLEND form: DELAYED is required of late=1 only, through IDELAY)
  # Decision D1 (R7 final review 2): the comparison is deterministic although the compiles are asynchronous (no archive, no
  # --pipeline-sync) -- frame 239 is drawn after every pipeline it uses is final: the late judge requires no miss, hold or fallback in the
  # three overflow-skip owners and no skipped draw over every frame (--warmup 0), and here both reports' last fallback use (any pipeline,
  # pipelines.lastFallbackFrame) precedes frame 239.
  local last
  last=$(python3 -I -c 'import json, sys
f = [json.load(open(a)).get("pipelines", {}).get("lastFallbackFrame") for a in sys.argv[1:]]
print(" ".join(str(x) for x in f), "ok" if all(isinstance(x, int) and x < 239 for x in f) else "late")' $OUT/NL$sfx.json $OUT/ND$sfx.json 2>/dev/null)
  echo "frame 239 after the last fallback use: lastFallbackFrame late=1 / declared=1 ${last:-missing}"
  [[ $last == *" ok" ]] || ok=0
  if [[ -s $OUT/nl$sfx.pfm && -s $OUT/nd$sfx.pfm ]] && cmp -s $OUT/nl$sfx.pfm $OUT/nd$sfx.pfm; then echo "frame 239 HDR: late=1 and late=1/declared=1 byte-identical"
  else echo "frame 239 HDR: late=1 and late=1/declared=1 DIFFER (or a capture is missing)"; ok=0; fi
  rm -f $OUT/nl$sfx.pfm $OUT/nd$sfx.pfm
}
ok=1
case $RIG in
  solo-vo) run solo VO pass env $VAL $BIN $SOLO $NPA $OVF || ok=0;;
  solo-vn) run solo VN pass env $VAL $BIN $SOLO $NPA || ok=0;;
  solo-ao) run solo AO pass env $ARCH $BIN $SOLO $OVF || ok=0;;
  solo-vc) run solo VC fail env $VAL $BIN $SOLO $NPA $OVF --debug-transparency-corrupt no-full-twins || ok=0;;
  blend-only) run blendonly BO pass env $VAL $BIN $BO $OVF || ok=0;;
  blend-only-d3) MIN_HELD=3 DELAYED=1 run blendonly BO3 pass env $VAL $BIN $BO $OVF $D3 || ok=0;;
  blend-only-control) DELAYED=1 run blendonly BC3 fail env $VAL $BIN $BO $OVF $D3 --debug-transparency-corrupt blend-gate-off || ok=0;;
  late-lit) run late LA pass env $VAL $BIN $LIT $OVF || ok=0;;
  late-lit-d3) DELAYED=1 run late LA3 pass env $VAL $BIN $LIT $OVF $D3 || ok=0;;
  late-lit-control) DELAYED=1 run late LC3 fail env $VAL $BIN $LIT $OVF $D3 --debug-transparency-corrupt blend-gate-off || ok=0;;
  late-identity) identity "";;
  late-identity-d3) IDELAY=1 identity 3 $D3;;
  late-control) DELAYED=1 run late NC3 fail env $API $BIN $NT $OVF $D3 --material-scenario route-toggle/late=1 --debug-transparency-corrupt blend-gate-off || ok=0;;
  hold-trans|hold-liquid|hold-thick|hold-spawn|hold-own|hold-move|hold-rebuild|hold-sheen|hold-tt)
    run hold H-${RIG#hold-} pass env $VAL $BIN $HB $OVF --material-scenario route-toggle/hold=${RIG#hold-} || ok=0;;
  hold-nb-glass) run glass H-nb-glass pass env $VAL $BIN $HB $OVF --material-scenario route-toggle/hold=nb-glass || ok=0;; # R7 residual review N1
  hold-nb-glass-d3) MIN_HELD=3 DELAYED=1 run glass H3-nb-glass pass env $VAL $BIN $HB $OVF $D3 --material-scenario route-toggle/hold=nb-glass || ok=0;;
  hold-nb-glass-control)
    DELAYED=1 run glass HC3-nb-glass fail-route env $VAL $BIN $HB $OVF $D3 --material-scenario route-toggle/hold=nb-glass --debug-transparency-corrupt held-unroute || ok=0;;
  hold-nb-glass-unroute)
    run glass HU-nb-glass fail-route env $VAL $BIN $HB $OVF --material-scenario route-toggle/hold=nb-glass --debug-transparency-corrupt held-unroute || ok=0;;
  hold-nb-liquid-rebuild) # R7 final review 2
    MIN_HELD=3 run rebuild H-nb-liquid-rebuild pass env $VAL $BIN $HB $OVF --debug-blend-gate-lag 10 --material-scenario route-toggle/hold=nb-liquid-rebuild || ok=0;;
  hold-nb-liquid-rebuild-d3)
    MIN_HELD=3 DELAYED=1 run rebuild H3-nb-liquid-rebuild pass env $VAL $BIN $HB $OVF $D3 --material-scenario route-toggle/hold=nb-liquid-rebuild || ok=0;;
  hold-nb-liquid-rebuild-control)
    DELAYED=1 run rebuild HC3-nb-liquid-rebuild fail-route env $VAL $BIN $HB $OVF $D3 --material-scenario route-toggle/hold=nb-liquid-rebuild --debug-transparency-corrupt rebuild-unroute || ok=0;;
  hold-sheen-lag) # R7 residual review 1
    MIN_HELD=3 DELAYED=1 SPLIT=1 run hold HL3-sheen pass env $VAL $BIN $HB $OVF $D3 --debug-blend-gate-lag 40 --material-scenario route-toggle/hold=sheen || ok=0;;
  drawn-*) # R7 residual review 2
    k=${RIG#drawn-} mode=pass extra=()
    [[ $k == *-control ]] && { k=${k%-control}; mode=fail; extra=($D3 --debug-transparency-corrupt drawn-held); }
    [[ $k == *-d3 ]] && { k=${k%-d3}; extra=($D3); }
    tr=auto; [[ $k == *-raster ]] && { k=${k%-raster}; tr=raster; }
    [[ $k == nb-spawn || $k == nb-rebuild ]] || { echo "unknown rig $RIG"; exit 2; }
    DELAYED=$(( ${#extra} > 0 ? 1 : 0 )) run drawn D-${RIG#drawn-} $mode env $VAL $BIN $HB $OVF $extra --transmission $tr --material-scenario route-toggle/hold=$k || ok=0;;
  hold-*-d3)
    k=${${RIG#hold-}%-d3}
    MIN_HELD=3 DELAYED=1 run hold H3-$k pass env $VAL $BIN $HB $OVF $D3 --material-scenario route-toggle/hold=$k || ok=0;;
  hold-*-control)
    k=${${RIG#hold-}%-control}
    DELAYED=1 run hold HC3-$k fail env $VAL $BIN $HB $OVF $D3 --material-scenario route-toggle/hold=$k --debug-transparency-corrupt blend-gate-off || ok=0;;
  *) echo "unknown rig $RIG"; exit 2;;
esac
case $RIG in
  solo-vc|blend-only-control|late-lit-control|late-control|hold-*-control|drawn-*-control|hold-nb-glass-unroute) (( ok )) && echo "R7-RIG $RIG FAILS-AS-REQUIRED" || echo "R7-RIG $RIG RED: the control did not fail";;
  *) (( ok )) && echo "R7-RIG $RIG GREEN" || echo "R7-RIG $RIG RED";;
esac
(( ok )) && exit 0 || exit 1
