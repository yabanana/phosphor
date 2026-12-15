#!/bin/zsh
# F16.46 R7 residual review (final batch): rule O7 for the route-toggle/hold=K rigs.  The held edit comes at frame 29 (toggle period 30);
# the rig requires that it applies inside the warm-up and that the measured frames allocate nothing (`gpu_allocations` 0, no
# `TRANSPARENCY-ACTIVATION ... measured 1` line, `EXIT 0`).
# Rig fix (the final batch on 2305352859307fc5): with `--warmup 120`, hold=sheen and hold=tt on a cold Metal compiler cache held 317 / 305
# frames (41 / 34 compiler calls, 9.6 / 7.0 s; warm: 2.4 s, applied at frame 31) while their union's out-of-archive pipelines compiled
# (R7-harvest-list.txt), so the first activation's 6 allocations landed in the measured frames.  The gate behaved as required (applies 1,
# applied-absent 0, uncovered 0); the rig's warm-up was shorter than a cold compile.  The warm-up now covers the bound WP EXCL gave the
# activation rig (ActivationToggleWaitBound, 900 frames) after the edit: 29 + 900 + 1 = 930.  A hold longer than that still fails.
# Cold latency is reproduced with --debug-pipeline-delay 300 (the TRANSPARENCY_BLEND forms publish 300 frames late): the -delay rigs must
# be met with the apply past frame 329; the -control rigs keep the old warm-up of 120 under the same delay and must NOT be met.
# Priming (WP UNION follow-up B, R7 step 69): every case expected MET first runs once untimed -- the same binary and the same arguments,
# its output in <case>.prime.log / <case>.prime.json, never judged -- so the judged run meets a warm Metal compiler cache. On a cold
# cache o7-tt held 605 frames in WP UNION's batch 1 (35 compiles, 14.7 s; > the testbench's LateApplyBound of 400: ROUTE-HOLD FAIL), a
# failure --debug-pipeline-delay 450 reproduces on ba7c1ccc and WP UNION alike, while warm runs applied at frame 31-33. Rule O7 asks
# about the steady state (no allocation in the measured frames), not about the compiler cache. Cold latency stays covered by the -delay
# cases (frame-based: --debug-pipeline-delay 300 holds the BLEND forms 300 frame drains whatever the cache). The -control cases are not
# primed and still fail: the delay, not the compile, pushes their apply past frame 120. LateApplyBound and the testbench are unchanged.
# Usage: r7-o7-hold.sh BIN OUT [CASE]   (inside ONE tools/gpu_lock.py hold; the SDL background env on the outer command)
#   CASE (a battery step runs one): o7-K for K in trans liquid thick spawn own move rebuild sheen tt nb-spawn nb-rebuild nb-glass (met),
#   o7-K-delay for K in trans sheen tt (met), o7-K-control for the same K (must NOT be met: FAILS-AS-REQUIRED).  Without CASE every case
#   runs.  Each judged case prints "R7-O7 <case> MET | FAILS-AS-REQUIRED | NOT MET (RED) | RED: ..."; exit 0 when every case run met its
#   expectation, 1 otherwise, 2 usage (an unknown CASE).
set -u
(( $# == 2 || $# == 3 )) || { echo "usage: r7-o7-hold.sh BIN OUT [CASE]"; exit 2; }
BIN=$1 OUT=$2 CASE=${3:-}
mkdir -p $OUT
rc_all=0 ran=0
COMMON=(--scene procedural --bench 2 --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi ddgi
        --gi-grid 16x8x16 --gi-rays 64 --reflections off --ao off --lighting-denoise custom --post --upscaler native --resolution 1280x720
        --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --transparency on --transmission auto --material-toggle-every 30
        --frames 240 --offscreen)
WARMUP=930
judge() { # TAG EXPECT(met|not-met) WARMUP MIN_APPLY
  python3 -I - "$OUT/$1.log" "$OUT/$1.json" "$1" "$2" "$3" "$4" <<'EOF'
import json, re, sys
log, report, tag, expect, warmup, min_apply = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
text = open(log, errors="replace").read()
lines = [l for l in text.splitlines() if l.strip()]
problems = []
exit_ok = bool(lines) and lines[-1].strip() == "EXIT 0"
if not exit_ok: problems.append(f"last line {lines[-1][:40] if lines else None!r}, not EXIT 0")
try: allocs = json.load(open(report)).get("gpu_allocations")
except Exception as e: allocs = None; problems.append(f"report: {e}")
if allocs != 0: problems.append(f"gpu_allocations {allocs}")
measured = [l for l in lines if l.startswith("TRANSPARENCY-ACTIVATION") and l.rstrip().endswith("measured 1")]
if measured: problems.append(f"{len(measured)} measured activation line(s): {measured[0][:80]}")
hold = re.search(r"^ROUTE-HOLD \S+ add-frame (\d+) applied-frame (\d+) held-observed (\d+)", text, re.M)
if not hold: problems.append("no ROUTE-HOLD add/apply line")
else:
    applied = int(hold.group(2))
    if applied >= warmup: problems.append(f"applied at frame {applied}, not inside the warm-up of {warmup}")
    if applied < min_apply: problems.append(f"applied at frame {applied} < {min_apply}: the delay did not act")
if "ACTIVATION RIG TIMEOUT" in text: problems.append("ACTIVATION RIG TIMEOUT")
delay = re.search(r"^PIPELINE-DELAY frames (\d+) \| delayed (\d+)", text, re.M)
summary = (f"allocations {allocs} | hold {hold.group(0)[11:] if hold else None} | "
           f"delay {delay.group(0)[15:] if delay else 'off'}")
met = not problems
# A control fails as required only by the measured-frame allocations of an apply the delay pushed past the warm-up.
control_shape = exit_ok and bool(allocs) and bool(measured) and hold is not None and int(hold.group(2)) >= max(warmup, min_apply)
if expect == "met": verdict = "MET" if met else "NOT MET (RED)"
else: verdict = "FAILS-AS-REQUIRED" if control_shape else ("RED: the control was met" if met else "RED: the control failed otherwise")
print(f"R7-O7 {tag} {verdict} | {summary}" + ("" if met else " | " + "; ".join(problems)))
sys.exit(0 if verdict in ("MET", "FAILS-AS-REQUIRED") else 1)
EOF
}
run() { # TAG EXPECT WARMUP MIN_APPLY ARGS...
  local tag=$1 expect=$2 warmup=$3 min_apply=$4; shift 4
  [[ -n $CASE && $tag != $CASE ]] && return 0
  ran=$(( ran + 1 ))
  if [[ $expect == met ]]; then # the priming run (header): same binary and arguments, its own log and report, not judged
    env PHOSPHOR_TRACE_GPU_ALLOCATIONS=1 $BIN $COMMON --warmup $warmup "$@" --report $OUT/$tag.prime.json > $OUT/$tag.prime.log 2>&1
    echo "R7-O7-PRIME $tag exit $? (not judged: $OUT/$tag.prime.log)"
  fi
  env PHOSPHOR_TRACE_GPU_ALLOCATIONS=1 $BIN $COMMON --warmup $warmup "$@" --report $OUT/$tag.json > $OUT/$tag.log 2>&1
  judge $tag $expect $warmup $min_apply || rc_all=1
}
for k in trans liquid thick spawn own move rebuild sheen tt nb-spawn nb-rebuild nb-glass; do # nb-glass: R7 residual review N1
  run o7-$k met $WARMUP 0 --material-scenario route-toggle/hold=$k
done
for k in trans sheen tt; do
  run o7-$k-delay met $WARMUP 329 --material-scenario route-toggle/hold=$k --debug-pipeline-delay 300
  run o7-$k-control not-met 120 329 --material-scenario route-toggle/hold=$k --debug-pipeline-delay 300
done
(( ran > 0 )) || { echo "unknown case $CASE"; exit 2; }
exit $rc_all
