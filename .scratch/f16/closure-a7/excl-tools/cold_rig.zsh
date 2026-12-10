#!/bin/zsh
# WP EXCL review 2 (F16.46): the cold activation-rig / cold-twin run of the matrix-csm key under CPU load.
# Reconstructed on 2026-12-10 from the evidence of the 2026-12-07 runs coldH / coldI
# (build/excl-device/o7-salt/: coldH.out, coldI.out, verdicts.txt, the coldH-rig-load24-r7 and coldI-twin-load24-r7 folders;
# the original scripts lived in a scratchpad that a reboot wiped).
# Confirmed by that evidence: the wrapper bin/phosphor (exec build/o7/phosphor "$@" --no-pipeline-archive), the rig command lines
# (rig/summary.json), 24 loops, the output lines (cut -c1-200 of the PIPELINES / TRANSPARENCY-GATE / EXIT lines, verdict and reasons),
# the twin command (720 frames, --warmup 0: trace.csv rows, "Bench toggle (frame 149)"), the twin class line (o7_twin_verdict + facts).
# NOT confirmed (the original text is lost): that a loop was `while :; do :; done` (any CPU-bound loop gives the same load), the exact
# start order of the loops against the engine start, and the original's `salt=` field (an earlier probe, --pipeline-salt; printed as None).
#
#   cold_rig.zsh REPO rig  NAME     the activation rig matrix-csm (tools/f16_activation_gate.sh) behind a wrapper that appends
#                                   --no-pipeline-archive, 24 busy loops running for the whole rig
#   cold_rig.zsh REPO twin NAME     the rule-O7 twin of the rig's csm command (tools/f16_o7_shim.py twin_argv: --warmup 0, 720 frames,
#                                   PHOSPHOR_TRACE_GPU_ALLOCATIONS=1), the same 24 busy loops, then the class of
#                                   tools/f16_battery.py o7_twin_verdict (cold_twin.py classify)
# Output folder: REPO/build/excl-device/o7-salt/NAME.  Run it INSIDE the weight-2 hold and the GPU lock, e.g.
#   python3 -I tools/heavy_lock.py run --weight 2 --holder excl-cold -- python3 -I tools/gpu_lock.py zsh cold_rig.zsh REPO rig NAME
# (a weight-2 holder keeps every other build and GPU job out, so the only load is the 24 loops).  The cold compile itself comes from the
# caller: a fresh OIT_SKEW_MAX in shaders/transparency_lit_csm.metal and a rebuilt phosphor.metallib (the phosphor binary must not be
# relinked: its sha256 is checked here against build/excl-device/binary-r7.sha256 before the run).
set -u
# Owner request (2026-12-10): test windows never come to the foreground.  SDL3 reads both hints from the environment; the binary and its
# command lines are unchanged.
export SDL_MAC_BACKGROUND_APP=1 SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0
(( $# == 3 )) || { echo "usage: cold_rig.zsh REPO rig|twin NAME" >&2; exit 2; }
REPO=${1:A} MODE=$2 NAME=$3
HERE=${0:A:h}
BIN=$REPO/build/o7/phosphor
OUT=$REPO/build/excl-device/o7-salt/$NAME
LOOPS=24
want=$(cut -d' ' -f1 $REPO/build/excl-device/binary-r7.sha256 | head -1)
have=$(shasum -a 256 $BIN | cut -d' ' -f1)
[[ $have == $want ]] || { echo "cold_rig: $BIN sha256 $have is not the recorded $want (phosphor was relinked)" >&2; exit 2; }
[[ -e $OUT ]] && { echo "cold_rig: $OUT exists" >&2; exit 2; }
mkdir -p $OUT || exit 2

pids=()
start_load() { local i; for i in {1..$LOOPS}; do zsh -c 'while :; do :; done' & pids+=($!); done; }
stop_load() { (( ${#pids} )) && { kill $pids 2>/dev/null; wait $pids 2>/dev/null; pids=(); }; }
trap 'stop_load' EXIT INT TERM

case $MODE in
  rig)
    mkdir -p $OUT/bin
    printf '#!/bin/zsh\nexec %s "$@" --no-pipeline-archive\n' $BIN >$OUT/bin/phosphor
    chmod +x $OUT/bin/phosphor
    start_load
    zsh $REPO/tools/f16_activation_gate.sh $OUT/bin/phosphor $OUT/rig matrix-csm >$OUT/rig.out 2>&1; rc=$?
    stop_load
    echo "$NAME: load $LOOPS stopped, rig exit $rc"
    log=$OUT/rig/csm/engine.log
    rg '^(PIPELINES|TRANSPARENCY-GATE|EXIT)' $log | cut -c1-200
    python3 -I - $OUT/rig/summary.json <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
print("verdict", s["verdict"], "reasons", s["reasons"])
PY
    ;;
  twin)
    mkdir -p $OUT
    python3 -I $HERE/cold_twin.py argv $REPO $OUT >$OUT/twin.argv || exit 2
    argv=("${(@f)$(<$OUT/twin.argv)}")   # one token per line (no token holds a space or a newline)
    start_load
    PHOSPHOR_TRACE_GPU_ALLOCATIONS=1 $BIN $argv >$OUT/report.o7.log 2>&1; rc=$?
    stop_load
    python3 -I $HERE/cold_twin.py classify $REPO $OUT $NAME $rc
    echo "load $LOOPS stopped, twin rc $rc"
    ;;
  *) echo "cold_rig: mode must be rig or twin" >&2; exit 2;;
esac
echo "cold_rig exit 0"
