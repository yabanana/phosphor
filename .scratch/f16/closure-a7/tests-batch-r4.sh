#!/bin/zsh
# F16 closure round (attempt 7), writer TESTS, review round 4: the epoch rig's clean run exits 0 (the option's own self-test passes on a capture).
#
#   python3 -I tools/gpu_lock.py zsh .scratch/f16/closure-a7/tests-batch-r4.sh NEWDIR CTRLDIR OUTDIR
#
#   NEWDIR   the binary under review (phosphor + shaders/), frozen (f860c8c5 sources)
#   CTRLDIR  the patched control: the same tree with tools/f16_battery/patches/20b.epoch-term.patch (the epoch term removed from transparencyLagAction)
#   OUTDIR   evidence
# One hold: the clean rig (must exit 0, lag_resets [0, E], one PASS line), its no-reset control and the patched control (each must fail on the LAG LIST
# with the app itself exiting 0 and printing its PASS), all under API and shader validation.
set -u
W=/Users/danielsan/Documents/phosphor/.claude/worktrees/agent-afd151ba5ec177459
cd $W || exit 3
NEW=${1:?newdir}; CTRL=${2:?ctrldir}; OUT=${3:?outdir}
free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}')
if (( free < 25 )); then echo "LOW DISK $free GB"; exit 9; fi
mkdir -p "$OUT"
: > "$OUT/exits.txt"
note() { echo "$1 exit $2" | tee -a "$OUT/exits.txt"; }
echo "=== batch r4 start $(date)"
echo "new  $(shasum -a 256 $NEW/phosphor | cut -c1-16)  ctrl $(shasum -a 256 $CTRL/phosphor | cut -c1-16)"

run_rig() {  # NAME BINARY [--control no-reset]
    local name=$1 bin=$2; shift 2
    python3 -I tools/f16_lag_resets.py "$bin/phosphor" "$OUT/$name" epoch "$@" > "$OUT/$name.log" 2>&1; note "$name" $?
    cut -c1-420 "$OUT/$name.log"
    python3 -I -c "
import json
s = json.load(open('$OUT/$name/summary.json'))
print('$name lag_resets', s['lag_resets'], 'count', s['lag_reset_count'], 'deferred', s['deferred_frames_total'])"
    grep -E "^HOT-RELOAD|^EXIT|Shader reload: recompiling|Shaders reloaded: generation" "$OUT/$name/engine.log" | cut -c1-200
}

run_rig epoch-clean "$NEW"
run_rig epoch-control "$NEW" --control no-reset
run_rig epoch-patched "$CTRL"
ls -la "$OUT/epoch-clean/epoch-capture.png" 2>&1 | cut -c1-200
echo "=== batch r4 end $(date)"
echo BATCH-R4-DONE
