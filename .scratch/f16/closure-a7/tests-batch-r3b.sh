#!/bin/zsh
# F16 closure round (attempt 7), writer TESTS, review round 3, second hold: the epoch rig with its final frame delay, and the rest of the pure OIT family.
#
#   python3 -I tools/gpu_lock.py zsh .scratch/f16/closure-a7/tests-batch-r3b.sh NEWDIR BASEDIR CTRLDIR OUTDIR
#
# The first hold (tests-batch-r3.sh) ran the epoch rig at 3000 frames of 5 ms: the reload (about 14 s of compiles) was served at frame 2766, a margin of
# 1.2 s to the end of the run.  The rig now delays every frame by 20 ms (2400 frames, about 60 s).  Three runs of the clean rig (the frame of the epoch
# reset is the variable), its no-reset control and the patched control (the epoch term removed), all under API and shader validation.
#
# The first hold captured 16 pure-OIT keys on both binaries (images identical).  Its f16_check runs took one key per process, so the evaluation of a
# key that consumes a partner capture (oit-backdrop, the order variants...) reported "missing" and exit 1 on BOTH binaries (a partial selection, not an
# engine fault).  Here the remaining 53 capture keys of the OIT and cull families (tests-oit-rest.keys: backdrops, 6/8 planes, order shuffles, overflow
# views and opaque twins, the cull variants, the partial-render variants) are captured in ONE f16_check process per binary and compared bit for bit.
set -u
W=/Users/danielsan/Documents/phosphor/.claude/worktrees/agent-afd151ba5ec177459
cd $W || exit 3
NEW=${1:?newdir}; BASE=${2:?basedir}; CTRL=${3:?ctrldir}; OUT=${4:?outdir}
free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}')
if (( free < 25 )); then echo "LOW DISK $free GB"; exit 9; fi
mkdir -p "$OUT"
: > "$OUT/exits.txt"
UV=(uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I)
PRIV=(env F16_GPU_LOCK_FILE="$OUT/private-gpu.lock")
COMPARE=.scratch/f16/closure-a7/tests-compare-trees.py
KEYS=.scratch/f16/closure-a7/tests-oit-rest.keys
note() { echo "$1 exit $2" | tee -a "$OUT/exits.txt"; }
disk() { local f; f=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); if (( f < 25 )); then echo "LOW DISK $f GB"; exit 9; fi }

echo "=== batch r3b start $(date)"
echo "new  $(shasum -a 256 $NEW/phosphor | cut -c1-16)  base $(shasum -a 256 $BASE/phosphor | cut -c1-16)  ctrl $(shasum -a 256 $CTRL/phosphor | cut -c1-16)"

# ---- 1. the epoch rig ---------------------------------------------------------------------------------------------------------------------------
for i in 1 2 3; do
    python3 -I tools/f16_lag_resets.py "$NEW/phosphor" "$OUT/epoch-$i" epoch > "$OUT/epoch-$i.log" 2>&1; note "epoch-$i" $?
    cut -c1-400 "$OUT/epoch-$i.log"
    python3 -I -c "import json;s=json.load(open('$OUT/epoch-$i/summary.json'));print('epoch-$i lag_resets', s['lag_resets'], 'count', s['lag_reset_count'], 'deferred', s['deferred_frames_total'])"
done
python3 -I tools/f16_lag_resets.py "$NEW/phosphor" "$OUT/epoch-control" epoch --control no-reset > "$OUT/epoch-control.log" 2>&1; note epoch-control $?
python3 -I tools/f16_lag_resets.py "$CTRL/phosphor" "$OUT/epoch-patched" epoch > "$OUT/epoch-patched.log" 2>&1; note epoch-patched $?
cut -c1-400 "$OUT/epoch-control.log" "$OUT/epoch-patched.log"
disk

# ---- 2. the rest of the OIT / cull families, one f16_check process per binary, API + shader validation, option off ------------------------------------
ONLY=(); while read -r k; do [[ -n $k ]] && ONLY+=(--only "$k"); done < $KEYS
echo "rest keys: $(( ${#ONLY} / 2 ))"
for side in base new; do
    if [[ $side == base ]]; then BIN=$BASE/phosphor; else BIN=$NEW/phosphor; fi
    rm -rf "$OUT/rest-$side"
    $PRIV $UV tools/f16_check.py --run --validate --expect green "${ONLY[@]}" --out "$OUT/rest-$side" --binary "$BIN" --timeout 600 > "$OUT/rest-$side.log" 2>&1
    note "rest-$side" $?
    tail -4 "$OUT/rest-$side.log" | cut -c1-300
    disk
done
python3 -I $COMPARE "$OUT/rest-base" "$OUT/rest-new" > "$OUT/rest-compare.txt" 2>&1; note rest-compare $?
tail -3 "$OUT/rest-compare.txt" | cut -c1-300
echo "=== batch r3b end $(date)"
echo BATCH-R3B-DONE
