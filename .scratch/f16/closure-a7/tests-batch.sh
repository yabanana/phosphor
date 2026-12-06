#!/bin/zsh
# F16 closure round (attempt 7), writer TESTS: the ONE device session of the new keys and checks, correctness only (no timing).
#   zsh .scratch/f16/closure-a7/tests-batch.sh BINARY OUTDIR        (from the repository root; no outer lock: every run takes the GPU lock itself)
#   python3 -I tools/gpu_lock.py env TESTS_BATCH_LOCKED=1 zsh .scratch/f16/closure-a7/tests-batch.sh BINARY OUTDIR
#       one session: the batch holds the GPU lock once for all runs (the GPU is crowded: a lock per run waits for every one of them); the runs
#       then take no lock of their own, and tools/f16_check.py (which takes the lock itself, without waiting) is pointed at a private lock file
# Orchestrator rule: GPU correctness runs take the GPU lock only (tools/gpu_lock.py, one GPU process at a time), never the weight-2 heavy lock.
# Every renderer run below is therefore wrapped in `python3 -I tools/gpu_lock.py` except tools/f16_check.py, which holds that lock itself and
# must not be wrapped (a nested hold would wait for itself).  Every run's log is OUTDIR/<name>.log; the table at the end is OUTDIR/table.txt.
# Columns: run, the expected exit status, the actual one, "ok" when they agree.  A new key whose gate fails prints its own reason in its log: the
# table reports the outcome, it does not hide a failure.
set -u
BIN=${1:?binary}
OUT=${2:?outdir}
mkdir -p "$OUT"
PY=(python3 -I)
GL=(python3 -I tools/gpu_lock.py)  # the GPU lock (one GPU process at a time); tools/f16_check.py takes it itself and is never wrapped
KEYENV=()
if [[ ${TESTS_BATCH_LOCKED:-0} == 1 ]]; then
    GL=()  # the outer hold covers every run
    KEYENV=(env F16_GPU_LOCK_FILE="$OUT/private-gpu.lock")  # f16_check's own (non-blocking) lock: a private file, the outer hold keeps the GPU exclusive
fi
UV=(uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I)
typeset -a NAMES
typeset -A EXPECT ACTUAL

run() {  # run NAME EXPECTED_EXIT COMMAND...
    local name=$1 expect=$2
    shift 2
    NAMES+=("$name")
    EXPECT[$name]=$expect
    echo "=== $name: $*" | tee "$OUT/$name.cmd"
    "$@" > "$OUT/$name.log" 2>&1
    ACTUAL[$name]=$?
    tail -3 "$OUT/$name.log"
}

run_key() {  # run_key NAME EXPECTED_EXIT OUTDIR COMMAND...: tools/f16_check.py takes the GPU lock itself and without waiting (exit 4 = busy), so poll
    local name=$1 expect=$2 dir=$3 tries=0 rc
    shift 3
    NAMES+=("$name")
    EXPECT[$name]=$expect
    echo "=== $name: $*" | tee "$OUT/$name.cmd"
    while true; do
        rm -rf "$dir"
        "${KEYENV[@]}" "$@" > "$OUT/$name.log" 2>&1
        rc=$?
        tries=$((tries + 1))
        [[ $rc == 4 && $tries -lt 900 ]] || break
        sleep 3
    done
    ACTUAL[$name]=$rc
    echo "$name: $tries attempt(s)" | tee -a "$OUT/$name.cmd"
    tail -3 "$OUT/$name.log"
}

# 0. Decision D10: the transformed twin of lit-textured-tt and its gradient control (the runner runs the control tt-gradient itself and exits 3 when it
#    does not fail the gate); API + shader validation come from the runner.
run_key key-d10-xf        0 "$OUT/keys-d10" $UV tools/f16_check.py --run --expect green --validate --only lit-textured-xf --out "$OUT/keys-d10" --binary "$BIN" --timeout 900

# TESTS_BATCH_SET=review runs only the items of the review round (D10, D12, the lag resets); the default runs everything.
ALL=1
[[ ${TESTS_BATCH_SET:-all} == review ]] && ALL=0

if (( ALL )); then
# 1. The direct maxTotalThreadsPerThreadgroup readout (and its two controls, which must fail).
run limits            0 $GL $PY tools/f16_threadgroup_limits.py "$BIN" "$OUT/limits"
run limits-c-nocoll   1 $GL $PY tools/f16_threadgroup_limits.py "$BIN" "$OUT/limits-no-collision" --control no-collision
run limits-c-double   1 $GL $PY tools/f16_threadgroup_limits.py "$BIN" "$OUT/limits-double-need" --control double-need

# 2. The legacy forward-path half of the brief's row (6) (28.j3 / R11) and its control.
run forward           0 $GL $PY tools/f16_forward_path_check.py "$BIN" "$OUT/forward"
run forward-c-vis     1 $GL $PY tools/f16_forward_path_check.py "$BIN" "$OUT/forward-visibility" --control visibility

# 3. The keys (the runner runs each key's controls itself and exits 3 when one does not fail its gate).
run_key key-d9-async      0 "$OUT/keys-d9" $UV tools/f16_check.py --run --expect green --only particles-lit-sun-late@async-compile --out "$OUT/keys-d9" --binary "$BIN" --timeout 600
run_key key-27c-iv        0 "$OUT/keys-27c" $UV tools/f16_check.py --run --expect green --only ras-foreground@emitter-soft --out "$OUT/keys-27c" --binary "$BIN" --timeout 600
fi
run_key key-d12-fog       0 "$OUT/keys-d12" $UV tools/f16_check.py --run --expect green --only blend-ghost@csm-fog --out "$OUT/keys-d12" --binary "$BIN" --timeout 900

if (( ALL )); then
# 4. Report-only repros of the F15 CSM observations of decision D11 (no fix here): the lit-shadow@csm reference's `shadow` signal below 1
#    (the key's own published below_one / max_deficit) and the ghost room's CSM capture with F14 off for the horizontal acne bands, beside the
#    same room under RT shadows (the control: no acne).
run_key key-d11-lit       0 "$OUT/keys-d11" $UV tools/f16_check.py --run --expect green --only lit-shadow@csm --out "$OUT/keys-d11" --binary "$BIN" --timeout 600
GHOST=(--scene procedural --bench 2 --material-scenario blend-ghost-none --render-path visibility --geometry-path mesh --resolution 1280x720
       --frames 64 --warmup 0 --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync --offscreen
       --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --atmosphere off --fog off --clouds off)
mkdir -p "$OUT/d11"
run d11-csm           0 $GL $PY tools/run_checked.py --record "$OUT/d11/csm" --timeout 300 -- "$BIN" "${GHOST[@]}" --rt off --shadows csm \
    --capture-linear "$OUT/d11/csm.pfm" --capture-linear-frame 63 --capture-linear-signal hdr --report "$OUT/d11/csm.json"
run d11-rt            0 $GL $PY tools/run_checked.py --record "$OUT/d11/rt" --timeout 300 -- "$BIN" "${GHOST[@]}" --rt on --shadows rt \
    --capture-linear "$OUT/d11/rt.pfm" --capture-linear-frame 63 --capture-linear-signal hdr --report "$OUT/d11/rt.json"

fi

# 5. The lag target of 20b: presence gaps, scene epochs and render regions (tools/f16_lag_resets.py: one rig per run, API + shader validation, the report's
#    transparency.lag_resets judged), each with its negative control (--debug-transparency-corrupt lag-no-reset), which must fail the same predicate.
run lag-switch        0 $GL $PY tools/f16_lag_resets.py "$BIN" "$OUT/lag-switch" switch
run lag-switch-c      1 $GL $PY tools/f16_lag_resets.py "$BIN" "$OUT/lag-switch-control" switch --control no-reset
run lag-toggle        0 $GL $PY tools/f16_lag_resets.py "$BIN" "$OUT/lag-toggle" toggle
run lag-toggle-c      1 $GL $PY tools/f16_lag_resets.py "$BIN" "$OUT/lag-toggle-control" toggle --control no-reset
run lag-region        0 $GL $PY tools/f16_lag_resets.py "$BIN" "$OUT/lag-region" region
run lag-region-c      1 $GL $PY tools/f16_lag_resets.py "$BIN" "$OUT/lag-region-control" region --control no-reset

{
    printf '%-20s %-9s %-7s %s\n' run expected actual verdict
    for name in $NAMES; do
        verdict=MISMATCH
        [[ ${ACTUAL[$name]} == ${EXPECT[$name]} ]] && verdict=ok
        printf '%-20s %-9s %-7s %s\n' "$name" "${EXPECT[$name]}" "${ACTUAL[$name]}" "$verdict"
    done
} | tee "$OUT/table.txt"
