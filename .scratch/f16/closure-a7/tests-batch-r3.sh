#!/bin/zsh
# F16 closure round (attempt 7), writer TESTS, review round 3: ONE GPU lock hold for the whole batch.
#
#   python3 -I tools/gpu_lock.py zsh .scratch/f16/closure-a7/tests-batch-r3.sh NEWDIR BASEDIR CTRLDIR OUTDIR
#
#   NEWDIR   the binary under review (phosphor + shaders/), frozen
#   BASEDIR  the baseline: the parent of the D10 commit (856d469f) plus ONLY the two testbench files of the D10 scenes (so the scenes xf-candidate=1 and
#            xf-twin=1 exist and the shader / engine / option code of the control does not): a worktree build
#   CTRLDIR  the patched control: the new tree with tools/f16_battery/patches/20b.epoch-term.patch (the epoch term removed from transparencyLagAction)
#   OUTDIR   evidence (kept small: the captures are compared here and the large ones deleted by the caller)
#
# The caller holds the GPU lock for the whole run; f16_check.py gets a private lock file (its non-blocking poll must not starve behind queued waiters).
#   1. lag rigs (tools/f16_lag_resets.py) on NEWDIR with their no-reset controls, then the patched control on the epoch rig (must fail) and on the
#      switch rig (must still pass: the old rig cannot see the epoch term)
#   2. identity, option off, bit for bit against BASEDIR: (3a) the xf scenes, (3b) layer sub-material scenes (f15_texture_transform_layers.py, archive on,
#      no validation), (3c) the xf and tt scenes without shader validation and with the archive (tests-noval-capture.py), (5) the pure OIT keys under
#      API + shader validation
set -u
W=/Users/danielsan/Documents/phosphor/.claude/worktrees/agent-afd151ba5ec177459
cd $W || exit 3
NEW=${1:?newdir}; BASE=${2:?basedir}; CTRL=${3:?ctrldir}; OUT=${4:?outdir}
free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}')
if (( free < 25 )); then echo "LOW DISK $free GB"; exit 9; fi
mkdir -p "$OUT"
: > "$OUT/exits.txt"
UV=(uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I)
UVP=(uv run --offline --no-project --python 3.13 --with pillow --with numpy python -I)
PRIV=(env F16_GPU_LOCK_FILE="$OUT/private-gpu.lock")
NOVAL=.scratch/f16/closure-a7/tests-noval-capture.py
COMPARE=.scratch/f16/closure-a7/tests-compare-trees.py

note() { echo "$1 exit $2" | tee -a "$OUT/exits.txt"; }
disk() { local f; f=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); if (( f < 25 )); then echo "LOW DISK $f GB"; exit 9; fi }

# poll_key LOGNAME DIR BINARY KEY...: f16_check under validation, one key per process; exit 4 = busy (retry)
poll_key() {
    local name=$1 dir=$2 bin=$3 rc tries=0; shift 3
    local only=(); local k; for k in "$@"; do only+=(--only "$k"); done
    while (( tries < 900 )); do
        rm -rf "$dir"
        $PRIV $UV tools/f16_check.py --run --validate --expect green "${only[@]}" --out "$dir" --binary "$bin" --timeout 600 > "$OUT/$name.log" 2>&1
        rc=$?
        tries=$((tries + 1))
        [[ $rc == 4 ]] || break
        sleep 3
    done
    note "$name" $rc
}

echo "=== batch r3 start $(date)"
echo "new  $(shasum -a 256 $NEW/phosphor | cut -c1-16)  base $(shasum -a 256 $BASE/phosphor | cut -c1-16)  ctrl $(shasum -a 256 $CTRL/phosphor | cut -c1-16)"

# ---- 1. lag rigs -------------------------------------------------------------------------------------------------------------------------------
for rig in epoch cap switch toggle region; do
    python3 -I tools/f16_lag_resets.py "$NEW/phosphor" "$OUT/lag-$rig" $rig > "$OUT/lag-$rig.log" 2>&1; note "lag-$rig" $?
    python3 -I tools/f16_lag_resets.py "$NEW/phosphor" "$OUT/lag-$rig-control" $rig --control no-reset > "$OUT/lag-$rig-control.log" 2>&1; note "lag-$rig-control" $?
    cat "$OUT/lag-$rig.log" "$OUT/lag-$rig-control.log" | cut -c1-400
done
python3 -I tools/f16_lag_resets.py "$CTRL/phosphor" "$OUT/lag-epoch-patched" epoch > "$OUT/lag-epoch-patched.log" 2>&1; note "lag-epoch-patched" $?
python3 -I tools/f16_lag_resets.py "$CTRL/phosphor" "$OUT/lag-switch-patched" switch > "$OUT/lag-switch-patched.log" 2>&1; note "lag-switch-patched" $?
cat "$OUT/lag-epoch-patched.log" "$OUT/lag-switch-patched.log" | cut -c1-400
disk

# ---- 2. identity -------------------------------------------------------------------------------------------------------------------------------
for side in base new; do
    if [[ $side == base ]]; then BIN=$BASE/phosphor; else BIN=$NEW/phosphor; fi
    # 3a: the non-identity transformed scenes (scale 2, a quarter turn, an offset), option off, under API + shader validation
    poll_key "id-xf-$side" "$OUT/id-xf-$side" "$BIN" 'lit-textured-alpha1/xf-candidate=1' 'lit-textured-alpha1/xf-twin=1'
    # 3b: layer sub-material scenes: per-slot transforms inside layer stacks (F15.4 / F15.1), archive on, no shader validation
    mkdir -p "$OUT/id-layers-$side"
    $UVP tools/f15_texture_transform_layers.py --run --binary "$BIN" --out "$OUT/id-layers-$side" --case layer-tex --case layer-mask --case layer-height \
        --case stack-visibility > "$OUT/id-layers-$side.log" 2>&1
    note "id-layers-$side" $?
    # 3c: transformed scenes without shader validation, with the archive: the metal-tt baked pipelines run
    python3 -I $NOVAL --run "$BIN" "$OUT/id-noval-$side" 'lit-textured-alpha1/xf-candidate=1' 'lit-textured-alpha1/xf-twin=1' \
        'lit-textured-alpha1/tt-twin=1' 'lit-textured-alpha1/tt-plain=1' > "$OUT/id-noval-$side.log" 2>&1
    note "id-noval-$side" $?
    # 3e: the earlier identity set (the text said 183 and 185 files), re-measured with a per-family count kept: the three lit keys under validation, the
    # f15 texture transform fixture and decal-normal-plane
    poll_key "id-keys-tt-$side" "$OUT/id-keys-$side/tt" "$BIN" lit-textured-tt
    poll_key "id-keys-lt-$side" "$OUT/id-keys-$side/lt" "$BIN" lit-textured
    poll_key "id-keys-lf-$side" "$OUT/id-keys-$side/lf" "$BIN" lit-features
    mkdir -p "$OUT/id-f15xf-$side" "$OUT/id-decal-$side"
    $UVP tools/f15_texture_transform_check.py --run --binary "$BIN" --out "$OUT/id-f15xf-$side" > "$OUT/id-f15xf-$side.log" 2>&1; note "id-f15xf-$side" $?
    python3 -I tools/run_checked.py --record "$OUT/id-decal-$side/run" --timeout 300 -- "$BIN" --scene procedural --bench 2 \
        --material-scenario decal-normal-plane --render-path visibility --geometry-path mesh --resolution 1280x720 --frames 64 --warmup 0 --fixed-timestep \
        --lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync --offscreen --no-pipeline-archive --capture-linear "$OUT/id-decal-$side/decal.pfm" \
        --capture-linear-frame 63 --report "$OUT/id-decal-$side/report.json" > "$OUT/id-decal-$side.log" 2>&1
    note "id-decal-$side" $?
    disk
done
for family in keys f15xf decal; do
    python3 -I $COMPARE "$OUT/id-$family-base" "$OUT/id-$family-new" > "$OUT/id-$family-compare.txt" 2>&1; note "id-$family-compare" $?
done
tail -4 "$OUT/id-keys-compare.txt" "$OUT/id-f15xf-compare.txt" "$OUT/id-decal-compare.txt" | cut -c1-300
python3 -I $COMPARE "$OUT/id-xf-base" "$OUT/id-xf-new" > "$OUT/id-xf-compare.txt" 2>&1; note id-xf-compare $?
python3 -I $COMPARE "$OUT/id-layers-base" "$OUT/id-layers-new" > "$OUT/id-layers-compare.txt" 2>&1; note id-layers-compare $?
python3 -I $NOVAL --compare "$OUT/id-noval-base" "$OUT/id-noval-new" > "$OUT/id-noval-compare.txt" 2>&1; note id-noval-compare $?
tail -3 "$OUT/id-xf-compare.txt" "$OUT/id-layers-compare.txt" "$OUT/id-noval-compare.txt" | cut -c1-300

# ---- 5. the pure OIT keys (the composite shader changed in 7eb21183), option off, API + shader validation ------------------------------------------
OIT=(oit-planes-1 oit-planes-2 oit-planes-3 oit-planes-4 oit-occluded cull-classes oit-absorbers oit-absorbers/order=sorted oit-absorbers/order=front
     oit-quads oit-quads/order=sorted cull-mixed-overflow blend-fog oit-partial-render lit-grid-half reactive-pane)
for side in base new; do
    if [[ $side == base ]]; then BIN=$BASE/phosphor; else BIN=$NEW/phosphor; fi
    mkdir -p "$OUT/oit-$side"
    for key in $OIT; do
        poll_key "oit-$side-${key//\//_}" "$OUT/oit-$side/${key//[\/=]/_}" "$BIN" "$key"
    done
    disk
done
python3 -I $COMPARE "$OUT/oit-base" "$OUT/oit-new" > "$OUT/oit-compare.txt" 2>&1; note oit-compare $?
tail -8 "$OUT/oit-compare.txt" | cut -c1-300
echo "=== batch r3 end $(date)"
echo BATCH-R3-DONE
