#!/usr/bin/env bash
# visual_check.sh -- regression check of every test bench:
#   * Metal API + shader validation must print nothing,
#   * the capture must match the reference image pixel for pixel.
#
#   tools/visual_check.sh [build-dir] [reference-dir] [--update]
#
# EXTRA_ARGS (environment) is appended to every run, e.g.
# EXTRA_ARGS=--debug-graph-transients (its GRAPH-TRANSIENTS line is expected; --debug-async-compute: ASYNC-COMPUTE).
# BENCH8_ARGS (environment, default empty) is appended to bench 8 only
# ("1M Instances"): under API + shader validation the 1M-instance default
# can be slow; if a run exceeds ~2 minutes use BENCH8_ARGS="--instances 100000"
# (the scene is a different size then, so references must be taken with the
# same value).
# Defaults: build (Debug), build/reference.  --update (re)creates the
# references instead of comparing.  Captures use --fixed-timestep and the
# same frame count, so animated benches are deterministic; --inject-input
# proves that keyboard/mouse input cannot change a capture.
# --pipeline-sync: the capture always uses each pipeline's final variant.  Without it the frame
# drew with whichever pipeline had finished compiling by the capture frame: under shader
# validation (no archive) and machine load the forward variant was still compiling after 31
# frames, the generic fallback drew every frame, and benches 1/2/3/6/7 differed by 9/1/5/9/25
# pixels of delta 1 (the codegen difference F3.3 allows between generic and variant, checked by
# variant_check.sh) on 264b552 and on the texture-transform tree alike (F15 ticket 24, 2026-11-15).
# --no-pipeline-archive: Metal rejects archive lookups under shader validation (the app already disables the archive
# then); passed explicitly by the rule of F16 closure decision D1 (no change of behaviour).
set -euo pipefail

build_dir=${1:-build}
ref_dir=${2:-build/reference}
update=${3:-}
app="$build_dir/phosphor"
diff_tool="$build_dir/image_diff"
out_dir="$build_dir/visual-check"
warmup=30

[[ -x "$app" && -x "$diff_tool" ]] || { echo "error: build $app and $diff_tool first" >&2; exit 2; }
mkdir -p "$out_dir" "$ref_dir"

failures=0
for bench in 1 2 3 4 5 6 7 8; do
    capture="$out_dir/bench$bench.png"
    log="$out_dir/bench$bench.log"
    status=0
    extra_bench_args=""
    [[ "$bench" == 8 ]] && extra_bench_args=${BENCH8_ARGS:-}
    MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER_WARNING_MODE=nslog \
        "$app" --scene procedural --bench "$bench" --warmup "$warmup" --frames 1 --no-ui --fixed-timestep --inject-input --pipeline-sync --no-pipeline-archive \
        ${EXTRA_ARGS:-} ${extra_bench_args:-} --capture "$capture" >"$log" 2>&1 || status=$?
    # Anything besides our INFO lines, the BENCH/PIPELINES/STARTUP/SWITCH
    # summaries and the two "Validation Enabled" banners is a problem.
    messages=$(grep -Ev '^\[INFO\]|^BENCH|^SCENE|^RT [0-9]+ BLAS |^RT checks [1-9][0-9]* failures 0 \| PASS$|^RT check frame .* \| PASS$|^RT visibility frame .* \| MEASURED$|^EXIT 0$|^MESHLET |^MESHLETS .*PASS|^GPU-SCENE .*PASS|^GRAPH-TRANSIENTS|^ASYNC-COMPUTE|^PIPELINES|^STARTUP|^SWITCH|Validation Enabled|^\[WARN\].*compiler service interrupted, retry|^\[WARN\].*blended materials rendered opaque: [0-9]+ instance\(s\) \(--transparency off\)$|^\[WARN\].*blended materials rendered opaque: [0-9]+ instance\(s\) \(legacy forward path\)$|^\[WARN\].*Transparent draw skipped: |^TRANSPARENCY-GATE held-frames |^TRANSPARENCY-ACTIVATION frame |^TRANSPARENCY-ROUTE-HOLD edits [0-9]+ \| placements [0-9]+ \| held-last [0-9]+$|^\[WARN\].*Transparent order kernel .* threads per threadgroup, needs |^\[WARN\].*overflow skip not served \(skip pipeline not final\)|^PARTICLES checks [0-9]+ \| failures 0 \| PASS$|^PARTICLES frame [0-9]+ step [0-9]+ \| count ok \| order ok \| drops ok \| state ok( \([0-9]+ skipped: depth collision\))? \| sort ok \(slices [0-9]+, control [0-9]+\) \| PASS$|^PARTICLES frame [0-9]+ step [0-9]+ \| count ok \| order ok \| drops ok \| state ok( \([0-9]+ skipped: depth collision\))? \| sort ok \(identity\) \| PASS$|^LIGHTING check frame [0-9]+ \| PASS$|^DECALS check frame [0-9]+ \| PASS missing 0 outside-band 0 band 0 counter [0-9]+ nonzero [0-9]+$|^DECALS check frame [0-9]+ \| absent$|^DECALS rows frame [0-9]+ \| PASS attached [0-9]+ mismatched 0 rejected [0-9]+ counter [0-9]+$|^DEPTHCOPY frame [0-9]+ \| texels [0-9]+ x [0-9]+ \| mismatches 0 \| PASS$|^METALFX-LIFETIME .* \| PASS$|^\[WARN\].*: overflow skip not served \(--debug-transparency-corrupt overflow-opaque\); transparent instances are drawn opaque by this pass if the frame overflows$|^LOBE-GUIDE check frame [0-9]+ \| pixels [0-9]+ extended [0-9]+ base [0-9]+ unverified [0-9]+ \| PASS$|^LOBE-GUIDE check frame [0-9]+ \| scene has no material features: guide not allocated \| PASS$|^LOBE-GUIDE-ALLOCATION frame [0-9]+ \| cause activation \| allocations [0-9]+-[0-9]+ \| bytes [0-9]+ \| measured [01]$|^[0-9-]+ [0-9:.]+ phosphor\[[0-9]+:[0-9]+\] Render Pipeline with Descriptor Validation$|^[0-9-]+ [0-9:.]+ phosphor\[[0-9]+:[0-9]+\] Render Pipeline Descriptor for Specialization Validation$|^[0-9-]+ [0-9:.]+ phosphor\[[0-9]+:[0-9]+\] Render Pipeline by Specialization with Descriptor Validation$|^blend state set to disabled, but blending substate set to Unspecialized\. Blending substate is ignored\.$|^\[WARN\].*decal_scene\.cpp:[0-9]+: decal entity [0-9]+ rejected: the attached instance was destroyed or its id recycled \(incarnation mismatch\)$|^\[WARN\].*gpu_scene_buffers\.cpp:[0-9]+: GPU scene buffers reallocated during the frame loop: full re-upload$|^\[WARN\].*Per-pass GPU statistics hold [0-9]+ of [0-9]+ measured frames: compiling the frame graph restarts them$' "$log" | grep -c . || true)
    # F3: every pipeline must have been built (the PIPELINES summary line).
    pipeline_failures=$(sed -nE 's/^PIPELINES .*\| failures ([0-9]+) .*/\1/p' "$log")
    if [[ "${pipeline_failures:-missing}" != "0" ]]; then
        messages=$((messages + 1))
        echo "bench $bench: PIPELINES line missing or failures=${pipeline_failures:-?}"
    fi

    if [[ "$update" == "--update" ]]; then
        if [[ $status -eq 0 && $messages -eq 0 ]]; then
            cp "$capture" "$ref_dir/bench$bench.png"
            result="reference updated"
        else
            result="reference preserved: failed execution"
        fi
    else
        result=$("$diff_tool" "$ref_dir/bench$bench.png" "$capture" --diff "$out_dir/bench$bench-diff.png") || failures=$((failures + 1))
    fi
    if [[ $status -ne 0 || $messages -ne 0 ]]; then
        failures=$((failures + 1))
        echo "bench $bench: FAIL exit=$status, $messages validation/log messages (see $log)"
    else
        echo "bench $bench: $result"
    fi
done

if [[ $failures -ne 0 ]]; then
    echo "visual check: $failures failure(s)"
    exit 1
fi
echo "visual check: all benches pass"
