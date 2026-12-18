#!/usr/bin/env bash
# archive_check.sh -- F3.5 miss scenarios with REAL pipeline archives.
#
#   tools/archive_check.sh [build-dir] [reference-dir]
#
# Every scenario runs bench 1 under Metal API + shader validation with an
# explicit --pipeline-archive, parses the app's PIPELINES line (requests,
# archive hits / misses / unavailable, compiler calls), compares the capture
# with a baseline captured in the SAME mode without any archive (0 pixels
# may differ: a miss or an unavailable archive only changes HOW a pipeline is
# obtained, never the image) and counts unexpected log lines (must be 0).
# The visual_check reference (taken under shader validation) is compared
# with that baseline for information only: shader-validation instrumentation
# may change a few pixels by one LSB (measured F15, 2026-11-13: bench 1,
# 12 px, max delta 1; docs/research/2026-11-13-f15-shader-validation-constant-arrays.md).
#
# Scenarios (all archives are built here with metal-tt from the build's
# substituted pipelines script, $build/shaders/pipelines.mtl4-json):
#   full     the build's archive: nothing may miss or be unavailable
#            (compiler calls are reported; ideally 0).
#   a        foreign-OS archive from $CI_ARCHIVE (e.g. the pipeline-archive-
#            macos26 CI artifact opened on a newer macOS): the OS rejects it
#            at open, so every result is "unavailable".  SKIP if unset.
#   b        archive built with -arch applegpu_g16s only (no slice for the
#            local GPU): rejected at open -> unavailable.
#   c        partial archive: the compute descriptors of the graph-debug
#            kernels (debug_*) are removed from the script.  Without
#            --debug-graph-transients the kernels are never requested, so
#            misses must stay 0 (negative control); with it, misses must equal
#            the number of dropped descriptors.
#   d        stale archive: built from a metallib in which one shared material constant
#            was changed.  metal-tt keys are derived from the
#            library contents per function, so exactly the pipelines using
#            forward_vs / forward_fs miss (count taken from the script) and
#            the others still hit.  The app runs with the real metallib.
#   e        nonexistent archive path -> unavailable.
#
# Expected counts that depend on the app are derived from the script (JSON)
# or from the full run, never hard-coded.  Exit 1 if any scenario fails.
# Needs: jq, xcrun metal / metal-tt.  Default dirs: build, build/reference.
# Environment: CI_ARCHIVE=<file> enables scenario a.
set -euo pipefail

build_dir=${1:-build}
ref_dir=${2:-build/reference}
repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
app="$build_dir/phosphor"
diff_tool="$build_dir/image_diff"
script_json="$build_dir/shaders/pipelines.mtl4-json"
metallib="$build_dir/shaders/phosphor.metallib"
full_archive="$build_dir/shaders/phosphor-archive.metallib"
out_dir="$build_dir/archive-check"
warmup=30

command -v jq >/dev/null || { echo "error: jq is required" >&2; exit 2; }
# The build's own Metal toolchain (CMake PHOSPHOR_METAL_TOOLCHAIN_DIR, F16 closure attempt 7): the archives and the stale
# metallib must come from the compiler that built $metallib, else every metal-tt key differs and scenario d misses
# all 18 pipelines (2026-12-15: build pinned to metal 32023.922, xcrun resolving 32023.928 after the Xcode 27.3 update).
metal_toolchain=$(sed -nE 's/^PHOSPHOR_METAL_TOOLCHAIN_DIR:[A-Z]+=(.+)$/\1/p' "$build_dir/CMakeCache.txt" 2>/dev/null || true)
metal_tool() {
    local tool=$1; shift
    if [[ -n "$metal_toolchain" ]]; then "$metal_toolchain/usr/bin/$tool" "$@"; else xcrun -sdk macosx "$tool" "$@"; fi
}
[[ -z "$metal_toolchain" || -x "$metal_toolchain/usr/bin/metal-tt" ]] \
    || { echo "error: PHOSPHOR_METAL_TOOLCHAIN_DIR=$metal_toolchain (from $build_dir/CMakeCache.txt) has no usr/bin/metal-tt" >&2; exit 2; }
for f in "$app" "$diff_tool"; do [[ -x "$f" ]] || { echo "error: build $f first" >&2; exit 2; }; done
for f in "$script_json" "$metallib" "$full_archive" "$ref_dir/bench1.png"; do
    [[ -f "$f" ]] || { echo "error: missing $f (build all targets; tools/visual_check.sh --update for the reference)" >&2; exit 2; }
done
rm -rf "$out_dir"
mkdir -p "$out_dir"
# Same-mode baseline: API validation only, no archive (every pipeline compiled).  --pipeline-sync: the
# baseline is always drawn with the final pipelines.  Without it, under machine load, the forward variant
# could still be compiling at the capture frame and the generic fallback drew the baseline (9 px of delta 1 on
# bench 1, the F3.3 generic-vs-variant codegen difference; F15 ticket 24, 2026-11-15).
baseline="$out_dir/baseline-noarchive.png"
MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_WARNING_MODE=nslog \
    "$app" --bench 1 --warmup "$warmup" --frames 1 --no-ui --fixed-timestep --no-pipeline-archive --pipeline-sync \
    --capture "$baseline" >"$out_dir/baseline-noarchive.log" 2>&1 || { echo "error: baseline capture failed" >&2; exit 2; }
echo "baseline vs visual_check reference (cross-mode, information only): $("$diff_tool" "$ref_dir/bench1.png" "$baseline" 2>&1 | tail -1)"
# Absolute paths: metal-tt resolves the library path in the script.
metallib=$(cd "$(dirname "$metallib")" && pwd)/$(basename "$metallib")

native_arch=$(metal_tool metal-arch 2>/dev/null || true)
host_os=$(sw_vers -productVersion)
[[ $host_os =~ ^[0-9]+\.[0-9]+ ]] || { echo "error: cannot read the host macOS version (sw_vers)" >&2; exit 2; }

failures=0

# make_script IN OUT [LIBRARY]: copy of a script whose library path is LIBRARY.
make_script() {
    jq --arg p "${3:-$metallib}" '.libraries |= map(.path = $p)' "$1" >"$2"
}
# make_archive SCRIPT OUT [ARCH]
make_archive() {
    local arch=()
    [[ -n "${3:-}" ]] && arch=(-arch "$3")
    # ${arr[@]+...}: empty arrays are "unbound" for bash 3.2 (macOS /bin/bash) under set -u.
    # -macos-version-min: the host OS, as PipelineArchive.cmake builds the full archive (run outside xcrun, the pinned
    # toolchain's metal-tt otherwise defaults to macOS 13.0 and refuses applegpu_g16s; attempt 7 row 6.1 r2).
    metal_tool metal-tt "$1" -macos-version-min "$host_os" ${arch[@]+"${arch[@]}"} -o "$2" >"$2.log" 2>&1 \
        || { echo "error: metal-tt failed for $1:" >&2; cat "$2.log" >&2; exit 2; }
}

# run_case NAME ARCHIVE ALLOW_ARCHIVE_WARNINGS [app args...]
# Sets: requests hits misses unavailable compiler_calls messages status pixels.
run_case() {
    local name=$1 archive=$2 allow_warn=$3
    shift 3
    local capture="$out_dir/$name.png" log="$out_dir/$name.log"
    status=0
    # API validation only: Metal rejects every MTL4Archive lookup under shader
    # validation ("MTL4Archive instances are not compatible with Metal shader
    # validation"), which would turn every scenario into "unavailable".
    MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_WARNING_MODE=nslog \
        "$app" --bench 1 --warmup "$warmup" --frames 1 --no-ui --fixed-timestep \
        --pipeline-archive "$archive" "$@" --capture "$capture" >"$log" 2>&1 || status=$?
    local line
    line=$(grep -m1 '^PIPELINES' "$log" || true)
    requests=$(sed -nE 's/.*requests ([0-9]+).*/\1/p' <<<"$line")
    hits=$(sed -nE 's/.*archive hits ([0-9]+),.*/\1/p' <<<"$line")
    misses=$(sed -nE 's/.*misses ([0-9]+),.*/\1/p' <<<"$line")
    unavailable=$(sed -nE 's/.*unavailable ([0-9]+).*/\1/p' <<<"$line")
    compiler_calls=$(sed -nE 's/.*compiler calls ([0-9]+).*/\1/p' <<<"$line")
    : "${requests:=?}" "${hits:=?}" "${misses:=?}" "${unavailable:=?}" "${compiler_calls:=?}"
    # Anything besides INFO / BENCH / PIPELINES / SWITCH lines and the
    # "Validation Enabled" banners is a problem.  A rejected archive may be
    # reported by the app as a warning mentioning the archive: tolerated only
    # in the scenarios that expect a rejection.
    local ignore='^\[INFO\]|^BENCH|^SCENE|^EXIT 0$|^MESHLET |^PIPELINES|^STARTUP|^SWITCH|^GRAPH-TRANSIENTS|^ASYNC-COMPUTE|Validation Enabled|^\[WARN\].*compiler service interrupted, retry'
    [[ $allow_warn == 1 ]] && ignore="$ignore|^\[WARN\].*[Aa]rchive"
    messages=$(grep -Ev "$ignore" "$log" | grep -c . || true)
    # The scenario run itself is asynchronous (its counters are what is checked).  When a fallback object drew
    # any frame (PIPELINES "fallbacks F (draws D)" with D > 0: a missed or unavailable pipeline still compiling
    # at the capture frame), its image depends on compile timing, so the pixels are compared on a second,
    # synchronous capture of the same scenario (archive hits still come from the archive).
    local fallback_draws
    fallback_draws=$(sed -nE 's/.*fallbacks [0-9]+ \(draws ([0-9]+)\).*/\1/p' <<<"$line")
    if [[ -n "$fallback_draws" && "$fallback_draws" != 0 ]]; then
        MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_WARNING_MODE=nslog \
            "$app" --bench 1 --warmup "$warmup" --frames 1 --no-ui --fixed-timestep \
            --pipeline-archive "$archive" "$@" --pipeline-sync --capture "$out_dir/$name-sync.png" >"$out_dir/$name-sync.log" 2>&1 || status=$?
        capture="$out_dir/$name-sync.png"
        echo "    ($name: $fallback_draws fallback draws in the asynchronous run; pixels compared on the synchronous capture)"
    fi
    diff_ok=1
    pixels=$("$diff_tool" "$baseline" "$capture" --diff "$out_dir/$name-diff.png" 2>&1) || diff_ok=0
}

# verdict NAME DETAILS [failure reasons...]: prints PASS/FAIL for the last run.
verdict() {
    local name=$1 details=$2 problems=("${@:3}")
    [[ $status -eq 0 ]] || problems+=("exit status $status")
    [[ $messages -eq 0 ]] || problems+=("$messages unexpected log lines (see $out_dir/$name.log)")
    [[ $requests != '?' ]] || problems+=("no PIPELINES line in the log")
    [[ $diff_ok -eq 1 ]] || problems+=("capture differs from the same-mode no-archive baseline: $pixels")
    local summary="requests $requests hits $hits misses $misses unavailable $unavailable compiler calls $compiler_calls; $details"
    if [[ ${#problems[@]} -eq 0 ]]; then
        echo "$name: PASS ($summary)"
    else
        failures=$((failures + 1))
        echo "$name: FAIL ($summary)"
        printf '    - %s\n' ${problems[@]+"${problems[@]}"}
    fi
}

# --- full ---------------------------------------------------------------
run_case full "$full_archive" 0
problems=()
[[ $misses == 0 ]] || problems+=("misses $misses != 0")
[[ $unavailable == 0 ]] || problems+=("unavailable $unavailable != 0")
[[ $hits != 0 && $hits != '?' ]] || problems+=("no archive hit at all")
verdict full "compiler calls reported only" ${problems[@]+"${problems[@]}"}

# --- a: foreign-OS archive ------------------------------------------------
if [[ -n "${CI_ARCHIVE:-}" && -f "${CI_ARCHIVE:-}" ]]; then
    run_case a-foreign-os "$CI_ARCHIVE" 1
    problems=()
    [[ $unavailable != 0 && $unavailable != '?' ]] || problems+=("nothing reported unavailable")
    [[ $hits == 0 ]] || problems+=("hits $hits != 0")
    [[ $misses == 0 ]] || problems+=("misses $misses != 0 (a rejected archive is unavailable, not a miss)")
    verdict a-foreign-os "archive $CI_ARCHIVE; unavailable vs requests $unavailable/$requests" ${problems[@]+"${problems[@]}"}
else
    echo "a-foreign-os: SKIP (set CI_ARCHIVE to the pipeline-archive-macos26 CI artifact)"
fi

# --- b: archive without the local GPU slice --------------------------------
if [[ -n "$native_arch" ]]; then
    foreign_arch=applegpu_g16s
    [[ $native_arch != "$foreign_arch" ]] || foreign_arch=applegpu_g17s
    make_archive "$script_json" "$out_dir/b.metallib" "$foreign_arch"
    run_case b-foreign-arch "$out_dir/b.metallib" 1
    problems=()
    [[ $unavailable != 0 && $unavailable != '?' ]] || problems+=("nothing reported unavailable")
    [[ $hits == 0 ]] || problems+=("hits $hits != 0")
    [[ $misses == 0 ]] || problems+=("misses $misses != 0")
    verdict b-foreign-arch "archive only for $foreign_arch, local $native_arch; unavailable vs requests $unavailable/$requests" ${problems[@]+"${problems[@]}"}
else
    echo "b-foreign-arch: SKIP (xcrun metal-arch failed)"
fi

# --- c: partial archive ------------------------------------------------------
# Drop the compute descriptors whose function name is debug_*; follow the
# "fnd:<label>" references (labels are the function descriptors' labels).
# shellcheck disable=SC2016 # jq program, $drop is a jq variable
debug_filter='
    [.function_descriptors.library_function_descriptors[]
       | select(.name | test("^debug_(fill|reduce|expand|checksum)$")) | "fnd:" + .label] as $drop
  | .pipeline_descriptors.compute_pipeline_descriptors |=
      map(select(.compute_function_descriptor as $f | $drop | index($f) | not))'
dropped=$(jq '
    [.function_descriptors.library_function_descriptors[]
       | select(.name | test("^debug_(fill|reduce|expand|checksum)$")) | "fnd:" + .label] as $drop
  | [.pipeline_descriptors.compute_pipeline_descriptors[]
       | select(.compute_function_descriptor as $f | $drop | index($f))] | length' "$script_json")
jq "$debug_filter" "$script_json" >"$out_dir/c.mtl4-json"
make_archive "$out_dir/c.mtl4-json" "$out_dir/c.metallib" "$native_arch"
if [[ $dropped -eq 0 ]]; then
    echo "c-partial: SKIP (the script has no debug_* compute descriptors; re-harvest with the whole table)"
else
    run_case c-partial-nodbg "$out_dir/c.metallib" 0
    problems=()
    [[ $misses == 0 ]] || problems+=("misses $misses != 0 (negative control: dropped kernels are not requested)")
    [[ $unavailable == 0 ]] || problems+=("unavailable $unavailable != 0")
    verdict c-partial-nodbg "$dropped debug descriptors dropped, not requested" ${problems[@]+"${problems[@]}"}

    run_case c-partial-dbg "$out_dir/c.metallib" 0 --debug-graph-transients
    problems=()
    [[ $misses == "$dropped" ]] || problems+=("misses $misses != dropped descriptors $dropped")
    [[ $unavailable == 0 ]] || problems+=("unavailable $unavailable != 0")
    verdict c-partial-dbg "$dropped debug descriptors dropped, requested with --debug-graph-transients" ${problems[@]+"${problems[@]}"}
fi

# --- d: stale archive (modified metallib) ------------------------------------
# Change one shared material constant, compile exactly like App.cmake (same
# flags, deployment target from the build's cache) and translate the script
# against that metallib.  Expected misses = the requested pipelines that use
# forward_vs or forward_fs; every other requested pipeline must still hit.
stale_dir="$out_dir/stale"
mkdir -p "$stale_dir"
cp "$repo_dir"/shaders/*.metal "$stale_dir/"
cp "$repo_dir"/shaders/*.h "$stale_dir/"
# Textual includes other than headers (F15 COLOR_0: forward_surface.inc / forward_plain.inc instantiate the forward stages twice).
for inc in "$repo_dir"/shaders/*.inc; do [[ -e "$inc" ]] && cp "$inc" "$stale_dir/"; done
# Shader headers in subdirectories (F15: shaders/materials/).
for sub in "$repo_dir"/shaders/*/; do cp -R "${sub%/}" "$stale_dir/"; done
if ! sed -i.bak 's/float3(0\.30, 0\.36, 0\.45)/float3(0.31, 0.36, 0.45)/' "$stale_dir/material_shading.h" \
    || cmp -s "$stale_dir/material_shading.h" "$repo_dir/shaders/material_shading.h"; then
    echo "d-stale: FAIL (could not modify the material constant; update this script)"
    failures=$((failures + 1))
else
    rm -f "$stale_dir/material_shading.h.bak"
    target=$(sed -nE 's/^CMAKE_OSX_DEPLOYMENT_TARGET:[A-Z]+=(.*)$/\1/p' "$build_dir/CMakeCache.txt")
    airs=()
    # Like App.cmake: the sources material_passes.metal includes (forward, visibility resolve and, since F15
    # ticket 07, the lobe-guide DI kernels) are compiled only through it.
    included=" $(sed -nE 's/^#include "([a-z_]+\.metal)".*/\1/p' "$stale_dir/material_passes.metal" | tr '\n' ' ')"
    # Link order as App.cmake: the four material modules, then (W10-R5) the nine modules that read function constant 28,
    # then every other module alphabetically.  metal-tt cannot translate constant-28 pipelines linked at their alphabetical
    # position ("cannot find private metadata"); keep this list equal to App.cmake's PREPEND order.
    first=(material_passes material_passes_exact material_passes_decals material_passes_exact_decals
           transparency_draw transparency_lit transparency_lit_vc transparency_lit_csm transparency_lit_rt
           meshlet_transparent meshlet_transparent_order transparency_burst forward_overflow_skip)
    sources=()
    for module in "${first[@]}"; do sources+=("$stale_dir/$module.metal"); done
    LC_COLLATE=C # CMake's file(GLOB) sorts by bytes (denoise before denoise_pack); match it
    for src in "$stale_dir"/*.metal; do
        [[ " ${first[*]} " == *" $(basename "$src" .metal) "* ]] && continue
        sources+=("$src")
    done
    for src in "${sources[@]}"; do
        name=$(basename "$src")
        [[ $included == *" $name "* ]] && continue
        # Per-module extra flags, as App.cmake PHOSPHOR_METAL_EXTRA_FLAGS_<name> (F15.2 ticket 21: the exact-maths resolve module).
        extra=()
        [[ $name == material_passes_exact.metal ]] && extra=(-fmetal-math-mode=safe -DPHOSPHOR_EXACT_MODULE=1 -Wno-modules-import-nested-redundant)
        # F16 ticket 38b2: the exact-decal module (defines in the file; it refuses to compile without the flag).
        [[ $name == material_passes_exact_decals.metal ]] && extra=(-fmetal-math-mode=safe)
        metal_tool metal -std=metal4.0 "-mmacosx-version-min=${target:-26.0}" \
            -I "$repo_dir/src" -I "$build_dir/generated" -Wall -fpreserve-invariance ${extra[@]+"${extra[@]}"} -c "$src" -o "${src%.metal}.air" >"$src.log" 2>&1 \
            || { echo "error: compiling $src failed:" >&2; cat "$src.log" >&2; exit 2; }
        airs+=("${src%.metal}.air")
    done
    metal_tool metallib "${airs[@]}" -o "$stale_dir/stale.metallib"
    make_script "$script_json" "$out_dir/d.mtl4-json" "$(cd "$stale_dir" && pwd)/stale.metallib"
    make_archive "$out_dir/d.mtl4-json" "$out_dir/d.metallib" "$native_arch"
    expected_stale=$(jq '
        [.function_descriptors.library_function_descriptors[]
           | select(.name == "forward_vs" or .name == "forward_fs") | "fnd:" + .label] as $fwd
      | ([.pipeline_descriptors.render_pipeline_descriptors[]
            | select((.vertex_function_descriptor as $v | $fwd | index($v))
                  or (.fragment_function_descriptor as $f | $fwd | index($f)))] | length)
      + ([.pipeline_descriptors.compute_pipeline_descriptors[]
            | select(.compute_function_descriptor as $c | $fwd | index($c))] | length)' "$script_json")
    run_case d-stale "$out_dir/d.metallib" 0
    # The run requests only some of those descriptors: the expected misses are
    # the requested pipelines whose label says they are forward pipelines
    # ("Pipeline requested: Forward ..." lines), and every miss must be one.
    d_log="$out_dir/d-stale.log"
    requested_fwd=$(grep -c 'Pipeline requested: Forward' "$d_log" || true)
    missed_other=$(grep 'Pipeline archive miss: ' "$d_log" | grep -vc 'Pipeline archive miss: Forward' || true)
    problems=()
    [[ $expected_stale -gt 0 ]] || problems+=("script has no forward pipeline: nothing to miss")
    [[ $requested_fwd -gt 0 ]] || problems+=("no forward pipeline requested")
    [[ $misses == "$requested_fwd" ]] || problems+=("misses $misses != requested forward pipelines $requested_fwd")
    [[ $missed_other == 0 ]] || problems+=("$missed_other non-forward pipelines missed")
    [[ $hits == $((requests - requested_fwd)) ]] || problems+=("hits $hits != requests $requests minus $requested_fwd")
    [[ $unavailable == 0 ]] || problems+=("unavailable $unavailable != 0")
    verdict d-stale "requested forward pipelines $requested_fwd missed, others hit ($expected_stale forward descriptors in the script)" ${problems[@]+"${problems[@]}"}
fi

# --- e: nonexistent archive ---------------------------------------------------
run_case e-missing "$out_dir/does-not-exist.metallib" 1
problems=()
[[ $unavailable != 0 && $unavailable != '?' ]] || problems+=("nothing reported unavailable")
[[ $hits == 0 ]] || problems+=("hits $hits != 0")
[[ $misses == 0 ]] || problems+=("misses $misses != 0")
verdict e-missing "unavailable vs requests $unavailable/$requests" ${problems[@]+"${problems[@]}"}

echo
if [[ $failures -ne 0 ]]; then
    echo "archive check: $failures failure(s)"
    exit 1
fi
echo "archive check: all scenarios pass"
