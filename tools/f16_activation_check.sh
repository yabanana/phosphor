#!/usr/bin/env bash
# f16_activation_check.sh -- check that a runtime activation causes no frame hitch (F16 directive R26): runs the app with the
# app arguments of the caller (a bench with --material-toggle-every N, a rig that toggles its own scene), records the frame trace and
# prints the app's SWITCH and PIPELINES report lines.  The logic of tools/hitch_check.sh, WITHOUT --switch-every and WITHOUT
# --pipeline-sync: an activation must not compile on the render thread (decision 11's stated exception: with --pipeline-sync the
# compiles run there by definition); a caller that needs that control passes --pipeline-sync among the app arguments.
#
#   bash tools/f16_activation_check.sh BUILD FRAMES [app args...]
#
# The signature is cited verbatim by tickets 22, 24, 27b and 38c.  The script takes NO lock and starts exactly ONE `phosphor`
# process: its callers hold the GPU lock (python3 tools/gpu_lock.py bash tools/f16_activation_check.sh ... or tools/f16_check.py).
# It is committed without the executable bit: invoke it with `bash`.
# Runs BUILD/phosphor --frames FRAMES --warmup 120 --no-vsync --no-ui --frame-trace BUILD/activation-trace.csv plus the app arguments.
# The first 120 frames are a warm-up (not measured; the window appearing costs event-pump time).  Keep the window visible while it runs.
# With --frame-trace the app always prints the SWITCH line (the bench toggle event is recorded as a switch with fromBench == toBench,
# src/app/engine.cpp), so `SWITCH n=0` means "no switch record" and a missing line the same: both exit 1.
# Exit 0: at least one switch record and "hitches 0".  Exit 1: hitches > 0, no switch record, or the app failed.  Exit 2: usage.
set -euo pipefail

if (( $# < 2 )); then
    echo "usage: bash $0 BUILD FRAMES [app args...]" >&2
    exit 2
fi
build_dir=$1
frames=$2
shift 2
app="$build_dir/phosphor"
csv="$build_dir/activation-trace.csv"
log=$(mktemp)
trap 'rm -f "$log"' EXIT

[[ -x "$app" ]] || { echo "FAIL: $app not found (configure with -DCMAKE_BUILD_TYPE=Release)" >&2; exit 1; }

env -u MTL_DEBUG_LAYER -u MTL_SHADER_VALIDATION \
    "$app" --frames "$frames" --warmup 120 --no-vsync --no-ui --frame-trace "$csv" "$@" >"$log" 2>&1 || {
    cat "$log" >&2
    echo "FAIL: $app exited with a failure" >&2
    exit 1
}

grep -E '^(SWITCH|PIPELINES) ' "$log" || true

switch_line=$(grep -E '^SWITCH ' "$log" | tail -n 1 || true)
[[ -n "$switch_line" ]] || { echo "FAIL: no switch record (no SWITCH line in the app output)" >&2; exit 1; }
records=$(sed -nE 's/^SWITCH n=([0-9]+).*/\1/p' <<<"$switch_line")
[[ -n "$records" ]] || { echo "FAIL: cannot parse the switch count from: $switch_line" >&2; exit 1; }
if (( records == 0 )); then
    echo "FAIL: no switch record (SWITCH n=0: the run toggled nothing; trace: $csv)" >&2
    exit 1
fi
hitches=$(sed -nE 's/.* hitches ([0-9]+).*/\1/p' <<<"$switch_line")
[[ -n "$hitches" ]] || { echo "FAIL: cannot parse hitches from: $switch_line" >&2; exit 1; }

if (( hitches > 0 )); then
    echo "FAIL: $hitches switch(es) with hitches (trace: $csv)" >&2
    exit 1
fi
echo "OK: $records switch record(s), no hitches (trace: $csv)"
