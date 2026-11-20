#!/usr/bin/env bash
# F16-D3 runner: the API validation layer in abort mode (.scratch/f16/b0-spec.md section 8).
#
#   bench/f16_spike/d3_debug_layer.sh [path/to/f16_spike]      (default build/release/f16_spike)
#
# Runs `f16_spike --only F16-D3` three times, strictly one after the other, each under /usr/bin/time -l with a timeout:
#   (i)   MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_ERROR_MODE=assert F16_D3_MISUSE=1 -> expected: abort (SIGABRT, status 134) and a
#         new .ips in ~/Library/Logs/DiagnosticReports whose faulting thread shows the misuse call
#   (ii)  MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_ERROR_MODE=nslog  F16_D3_MISUSE=1 -> expected: the process continues, a message is logged
#   (iii) MTL_DEBUG_LAYER=1 without misuse                                      -> expected: clean (status 0, no crash report)
# One summary line per case.  Exit status: 0 = (i) aborted and (iii) is clean; 1 otherwise; 2 = usage / environment error.
# Optional: F16_D3_MISUSE_VALUE=texture selects the alternative misuse (default 1).  F16_D3_TIMEOUT=seconds (default 120).
# Only the PID this script started (and its direct children) is ever killed, after a timeout; nothing is killed by name.

set -u

bin="${1:-build/release/f16_spike}"
timeout_s="${F16_D3_TIMEOUT:-120}"
misuse="${F16_D3_MISUSE_VALUE:-1}"
reports="$HOME/Library/Logs/DiagnosticReports"

if [[ ! -x "$bin" ]]; then
    echo "d3_debug_layer.sh: cannot execute $bin" >&2
    exit 2
fi
work="$(mktemp -d "${TMPDIR:-/tmp}/f16_d3.XXXXXX")" || exit 2
trap 'rm -rf "$work"' EXIT
exe_name="$(basename "$bin")"

list_reports() {
    # newest-first list of crash reports of this executable
    find "$reports" -maxdepth 1 \( -name "${exe_name}-*.ips" -o -name "${exe_name}_*.ips" -o -name "${exe_name}-*.crash" \) 2>/dev/null | sort
}

# run_case NAME ENV... : sets case_status, case_new_ips (path or empty), case_out (stderr+stdout file), case_timed_out
run_case() {
    local name="$1"
    shift
    local out="$work/$name.out"
    local before="$work/$name.before"
    list_reports >"$before"
    case_timed_out=0
    env "$@" /usr/bin/time -l "$bin" --only F16-D3 --runs 1 --out "$work/$name.json" >"$out" 2>&1 &
    local pid=$!
    local waited=0
    while kill -0 "$pid" 2>/dev/null; do
        if ((waited >= timeout_s)); then
            case_timed_out=1
            # the PID started here and its direct children only
            local child
            for child in $(pgrep -P "$pid"); do kill -TERM "$child" 2>/dev/null; done
            kill -TERM "$pid" 2>/dev/null
            break
        fi
        sleep 1
        waited=$((waited + 1))
    done
    wait "$pid"
    case_status=$?
    # the crash reporter writes the .ips a little after the process died: wait up to 20 s when the status says signal
    case_new_ips=""
    local tries=0
    while :; do
        case_new_ips="$(list_reports | comm -13 "$before" - | tail -n 1)"
        if [[ -n "$case_new_ips" ]] || ((tries >= 20)) || ((case_status < 128)); then break; fi
        sleep 1
        tries=$((tries + 1))
    done
    case_out="$out"
}

summary() { # NAME VERDICT
    local name="$1" verdict="$2"
    local sig=""
    if ((case_status > 128)); then sig=" (signal $((case_status - 128)))"; fi
    local ips_note="no new .ips"
    if [[ -n "$case_new_ips" ]]; then ips_note="new .ips $(basename "$case_new_ips")"; fi
    local msg
    msg="$(grep -m1 -i -E 'validation|threadsPerThreadgroup|width|assert|MTLDebug' "$case_out" | cut -c1-160)"
    echo "F16-D3 $name: exit $case_status$sig, timed out $case_timed_out, $ips_note, verdict $verdict, first message: ${msg:-(none)}"
}

fail=0

# (i) assert mode with misuse
run_case assert MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_ERROR_MODE=assert F16_D3_MISUSE="$misuse"
v="UNEXPECTED (no abort)"
if ((case_status == 134)) || ((case_status > 128)); then v="aborted as expected"; else fail=1; fi
summary "(i)   assert + misuse" "$v"
if [[ -n "$case_new_ips" ]]; then
    thread_lines="$(grep -E -m6 'dispatchThreads|MTLDebug|newTexture|validat|Validation' "$case_new_ips" | cut -c1-200 | tr '\n' '|')"
    echo "F16-D3 (i)   crash report $case_new_ips: faulting-thread hints: ${thread_lines:-(none found; read the file)}"
    echo "F16-D3 (i)   termination: $(grep -E -m2 'SIGABRT|EXC_CRASH|"signal"' "$case_new_ips" | tr -s ' ' | tr '\n' '|')"
fi

# (ii) nslog mode with misuse
run_case nslog MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_ERROR_MODE=nslog F16_D3_MISUSE="$misuse"
v="process continued"
if ((case_status > 128)); then v="process died (signal)"; fi
logged="no message found"
if grep -q -i -E 'validation|threadsPerThreadgroup|width|MTLDebug' "$case_out"; then logged="a message was logged"; fi
summary "(ii)  nslog  + misuse" "$v, $logged"

# (iii) layer without misuse
run_case clean MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_ERROR_MODE=assert F16_D3_MISUSE=0
v="clean"
if ((case_status != 0)) || [[ -n "$case_new_ips" ]]; then v="NOT CLEAN"; fail=1; fi
summary "(iii) layer, no misuse" "$v"

for c in assert nslog clean; do
    echo "F16-D3 $c spike lines: $(grep -E 'F16-D3' "$work/$c.out" | cut -c1-200 | tr '\n' '|')"
done
echo "F16-D3 overall: $([[ $fail -eq 0 ]] && echo PASS || echo FAIL)"
exit "$fail"
