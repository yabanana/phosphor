#!/usr/bin/env bash
# The only way F16 writers build (b0-spec 3.2, 4.1).
#   tools/f16_build.sh <preset> [cmake --build args...]
# Takes one heavy-lock slot (weight 1), runs `cmake --build --preset <preset> ...`, writes the output to
# build/f16-build-logs/<preset>-<acquired utc>.log and prints that path.
# Refuses -j/--parallel above 4 (also after a `--` that reaches ninja) and any preset not starting with f16-writer
# (unless F16_BUILD_ALLOW_ANY_PRESET=1, the orchestrator's use).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"

if [[ "${F16_BUILD_INNER:-}" == "1" ]]; then
    # Inside the lock: F16_HEAVY_LOCK_ACQUIRED_UTC names the log (the writer audit matches it to the lock log).
    preset="$1"
    shift
    stamp="${F16_HEAVY_LOCK_ACQUIRED_UTC//[:-]/}"
    logdir="$root/build/f16-build-logs"
    mkdir -p "$logdir"
    log="$logdir/${preset}-${stamp}.log"
    echo "f16_build: log $log"
    cd "$root"
    rc=0
    # Configure once (offline presets) when the preset's build directory has no cache yet.
    # Every F16 preset's binaryDir is build/<preset name> (CMakePresets.json).
    if [[ ! -f "$root/build/$preset/CMakeCache.txt" ]]; then
        cmake --preset "$preset" >"$log" 2>&1 || rc=$?
    fi
    [[ $rc -eq 0 ]] && { cmake --build --preset "$preset" "$@" >>"$log" 2>&1 || rc=$?; }
    if [[ $rc -ne 0 ]]; then
        echo "f16_build: FAILED (exit $rc), last lines of the log:" >&2
        tail -n 40 "$log" >&2
    fi
    exit "$rc"
fi

if [[ $# -lt 1 ]]; then
    echo "usage: tools/f16_build.sh <preset> [cmake --build args...]" >&2
    exit 2
fi
preset="$1"
shift

if [[ "$preset" != f16-writer* && "${F16_BUILD_ALLOW_ANY_PRESET:-}" != "1" ]]; then
    echo "f16_build: refused: preset '$preset' does not start with f16-writer" >&2
    exit 2
fi

check_jobs() {
    local v="$1"
    if [[ ! "$v" =~ ^[0-9]+$ ]] || ((10#$v > 4)) || ((10#$v < 1)); then
        echo "f16_build: refused: job count '$v' (must be 1..4)" >&2
        exit 2
    fi
}

args=("$@")
n=${#args[@]}
for ((i = 0; i < n; i++)); do
    a="${args[i]}"
    case "$a" in
        -j | --parallel)
            if ((i + 1 >= n)); then
                echo "f16_build: refused: $a without a value (unbounded jobs)" >&2
                exit 2
            fi
            check_jobs "${args[i + 1]}"
            ;;
        -j*) check_jobs "${a#-j}" ;;
        --parallel=*) check_jobs "${a#--parallel=}" ;;
    esac
done

holder="build:${preset}:$(basename "$root")"
F16_BUILD_INNER=1 exec python3 -I "$root/tools/heavy_lock.py" run --weight 1 --holder "$holder" -- \
    "$root/tools/f16_build.sh" "$preset" ${args[@]+"${args[@]}"}
