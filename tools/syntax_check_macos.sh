#!/usr/bin/env bash
# F16 01a: macOS emulation of the non-Apple `metal_syntax_check` target (cmake/MetalSyntaxCheck.cmake): the same flags and
# stubs, -fsyntax-only, over src/platform/metal, src/app, src/imgui and src/main.cpp.  CPU only (it compiles nothing).
# Limitation: __APPLE__ stays defined (macOS clang + SDK), so Linux-only #if branches are not compiled.
#
# usage: syntax_check_macos.sh [--strict] [BUILD]
#   BUILD  a configured build folder (default build/f16-writer): the dependency folders come from its CMakeCache.txt
#          (FETCHCONTENT_SOURCE_DIR_METAL_CPP, _GLM, _IMGUI, _TINYGLTF, and _SDL3 when present), falling back to
#          BUILD/_deps/<name>-src; BUILD/generated is the generated-header folder.
#   --strict  a failure of a KNOWN_FAIL file counts too (the record view: 48 of 49 files pass on the f16-base tree).
# Output ends with: syntax check: N files, F failed (K known), W warnings
# Exit: 0 when no file outside KNOWN_FAIL failed (with --strict: no file failed), 1 otherwise, 2 usage.
# Portable: bash 3.2 and zsh.

KNOWN_FAIL=("src/platform/metal/metalfx_lifetime.cpp")

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd -P)"
cd "$ROOT" || exit 2

STRICT=0
BUILD=""
for arg in "$@"; do
    case "$arg" in
        --strict) STRICT=1 ;;
        -*) echo "usage: syntax_check_macos.sh [--strict] [BUILD]" >&2; exit 2 ;;
        *) BUILD="$arg" ;;
    esac
done
[ -n "$BUILD" ] || BUILD="build/f16-writer"
[ -d "$BUILD" ] || { echo "no build folder $BUILD" >&2; exit 2; }

cache_value() {
    [ -f "$BUILD/CMakeCache.txt" ] || return 0
    sed -n "s/^$1:[A-Z]*=//p" "$BUILD/CMakeCache.txt" | head -1
}

# dep_dir CACHE_NAME DIR_NAME: the cache entry FETCHCONTENT_SOURCE_DIR_<CACHE_NAME>, else BUILD/_deps/<DIR_NAME>-src
dep_dir() {
    local value
    value="$(cache_value "FETCHCONTENT_SOURCE_DIR_$1")"
    if [ -z "$value" ]; then
        value="$BUILD/_deps/$2-src"
    fi
    printf '%s' "$value"
}

METAL_CPP="$(dep_dir METAL_CPP metal_cpp)"
GLM="$(dep_dir GLM glm)"
IMGUI="$(dep_dir IMGUI imgui)"
TINYGLTF="$(dep_dir TINYGLTF tinygltf)"
SDL3="$(cache_value FETCHCONTENT_SOURCE_DIR_SDL3)"

FLAGS=(-std=c++20 -fsyntax-only -fblocks -Wall -Wextra -Wno-unused-parameter
    -DGLM_FORCE_DEPTH_ZERO_TO_ONE -DGLM_FORCE_RADIANS -DGLM_ENABLE_EXPERIMENTAL
    -DPHOSPHOR_METAL_SYNTAX_CHECK
    -isystem tools/apple-sdk-stubs
    -isystem "$METAL_CPP" -isystem "$GLM" -isystem "$IMGUI" -isystem "$IMGUI/backends" -isystem "$TINYGLTF"
    -isystem /opt/homebrew/include
    -I src -I "$BUILD/generated")
if [ -n "$SDL3" ]; then
    FLAGS=("${FLAGS[@]}" -isystem "$SDL3/include")
fi

is_known() {
    local k
    for k in "${KNOWN_FAIL[@]}"; do
        [ "$k" = "$1" ] && return 0
    done
    return 1
}

n=0
failed=0
known=0
warn=0
unexpected=0
for f in src/platform/metal/*.cpp src/app/*.cpp src/imgui/*.cpp src/main.cpp; do
    [ -f "$f" ] || continue
    n=$((n + 1))
    rc=0
    out="$(clang++ "${FLAGS[@]}" "$f" 2>&1)" || rc=$?
    if [ "$rc" -ne 0 ]; then
        failed=$((failed + 1))
        if is_known "$f"; then
            known=$((known + 1))
            echo "KNOWN FAIL $f"
            printf '%s\n' "$out" | head -3 | sed 's/error:/diagnostic:/'
            [ "$STRICT" -eq 1 ] && unexpected=$((unexpected + 1))
        else
            unexpected=$((unexpected + 1))
            echo "FAIL $f"
            printf '%s\n' "$out" | head -20
        fi
    fi
    w="$(printf '%s\n' "$out" | grep -c "warning:")" || true
    if [ "${w:-0}" -gt 0 ]; then
        warn=$((warn + w))
        echo "WARN $f: $w"
        printf '%s\n' "$out" | grep "warning:" | head -5
    fi
done
echo "syntax check: $n files, $failed failed ($known known), $warn warnings"
[ "$unexpected" -eq 0 ]
