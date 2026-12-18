#!/bin/bash
# F16 closure attempt 7 (WP CTRL follow-up, decision on 09b1.d3): whole-tree negative control of the OIT layout source pin
# (tests/test_oit_layout_pin.cpp), CPU only, without touching the worktree.
#
#   oit_pin_canary.sh [OUTDIR]
#
# The pin is compiled twice against a doctest main with the project's own flags: once with PHOSPHOR_SOURCE_DIR = the worktree (the
# unpatched control, must be green) and once with PHOSPHOR_SOURCE_DIR = an APFS clone of shaders/ and src/renderer/ on which the REAL
# control patch tools/f16_battery/patches/09b1.d3.patch (the nested-struct layout with arrays, the F16-S1 failing form) is applied
# (must be red).  Exit 0 = the canary was MET (control green, patched tree red); 1 = the patched tree was green (the pin cannot see the
# failing form) or the control was red; 2 = tooling failure (patch, compile or link).
# Run it under `python3 -I tools/heavy_lock.py run --weight 1 --holder build:ctrl2-pin -- bash tools/f16_battery/patches/oit_pin_canary.sh`.
set -u
W="$(cd "$(dirname "$0")/../../.." && pwd)"
out="${1:-$W/build/ctrl-canary/oit-pin}"
deps="${PHOSPHOR_DEPS_CACHE:-$HOME/Library/Caches/phosphor-f16/deps}"
rm -rf "$out"; mkdir -p "$out/tree/src/renderer" "$out/tree/tools/f16_battery"
cp -cR "$W/shaders" "$out/tree/shaders"
cp -c "$W/src/renderer/oit_layout.h" "$W/src/renderer/gpu_types.h" "$out/tree/src/renderer/"
cp -cR "$W/tools/f16_battery/patches" "$out/tree/tools/f16_battery/patches"
(cd "$out/tree" && patch -p1 --quiet < "$W/tools/f16_battery/patches/09b1.d3.patch") || { echo "PATCH FAILED 09b1.d3"; exit 2; }
cat > "$out/main.cpp" <<'EOF'
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
EOF
flags=(-std=c++20 -O1 -arch arm64 -mmacosx-version-min=26.0 -Wall -Wextra -Wpedantic -Wno-unused-parameter
  -isystem "$deps/doctest-src" -isystem "$deps/doctest-src/doctest")
for arm in control patched; do
  src="$W"; [ "$arm" = patched ] && src="$out/tree"
  if ! c++ "${flags[@]}" -DPHOSPHOR_SOURCE_DIR=\"$src\" "$W/tests/test_oit_layout_pin.cpp" "$out/main.cpp" -o "$out/pin_$arm" > "$out/$arm.compile.log" 2>&1; then
    echo "COMPILE FAILED $arm: $(rg -m2 'error:' "$out/$arm.compile.log" | head -2 | tr '\n' ' ' | cut -c1-400)"
    exit 2
  fi
  "$out/pin_$arm" > "$out/$arm.run.log" 2>&1
  echo $? > "$out/$arm.rc"
done
crc=$(cat "$out/control.rc"); prc=$(cat "$out/patched.rc")
echo "PIN CONTROL (unpatched tree): exit $crc: $(rg -m1 'test cases:' "$out/control.run.log" | cut -c1-200)"
echo "PIN PATCHED (09b1.d3 applied): exit $prc: $(rg -m1 'test cases:' "$out/patched.run.log" | cut -c1-200)"
rg -m6 'logged: violations' "$out/patched.run.log" | sort -u | cut -c1-220
if [ "$crc" -eq 0 ] && [ "$prc" -ne 0 ]; then echo "PIN CANARY MET"; exit 0; fi
echo "PIN CANARY NOT MET (control exit $crc, patched exit $prc)"
exit 1
