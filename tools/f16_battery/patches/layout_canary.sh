#!/bin/bash
# F16 closure attempt 7, WP CTRL: the layout canaries of row 11 (box 45:145), CPU only, without touching the worktree.
#
#   layout_canary.sh [none|45.layout-canary-a|45.layout-canary-b] [OUTDIR]
#
# The canary patch is applied to an APFS clone of src/ in OUTDIR, test_f16_layouts.cpp and test_rt_payload_pins.cpp (the files of
# tools/f16_costs.py LAYOUT_FILTER, row 11) are compiled against that clone with the project's own flags plus a doctest main, and the
# resulting binary is run.  `none` is the unpatched control (must pass).  Expected: canary-a fails to COMPILE (a static_assert of
# gpu_types.h), canary-b compiles and the doctest run FAILS (an offsetof pin).  The exit code is the canary's verdict: 0 = the
# build/run was green, 1 = it was red (a canary is met when this script exits 1), 2 = usage.  Run it under
# `python3 -I tools/heavy_lock.py run --weight 1 --holder build:ctrl-canary -- bash tools/f16_battery/patches/layout_canary.sh ...`.
set -u
W="$(cd "$(dirname "$0")/../../.." && pwd)"
id="${1:-none}"
out="${2:-$W/build/ctrl-canary/$id}"
deps="${PHOSPHOR_DEPS_CACHE:-$HOME/Library/Caches/phosphor-f16/deps}"
rm -rf "$out"; mkdir -p "$out"
cp -cR "$W/src" "$out/src"
if [ "$id" != none ]; then
  (cd "$out" && patch -p1 --quiet < "$W/tools/f16_battery/patches/$id.patch") || { echo "PATCH FAILED $id"; exit 2; }
fi
cat > "$out/main.cpp" <<'EOF'
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
EOF
flags=(-std=c++20 -O1 -arch arm64 -mmacosx-version-min=26.0 -Wall -Wextra -Wpedantic -Wno-unused-parameter
  -DGLM_ENABLE_EXPERIMENTAL -DGLM_FORCE_DEPTH_ZERO_TO_ONE -DGLM_FORCE_RADIANS
  -DPHOSPHOR_BINARY_DIR=\"$W/build/release\" -DPHOSPHOR_SOURCE_DIR=\"$W\"
  -I"$W/tools" -I"$out/src" -I"$W/build/release/generated" -I"$deps/glm-src" -I/opt/homebrew/include
  -isystem "$deps/doctest-src" -isystem "$deps/doctest-src/doctest")
objs=()
# the tests call PipelineDesc::constant (src/pipeline/pipeline_desc.cpp, a leaf of the cloned tree)
if ! c++ "${flags[@]}" -c "$out/src/pipeline/pipeline_desc.cpp" -o "$out/pipeline_desc.o" > "$out/pipeline_desc.compile.log" 2>&1; then
  echo "COMPILE FAILED pipeline_desc: $(rg -m2 'static assertion|error:' "$out/pipeline_desc.compile.log" | head -2 | tr '\n' ' ' | cut -c1-400)"
  exit 1
fi
objs+=("$out/pipeline_desc.o")
for f in test_f16_layouts test_rt_payload_pins; do
  if ! c++ "${flags[@]}" -c "$W/tests/$f.cpp" -o "$out/$f.o" > "$out/$f.compile.log" 2>&1; then
    echo "COMPILE FAILED $f: $(rg -m2 'static assertion|error:' "$out/$f.compile.log" | head -2 | tr '\n' ' ' | cut -c1-400)"
    exit 1
  fi
  objs+=("$out/$f.o")
done
c++ "${flags[@]}" "$out/main.cpp" "${objs[@]}" -o "$out/layout_tests" > "$out/link.log" 2>&1 || { echo "LINK FAILED: $(head -5 "$out/link.log" | tr '\n' ' ' | cut -c1-400)"; exit 2; }
"$out/layout_tests" > "$out/run.log" 2>&1
rc=$?
tail -4 "$out/run.log"
[ $rc -eq 0 ] && echo "LAYOUT TESTS GREEN" || echo "LAYOUT TESTS RED (exit $rc): $(rg -m3 'ERROR|CHECK|REQUIRE' "$out/run.log" | head -3 | tr '\n' ' ' | cut -c1-500)"
exit $([ $rc -eq 0 ] && echo 0 || echo 1)
