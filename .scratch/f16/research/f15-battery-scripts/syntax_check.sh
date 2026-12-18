#!/bin/zsh
# macOS emulation of the non-Apple metal_syntax_check target (cmake/MetalSyntaxCheck.cmake): same flags and stubs, -fsyntax-only.
# Limitation: __APPLE__ stays defined (macOS clang + SDK), so Linux-only #if branches are not compiled.
cd /Users/danielsan/Documents/phosphor/.claude/worktrees/f15-plan-c38b51
F=(-std=c++20 -fsyntax-only -fblocks -Wall -Wextra -Wno-unused-parameter -DGLM_FORCE_DEPTH_ZERO_TO_ONE -DGLM_FORCE_RADIANS -DGLM_ENABLE_EXPERIMENTAL
   -DPHOSPHOR_METAL_SYNTAX_CHECK -isystem tools/apple-sdk-stubs -isystem /Users/danielsan/Documents/phosphor/build/_deps/metal_cpp-src -isystem /Users/danielsan/Documents/phosphor/build/_deps/glm-src -isystem /Users/danielsan/Documents/phosphor/build/_deps/imgui-src
   -isystem /Users/danielsan/Documents/phosphor/build/_deps/imgui-src/backends -isystem /Users/danielsan/Documents/phosphor/build/_deps/tinygltf-src -isystem /opt/homebrew/include -I src -I build/release/generated)
fail=0; n=0; warn=0
for f in src/platform/metal/*.cpp src/app/*.cpp src/imgui/*.cpp src/main.cpp; do
  n=$((n+1)); out=$(clang++ $F $f 2>&1); rc=$?
  [[ $rc -ne 0 ]] && { fail=$((fail+1)); echo "FAIL $f"; echo "$out" | head -20; }
  w=$(echo "$out" | grep -c "warning:"); [[ $w -gt 0 ]] && { warn=$((warn+w)); echo "WARN $f: $w"; echo "$out" | grep "warning:" | head -5; }
done
echo "syntax check: $n files, $fail failed, $warn warnings"
exit $fail
