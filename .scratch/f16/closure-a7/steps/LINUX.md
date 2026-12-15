# LINUX: procedure text of the closure steps (WP LINUX)

Boxes closed (`.scratch/f16/closure-a7/open-boxes.txt`): `30:141` (ctest green on macOS and in the Linux build; `metal_syntax_check`
unaffected), `36:100` (decal doctests 1-8 on Linux and macOS, with the negative controls of items 6 and 7), `36:103` (`phosphor_core`
stays free of Metal / Apple headers; the Linux build links the decal files). The macOS halves are rows 2.1 (ctest on `{B}`), 2.2 and 3.1
(`tools/syntax_check_macos.sh`) of the battery; the steps below are the Linux halves, run in a Linux container on the colima Docker
engine (CPU only, no GPU, no GPU lock).

## Orchestrator procedure

The tool is `tools/linux_container_check.sh` (public image ubuntu:24.04 + apt clang, clang-tools, cmake, ninja-build, git, python3; the
worktree mounted read-only at /src, a separate writable Docker volume at /src/build/linux; dependencies fetched by FetchContent from their
public repositories as in CI). It takes one heavy-lock slot itself (`--heavy-lock`, class `self`: the step is a `zsh -c` string with
`lock` self because the driver has no lock class for the script). Exit 0 = every check PASS, 1 = a check failed, 2 = infrastructure.

1. `bash tools/linux_container_check.sh --src {ROOT} --log {STEP} --jobs 2 --memory 700m --heavy-lock battery:linux` runs, inside the container
   and in this order, exactly the CLAUDE.md Linux commands `cmake -S . -B build/linux -G Ninja -DCMAKE_C_COMPILER=clang
   -DCMAKE_CXX_COMPILER=clang++`, `cmake --build build/linux`, `ctest --test-dir build/linux` and `cmake --build build/linux --target
   metal_syntax_check`, then the decal doctests of ticket 36 with their messages printed, the two mutation controls of the shipped
   `decal_math.h`, and the `phosphor_core` header check (compile lines, ninja dependency log, textual include scan, the decal objects in
   `libphosphor_core.a`). Expected last lines: `configure=PASS build=PASS ctest=PASS metal_syntax_check=PASS decal_doctests=PASS
   decal_mutation=PASS core_headers=PASS` and `VERDICT=PASS`.
2. `grep -E 'MESSAGE:|^M[12]-|^unmutated' {STEP of 2.30.lx1}/container.log` reads the ticket 36 evidence out of the log of step 1: item 5
   `misses 0`, the item 6 control `misses` greater than 0 on the one-tile-shrunk rectangles, and the two mutated headers (rules 1 and 2
   swapped; rectangle shrunk by one tile) failing exactly `36 item 7` and `36 item 5` while the unmutated copy passes.
3. `bash tools/linux_container_check.sh --src {ROOT} --log {STEP} --jobs 2 --memory 700m --heavy-lock battery:linux --control` is the negative
   control of the verdict: the same checks on a throwaway copy of the worktree in which one decal doctest is broken
   (`CHECK(table.dropped == 6)` -> `== 7` in `tests/test_decal_scene.cpp`), incremental on the volume of step 1. It must end `CONTROL=PASS`
   with `ctest=FAIL` and `decal_doctests=FAIL` and every other check PASS (exit 0 means the verdict went red for the stated reason).
