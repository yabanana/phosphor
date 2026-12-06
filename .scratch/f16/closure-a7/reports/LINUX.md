# WP LINUX report (branch closure/a7-linux, from phase/f16; nothing pushed)

Boxes: 30:141, 36:100, 36:103. Linux half run in a colima container (ubuntu 24.04 aarch64, clang 18.1.3, cmake 3.28.3, ninja 1.11.1,
2 CPUs, `--memory 700m`), the macOS half on this worktree (`build/release`).

## Commits (closure/a7-linux)
- 61ae28fe F16.14a: `#include <cstring>` in tests/test_scene_extract.cpp (Linux build was red: memcmp/memcpy).
- 08f8a8b9 F16.13a: `std::min` on u32 operands in tests/test_overflow_skip.cpp:695 (mt19937::result_type is unsigned long in libstdc++; red build).
- 4d0d0edd F16.36: tests/test_decal_math.cpp draws written out (uniform_real/normal_distribution replaced by the libc++ formulas, bit for bit).
  Item 4 failed on Linux, ratio 1.05597 of the W4-R5 tolerance (1 of 160000 samples above it); libstdc++ returns the two variates of a
  polar pair in the other order, so the seed gave other boxes. macOS messages unchanged (2.43058e-05, 0.992465, 120618 pts / 272 FULL,
  shrunk misses 4696). The tolerance was NOT touched.
- 38221233 F16.43: tools/test_f16_corpus.py memoisation test sets the mtime of the key (coarse Linux timestamps, `4 != 5`; control: same
  mtime and size returns the stale width 4).
- 630ab8cd F16.46: tools/linux_container_check.sh. Plus the battery fragment `.scratch/f16/closure-a7/steps/LINUX.json` + `.md` (3 steps).

## Evidence
- Failing-first: run5.out (before the fixes): build red twice (14a, 13a), then ctest 3 of 77 red (item 4; f16_keys_30_python needs `make`,
  now in the image; f16_corpus_python). Logs: `build/linux-container-check/run*.out` (not committed, local).
- Final Linux run (`tools/linux_container_check.sh --jobs 2 --memory 700m --heavy-lock build:linux --fresh`, run6.out): configure PASS 38 s,
  build PASS 150 s (551 steps), ctest PASS `100% tests passed, 0 tests failed out of 77` (240 s), metal_syntax_check PASS 85 s,
  decal doctests PASS (136 cases, 41188 assertions), decal_mutation PASS, core_headers PASS, `VERDICT=PASS`.
- Ticket 36 on Linux: item 5 `tested 120618 points, misses 0, FULL rectangles 272`; item 6 control `shrunk rectangles: tested 120618, misses
  4696` (> 0); item 4 ratio 0.992465; item 7 control in the doctest. Mutations of the shipped decal_math.h compiled standalone: unmutated
  6/6 pass; M1 (rules 1 and 2 swapped) fails item 7 (also 4-6 via the shared helper), M2 (rectangle shrunk) fails item 5 (and 4, 6).
- phosphor_core purity (box 36:103): 119 phosphor_core TUs, include paths only glm / meshoptimizer / mikktspace / sdl3 / tinygltf / generated /
  src; ninja deps log 932 distinct headers, textual scan 273 files: no Metal/Apple header; decal_scene.cpp.o and extractDecals are in
  libphosphor_core.a; decal_math.h is in the dependency log. Two files carry `__APPLE__` branches (worker_pool.cpp, compile_queue.cpp), unchanged.
- macOS: ctest on build/release (before the test edits) 182 tests, 181 passed + 1 skipped (terrain_materials_verify), 100 %.
  Final rerun after all test edits (HEAD 07b1924b, `cmake --build build/release` 309 steps, then `ctest --test-dir build/release -j 4`,
  log `build/linux-container-check/mac-ctest4.log`): 182 tests, `100% tests passed`, 181 passed + 1 skipped (terrain_materials_verify), real 424.70 s.
  (An earlier rerun, mac-ctest3.log, was lost to ENOSPC and discarded; disk was restored before this one.)
- Verdict control: `tools/linux_container_check.sh --control --jobs 2 --memory 700m --heavy-lock build:linux-control` (run7-control.out, git 07b1924b, 400 s,
  incremental on the same volume): the copy has `CHECK(table.dropped == 6)` -> `== 7` in tests/test_decal_scene.cpp. Result: configure PASS,
  build PASS, ctest FAIL (`99% tests passed, 1 tests failed out of 77`: phosphor_tests; `test_decal_scene.cpp:164: ERROR: CHECK( table.dropped == 7 )
  is NOT correct!`, doctest 1937 of 1938), metal_syntax_check PASS, decal_doctests FAIL (135 of 136), decal_mutation PASS, core_headers PASS,
  `VERDICT=FAIL`, `CONTROL=PASS`, exit 0. The verdict goes red for the stated reason only.
- Cleanup: build volume `phosphor-linux-build-0b094fc8d8` (590 MB) and the stale image `phosphor-linux-check:ubuntu24.04-v3` removed; the v4 image
  (the tool's environment, 1 GB) is kept; the next run of the script configures and builds from scratch (about 10 min: the last full run took 593 s).

## Deviations and notes
- lld instead of GNU ld (`--linker lld`, LDFLAGS at first configure): GNU ld was OOM-killed at 700 MiB linking phosphor_tests (bfd 700, gold
  496, lld 390 MiB isolated peaks); the VM has ~0.6 GiB free. The four CLAUDE.md commands themselves are unchanged.
- Image adds clang-tools (clang-scan-deps, CMake 3.28 C++20), lld, make. No personal data leaves the machine (public apt and GitHub only).
- Weight-1 lock requests starve while a weight-2 GPU run is pending (heavy_lock.py): waits of 10+ min. Commit trailer is Sonnet 5.5.
- Battery: LINUX.json uses `zsh -c` + `lock: self` because the script takes its own slot (`--heavy-lock`); BAT may register it as a self-locking tool.

## Outside my files
tests/test_scene_extract.cpp (ticket 14a), tests/test_overflow_skip.cpp (13a), tests/test_decal_math.cpp (36), tools/test_f16_corpus.py (43).
Remaining: nothing open for the three boxes (the control and the final macOS rerun above are green).
