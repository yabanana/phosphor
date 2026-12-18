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

## Follow-up: ticket 36 item 4, is the pinned draw hiding a bound? (answer: the owner tolerance is mis-specified, the maths is not)
Measured with the opt-in sweep `PHOSPHOR_DECAL_SWEEP_SEEDS=512 build/release/tests/phosphor_tests -tc='36 item 4 sweep*' -ni` (macOS, 26 s; the same
sweep on Linux aarch64 clang 18 + libstdc++, 64 seeds, gives identical numbers, with a 113-bit long double). Logs (local): `build/decal-sweep/sweep512.out`,
`build/decal-sweep/linux-run.out`. Fixture = item 4 unchanged (10000 boxes x 16 points, 160000 samples per seed), seeds 1..512, both polar pair orders.
- Max error / owner tolerance (2e-5 * max(1, 0.1 / s_min)), per seed. libc++ order: median 0.878, p90 1.026, p95 1.059, p99 1.140, max 1.295; 72 of 512 seeds
  above 1; 81 of 81.92 M samples above 1 (0.99 per million). libstdc++ order: median 0.876, p90 1.029, p95 1.074, p99 1.164, max 1.339; 71 of 512 seeds above 1;
  90 samples (1.10 per million). Seed 1 in libstdc++ order = 1.05597, 1 sample (the Linux failure, reproduced on macOS: the emulation is exact). The pinned draw
  (seed 1, libc++) is one of the 86 % of seeds that pass (0.9925).
- All 171 exceeding samples: thin and far boxes. s_min 0.0501-0.1074, |t| 9.6-16.9 m, |world| 9.6-17.6 m, the worst component is the thin axis (170 of 171; the
  other box has two thin axes, 0.090 and 0.085), other scales up to 4.99 (anisotropy 7-95), 17 of 171 mirrored. Error / (u S_i) = 1.09-1.87, with
  u = 2^-24 and S_i = sum of the absolute terms of the row (the offset |r_i3| is 35-50 % of it). In world units error * s_min = 2.0e-6 .. 2.7e-6 m, i.e. 1-3 ulp
  of a float world coordinate of magnitude 8-32 m (ulp 0.95e-6 .. 1.9e-6 m): the owner tolerance is 2e-6 m flat for s_min < 0.1, below what float rows can give at 17 m.
- References: glm double, long double (53 bit on macOS arm64, 113 bit on Linux aarch64) and a double-double (about 106 bit) reference agree to 1.0e-13 absolute
  (errors under study >= 2e-5): the exceedances are real errors of the float evaluation, not of the reference. `|q| - 1` of the rotations <= 2.2e-16 (no
  unnormalised quaternion; the box matrix is rounded to float before the reference, so its rounding is not in the error either).
- Error budget (largest over the sweep, in units of u S_i): rows stored in float 0.97 (half an ulp per coefficient), float evaluation 3.08 (three products and three
  sums of terms of size |t| / s_min that cancel to O(1): in 161 of 171 hits the evaluation error exceeds the storage error). Total <= 3.38 u S_i < 5 u S_i.
- Cause (a), no defect (b): float evaluation of `dot(row, p) + offset` is bounded by 5 u S_i for ANY input (4 u from products and sums, u from rounding the rows;
  derivation in the comment of `runItem4`) and S_i <= (|world| + |t|) / s_min by Cauchy-Schwarz. The owner formula keeps 1 / s_min but fixes |world| + |t|; it is
  exactly met at k * (|world| + |t|) = 33.5 (k = 1.09-1.87 realised: 34-57 needed in the hits). No code path of decal_math.h loses precision beyond that bound; the
  only way to do better is another formulation (centre-relative: R^T (p - t) / s, or rows in a camera-relative frame), which needs the frozen GPUDecal layout (02)
  or the callers to change: not done, engine code untouched.
- Corrected tolerance in the test (`geometricTolerance`): 5 u (|world| + |t|) / s_min. Sweep: max ratio 0.406 (libc++) / 0.392 (libstdc++), p99 0.375 / 0.376, 0 of
  163.84 M samples above 1; per-term check `error_i <= 5 u S_i`: max 3.38. The owner tolerance CHECK stays for the pinned draw (deterministic), the new bound is
  checked in the same test. Negative control (`36 item 4 (control)`): the same rows with their 4 low mantissa bits cleared exceed the geometric tolerance in 18844 of
  160000 samples (ratio 3.63) and 5 u S_i. (Item 6's shrunk-rectangle control is a different function and is unchanged: 120618 tested, 4696 misses; item 5 0 misses,
  272 FULL.) Default doctest set `36 *,*decal*,*Decal*`: 137 cases (136 + the control) pass, the sweep case is skipped.
- Sequenced draws (coordinator request): every multi-draw expression of tests/test_decal_math.cpp now draws into named locals or through `uniform3` (x, y, z in order):
  the camera eye/target, `randomScale`, the box centres of items 5 and 7 (forward/right/up offsets), the points of items 4 and 5, and `makeBox(centre, rot, scale)` no longer
  shares an expression with `randomRotation`. The draw sequences are bit for bit those of clang's left-to-right order (before/after fingerprint: the final mt19937 state
  of item 5 seeds 1 shrink 0/1 = 37124749, item 7 = 3041679524, behind/beside 200/200, all messages equal). macOS pinned numbers unchanged: item 4 ratio 0.992465
  (2.43058e-05, 12 of 160000 above 2e-5), item 5 120618 tested / 0 misses / 272 FULL, item 6 4696 misses. Doctest set `36 *,*decal*,*Decal*`: 137 of 137 pass.
  Sweep rerun, 64 seeds, both orders: identical to the unsequenced run (libc++ 12 seeds above 1, max 1.09484; libstdc++ 8 seeds, max 1.25566; geometric max 0.368 / 0.387;
  seed 1 in libstdc++ order 1.05597), on macOS and on Linux (summary lines byte-identical).
- The owner-tolerance CHECK on the pinned draw is commented as a regression pin of the recorded macOS evidence, not an accuracy bound (14 % of the seeds exceed it).
