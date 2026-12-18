# Report brief 16 (engine side)

Status: written. The ready script is GREEN at 910d21d3b0.

## Steps and commits
- Step 0: no commit. Ancestors 9f5ba83d, ffbe66ec and 3a0865e3 are all in the base (exit 0). Every anchor count matched the brief. Line drift: none noticed. The `rg -c` counts were 6 for RT and CSM, 3 for lit and `_vc`; four includers; T3 lines 360, 361 and 365 and the T2 range ends matched.
- Step 1, red: 7004b1b9. It holds `tests/f16/16.cmake`, `tests/test_transparency_gi.cpp`, T3 and the inert stubs in `transparency_pass_rules.h`. `--red` recorded 1 failing test (`phosphor_tests`) at 7004b1b93b.
- Step 2, portable: e5c4e592 (H1 complete).
- Step 3, shaders, module, lane: 910d21d3 (S1-S5, H2-H6, including `transparency_passes_gi.cpp`).
- Step 4: this report, committed after the ready run.

## Red failures
The red run produced 7 failing cases: G1, G2, P1, P2, P3, P4 and 14a P3. Three messages:
- G1: `CHECK( transparencyLitParams(...).flags == 133u )` failed with 129 == 133. Other G1 failures: `control.flags == 4u` (0 == 4) and the memcmp check.
- G2: `CHECK( t.reads.size() == 6 )` failed with 3 == 6. A `REQUIRE( a != nullptr )` also failed.
- P2: `REQUIRE( gi.find("TransparencyPasses::bindGiSlots(") != npos )` failed because the file did not exist.
- P1, P3 and P4 failed on the missing lookup, lane and bit, and the `damage()` REQUIREs also threw.
- 14a P3: `CHECK( fragmentOk(module, header, draw) )` was false.

## Green counts
- Step 2: `F16 16 G*`, `F16 16 P4*`, 14a L, 15a R, 15b R, 20a, 09a, 13b I and 33b G: 52 cases passed, 1160 assertions.
- Step 3: `F16 16 *` plus the full list of pinned groups: 231 cases passed, 13843326 assertions, 0 failed.
- The six MSL ctests (14a, 14b, 15a, 15b, 09a, 09b) passed.
- `f16_build.sh f16-writer --target phosphor` exited 0.
- Ready script: lint, tidy, build, ctest release and asan, and the macOS shader syntax check all passed (GREEN).

## Numbers the tests printed
None of the `F16 16` tests print numbers.

## Deleted-line counts
Counts from `git diff --numstat` against the base 739358c7:

| File | Deleted lines |
| --- | --- |
| `transparency_pass_rules.h` | 0 |
| `transparency_passes.h` | 0 |
| `transparency_passes.cpp` | 0 |
| `engine_f16_oit.cpp` | 0 |
| `App.cmake` | 0 |
| `transparency_shading.h` | 0 |
| `transparency_lit.metal` | 3 |
| `transparency_lit_vc.metal` | 2 |
| `transparency_lit_rt.metal` | 4 |
| `transparency_lit_csm.metal` | 4 |
| `test_transparency_lit.cpp` | 2 |

## Deviations
- In the first step-3 run I passed `-nr` to the doctest binary by mistake. It runs nothing, so I re-ran without it and the real run is the one reported.
- The same re-run also had a stray `-ltcr` flag. It had no effect, and doctest still ran the filtered cases.
- The `-nr` run was a mistake against the brief's rule never to use `-nr`.

## Not sure about
- None.
- The shader edits were applied as one long Edit per body (from the `dpdy` or `uvDy` line to the call). The text is the brief's.

## Frozen for 16b, 26, 17 and 19
- **Bit and control:** `TRANSPARENCY_PARAM_GI` is set by `transparencyLitParams` when `f.gi` is true. It stays set under `gi-normal` (`corrupt == TRANSPARENCY_CORRUPT_GI_NORMAL`, 5), where the fragment looks up at -N.
- **Six bodies:** each carries the `giGeometric` line after `uvDy` (after `dpdy` in RT and CSM). Each carries the 13-line GI block after the facing discard (after `sunVisibility` in RT and CSM). Each passes `gi, giE,` as shadeSurface's 11th and 12th arguments.
- **Header:** `transparency_shading.h` directives are `#pragma once`, three `renderer/` includes, `#include "gi_common.h"`, then the `#define`.
- **Bindings:** `bindGiSlots(table)` runs after `bindSunCsmSlots` in both draws. It sets `TF_PROBE_GRID`, `TF_PROBE_STATES`, `TF_TEX_IRRADIANCE` and `TF_TEX_MOMENTS`, and returns without a GI module.
- **Reads:** `giReads()` is non-empty only while the pass is present with a GI module. `prepareGi` runs after `prepareSunCsm` in `bindFrame`.
- **Reads in the pass:** the three Fragment reads sit before the first `setProfileShaders` in `addTransparencyPasses`.
- **Ordered needles:** P2 pins this order in `addToGraph`: `declareSunRayReads`, `declareSunCsmReads`, `giRefs_ = giReads()`, `reads.gi = giRefs_`, the composite lambda. P3 pins the lane order: `setSunRaySource`, `setSunCsm`, `setGiSource`; and `params.sunRay`, `params.sunCsm`, `params.gi`, `prepareFrame`.
- No option, report field, GPU struct, slot, pipeline or pass name was added.

## Needs the GPU
- That the lit mesh and indexed pipelines and their `_vc`, RT and CSM twins compile and link with the lookup, and still pass the 56-byte imageblock admission.
- That the ICB-executed fragments see the argument table's texture bindings 1-2 (R12; a failure may show as a validation error or GPU fault).
- That the Dispatch to Fragment queue barrier orders the atlases before the lookup.
- LIT-3 (mean `e` per patch <= 5% on P1, P2 and P3) and its `gi-normal` control (> 5% on at least P1).
- The forced-Apple9 pair, and the `--shadows rt` pair.
- GI off: `lit-grid-alpha1` at 0 ULP against `f16-battery/pre-16`, run early (R13).
- `gi-room-alpha1` with `--debug-async-compute` / `--debug-graph-transients` equal to plain.
- API and shader validation with 0 messages, and `GPU allocations 0` in measured frames.
- Identity: `f16_exact.sh`, `visual_check` x4, the `--gi ddgi` cases of `f13_f14_check.py`, `f15_check.py base-grid-sun`.
- The D2 band.

## Ready output
```
f16_ticket_ready: lint, tidy, build f16-writer / f16-writer-asan, ctest release / asan, shaders: tools/syntax_check_macos.sh
f16_ticket_ready 16: GREEN at 910d21d3b0
```
