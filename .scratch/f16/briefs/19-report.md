# Brief 19 report (engine side: cull-mirrored control in the eight transparent fragments, the four cull rigs of the bench, CPU evidence)

Status: written. The ready script is GREEN at 614888c477 (scope, tests "no weakening markers", lint, tidy, build x2, ctest release 155/155 and asan 1/1, shaders `tools/syntax_check_macos.sh`, hygiene; 830.3 s). Base bcabca1ca1 (slot B, branch `f16/19`).

## Steps and commits
- Step 0 (no commit): every check passed. `merge-base --is-ancestor` of 2c7676cd and of bcabca1c: exit 0 (HEAD = bcabca1c). `transparencyCutOut\(` and `fogLookup\(`: lit 1, lit_vc 1, rt 2, csm 2 (rg printed the files in another order). Sentinel check: `rg -c '__[LN]19_'` prints nothing on the FILLED brief (`.../phase-f16/.scratch/f16/briefs/19.md`, which I followed as instructed); the copy of the brief inside the slot (`SLOT/.scratch/f16/briefs/19.md`) is the unfilled draft and prints 19 (same situation as the 17 writer; I did not follow it). Facing line count: six files, draw 1, burst 1, lit 1, lit_vc 1, rt 2, csm 2 (eight lines: draw :220, burst :140, lit :29, lit_vc :146, rt :55 / :145, csm :40 / :128). Test lines: `tests/test_transparency_lit.cpp:362`, `tests/test_transparency_draw.cpp:328` and `:589`, nothing else. Winding / cull calls: nine lines as the brief says (`transparency_passes.cpp:214` CCW and `:224` CW; `scene_renderer.cpp:729`, `:733`; `mesh_renderer.cpp:728`, `:732`; `reflection_passes.cpp:341`, `:344`; `shadow_passes.cpp:487`). Bench anchors (cpp): 33, 130, 153, 452, 505, 541, 687 (`addPaneMaterial` body line; comment above it), 776, 911, 1134, 1141, 1638, 1753, 1788, 1791; header: 41, 85, 113, 171, 333, 395: all as the brief types them, no moved anchor. Baseline after rebuilding `phosphor_tests` at the base: the step-2 filter without C8 (`F16 09b*, 12 P5*, 14a P*, 14b P*, 15a P1* / P3*, 15b P1* / P3*, 16 P*, 26 P3*, 26c C*, 17 P*, 20b L*`): 78 cases, 28747 assertions, all passed.
- Step 1 red: 0ece2737 (item 5 `tests/f16/19.cmake`; item 4 `tests/test_cull_classes.cpp`; the complete header H1-H6; in the bench source only C1 `kCull`, C7 `cullScenarios()`, C8 the three data functions and C13 the teardown lines). I built `phosphor_tests` once before committing (exit 0, no warning or error line) to know the red commit compiles. `--red` recorded "1 failing tests at 0ece27376e" (`build/f16-ready/red-19.json`: failing = `phosphor_tests` only).
- Step 2 shaders: dcca3e42 (item 1: the eight facing lines, four single Edits and two `replace_all` Edits; the three test lines in place). `rg -c` of the new line: draw 1, burst 1, lit 1, lit_vc 1, rt 2, csm 2; of the base line: nothing. `git diff --numstat`: shaders 1/1, 1/1, 1/1, 2/2, 2/2, 1/1 (eight lines replaced), `test_transparency_draw.cpp` 2/2, `test_transparency_lit.cpp` 1/1. `phosphor_tests` rebuilt; the step-2 filter incl. `F16 19 C8*`: 79 cases, 28883 assertions, all passed (baseline 78 + C8). `ctest -R msl_transparency`: 7/7 passed (09a, 09b draw, 12 burst, 14a lit, 14b lit_vc, 15a lit_rt, 15b lit_csm).
- Step 3 bench: 614888c4 (the remaining items: C2, C3, C4, C5, C6, C9, C10, C11, C12, C14; the header was complete at red). `phosphor_tests` rebuilt and `--target phosphor` built once: both exit 0, no warning or error line. The step-3 filter (`F16 19 *, 04*, 12*, 14a1*, 14b1*, 15a1*, 16b*, 20a*, 20b*, 22*, 24*, 25b*, 26a1*, 26b*, 33b*, 45*`): 155 cases, 54005 assertions, all passed (C1-C8 included).
- Step 4: ready run GREEN (below); this report is the last commit. The report is committed after the ready run (the recorded head is 614888c477).

## Red failures (ctest-release.log of the `--red` run)
Doctest: 1853 test cases, 1845 passed, 8 failed; 19298894 assertions, 28 failed. The 8 failing cases are exactly `F16 19 C1` .. `F16 19 C8`; no other case failed. Three messages:
- `tests/test_cull_classes.cpp:377: ERROR: CHECK( TransparencyValidation::validScenario(name) ) is NOT correct!` (C1, seven times: the parse branch is missing)
- `tests/test_cull_classes.cpp:437: ERROR: test case THREW exception: Unknown transparency validation scenario: cull-classes` (C2; C3 to C7 end the same way on their first `rig(...)`)
- `tests/test_cull_classes.cpp:677: ERROR: CHECK( facingOk(code, f.fragments) ) is NOT correct!  values: CHECK( false )` (C8, once per module, followed by the first canary's `REQUIRE( countOf(code, from) == 1 )` as the brief predicted)

## Green counts
- Step 2 filter: 79 cases / 28883 assertions; step 3 filter: 155 cases / 54005 assertions; ready run: ctest release 155/155 passed (`phosphor_tests` runs as one of them: all 1853 cases, the count of the red run, no case added since), ctest asan 1/1 passed. `msl_transparency`: 7/7.

## Numbers the tests printed
None beyond counts (C1-C8 have no MESSAGE output). Typed values of C1-C8 all agreed with the code: the 11 / 9 / 8 / 5 instance and primitive counts, the class lists, the colours, the facing sets {1,0,1,0,1,1,1,1} / {1,0,0,1,1,1,1,1}, the 32.6158 x 58.8364 px overlap and 1888 pixel centres, the order {5,4,3,2,1,0} and the cap {2,1,0}, the toggle events {30, 60, 90, 120} and Q5's slots; no value was retyped.

## Deleted / changed lines (`git diff --numstat bcabca1ca1 HEAD`)
transparency_burst.metal 1/1, transparency_draw.metal 1/1, transparency_lit.metal 1/1, transparency_lit_csm.metal 2/2, transparency_lit_rt.metal 2/2, transparency_lit_vc.metal 1/1 (eight lines, the gates' `8 8 8 8`), `src/testbench/transparency_validation.cpp` 202/1 (the setup guard line becomes two), `src/testbench/transparency_validation.h` 59/0, `tests/f16/19.cmake` 6/0, `tests/test_cull_classes.cpp` 710/0, `tests/test_transparency_draw.cpp` 2/2 (lines 328 and 589), `tests/test_transparency_lit.cpp` 1/1 (line 362). Nothing under `src/` other than the two bench files, no other file under `shaders/` (the gates 19-SHADER-FILES, 19-FACING-DIFF and 19-NO-ENGINE are the orchestrator's; I did not run them).

## Deviations
None. Every item text (H1-H6, C1-C14, item 1's lines, item 4, item 5) was applied as typed, with Edit. The comment wording of `tests/test_cull_classes.cpp`'s header is the brief's. Beyond the steps I ran: one `phosphor_tests` build before the red commit (see step 1) and the baseline run at the base (the prompt's step 0). Both are command forms the brief allows.

## Rule breaches
None known. No GPU process, no `MTL_*`, no push / fetch / gh, no `cd`, no heredoc, no redirection, no pipe, no `cp` / `mv` / `rm`, no `sed -i`, no amend, no subagent, no Artifact tool. I made no tool call while a background command ran. I read the output files of finished background commands with `Read`, `tail -n 5`, `cat` and `rg` (after they completed). I did not run the orchestrator's gates.

## Not sure of
- Nothing found uncertain in the code. The C8 render-state scan names `voidTransparencyPasses::encodeTransparentDraws(MTL4::RenderCommandEncoder*enc)const{` and the `encodeIcb` head as the brief types them; both resolved (the scan passes, the three canaries bite).
- `src/testbench/transparency_validation.cpp` C11 declares a local lambda named `light` and a `const bool lit`; the ready script's tidy and the compiler report nothing on them.

## Moved anchors
None at step 0 (list above). After the edits the facing lines keep their line numbers (in-place edits): draw :220, burst :140, lit :29, lit_vc :146, rt :55 / :145, csm :40 / :128; test lines :328, :589 (draw) and :362 (lit).

## Frozen for 19b / 27 (as implemented)
- Facing line, once per fragment (eight fragments in six modules; four-space indent), exactly:
  `    const bool front = frontFacing != (in.mirrored != 0u && p.corrupt != TRANSPARENCY_CORRUPT_CULL_MIRRORED);`
  The corrupt value is `TRANSPARENCY_CORRUPT_CULL_MIRRORED` = 9 (`src/renderer/gpu_types.h:1580`), CLI `--debug-transparency-corrupt cull-mirrored`. The comment line above it and the double-sided discard line below are unchanged (27 changes the line after).
- Rigs (`TransparencyValidation::cullScenarios()` order): `cull-classes` (fields, at most one: `/bg=1`, `/toggle=1`, `/q5-single=1`), `cull-lit-opaque`, `cull-lit-alpha1` (each `/normal-tex=1`), `cull-mixed-overflow` (`/bg=1`). Constants `CullClasses`, `CullLitOpaque`, `CullLitAlpha1`, `CullMixedOverflow` as the names; `TransparencyScenarioSpec::Cull { None, Classes, Lit, Mixed }`, fields `cull`, `cullLitBlend` (cull-lit-alpha1), `cullQ5Single`, `cullToggle`, `cullNormalTex`. A toggle rig has no `toggleTarget` (no `--material-toggle-every`).
- Accessors: `cullPrimitives()` (creation order: cull-classes Q1..Q6, cube, Q7, Q8 (9 entries); cull-lit-*: L1, L2, L3; cull-mixed-overflow: M0..M5; empty with `/bg=1`), `cullQ5Material(bool doubleSided)`; data: `cullClassQuads()` (`std::array<CullQuad, 8>`), `cullMixedQuads()` (`std::array<CullQuad, 6>`), `cullNormalTexels()` (4 x 4 RGBA8, every texel (166, 153, 246, 255), linear).
- Constants: `CullCameraY` 1.8, `CullCameraZ` 7.0, `CullFloorSide` 16, `CullWallZ` -3, `CullWallWidth` 16, `CullWallHeight` 6, `CullFloorColour` 0.5, `CullWallColour` 0.4, `CullQuadY` 1.2, `CullAlpha` 0.5, `CullCubeY` 2.8, `CullCubeYaw` 30, `CullCubePitch` 20, `CullCubeColour` 0.6, `CullToggleEvery` 30, `CullLitCameraY` 1.2, `CullLitCameraZ` 5.0, `CullLitSide` 1.5, `CullLitBase` 0.8, `CullLitRoughness` 0.5, `CullLitSunIrradiance` 3.0, sun towards (0.4, 0.5, 0.77), point light (2, 1.2, -1.5) intensity 15 range 8, `CullNormalSide` 4, `CullNormalR/G/B` 166 / 153 / 246.
- Counts: cull-classes 11 instances (floor, wall, 9 primitives), `/bg=1` 2 (no blended material declared); cull-mixed-overflow 8; cull-lit-* 5 (two lights, textures: the four defaults, a fifth with `/normal-tex=1`). Toggle: events at updates 30, 60, 90, 120 (produced frames 29, 59, 89, 119); Q5 swaps `cull-q5` (double-sided) and `cull-q5-single` through `MeshInstanceComponent::materialIndex`; Q5 returns to the plain rig's slot at updates 60 and 120.
- Library material names: `cull-floor`, `cull-wall`, `cull-q1` .. `cull-q8` (Q5: `cull-q5` and `cull-q5-single`), `cull-cube`, `cull-m0` .. `cull-m5`, `cull-lit-single`, `cull-lit-double`.

## What needs the GPU (not checked)
- Every gate and acceptance of the ticket (OIT-1 on cull-classes with its `cull-mirrored` and submission-order controls, OIT-5 on cull-mixed-overflow, LIT-1 on cull-lit, OVF-1 on cull-classes and the OVF-1 reruns of 14a-17, `cull-lit/normal-tex=1`, the toggle's captures, the validation runs): 19b's keys at the final battery.
- That the six changed modules compile into pipelines on the device and render the same image as before without the switch (the ready script's `tools/syntax_check_macos.sh` and the seven MSL ctests compile each module alone; identity is the orchestrator's `tools/f16_exact.sh` / `visual_check` x4 / 09b, 13b, 14a, 14b fixtures 0 ULP against `f16-battery/pre-19`).
- `cull-classes` and `cull-classes --variant overflow` under `--validate` (API + shader validation, `--no-pipeline-archive`): 0 messages, `fallbackDraws == 0`.
- C3 is a double-precision MODEL of the facing rule, not the GPU control (R12).

## Ready-script output
```
f16_ticket_ready: 22:53:19 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 22:53:21 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 22:53:35 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 22:53:36 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 22:53:39 ctest release
f16_ticket_ready: 22:59:12 ctest asan
f16_ticket_ready: 23:05:53 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 19: GREEN at 614888c477
```
(`ready.json`: scope, tests "no weakening markers", lint, tidy, build, build, ctest "deferred to merge: []; base red: []", shaders, hygiene all passed; 830.3 s.) `--red` run: `f16_ticket_ready --red: recorded 1 failing tests at 0ece27376e`.
