# Brief 17 report (engine side: fog on transparent fragments)

Status: WRITTEN. The ready script is GREEN at 1a45f567ab (lint, tidy, build f16-writer and f16-writer-asan, ctest release, ctest asan, shaders `tools/syntax_check_macos.sh`). Amendments A1 (T3 (g), ead5336e) and A2 (T3 (h), 1a45f567) are applied and resolve the two blockers recorded below; the sections below are the history of those stops, kept for the record. Everything that needs the GPU is listed in "What needs the GPU".

## Amendment A2 applied (commit 1a45f567)

Exactly the three edits of A2, nothing else in either file (`git diff --numstat`: `tools/f16_costs.py` 2 added / 1 deleted, `tools/test_f16_costs.py` 2 / 2): `tools/f16_costs.py:57` became the two typed lines (`F16_PASSES` gains `"Fog export snapshot"`, comment `f16_names.h:37-44`); `tools/test_f16_costs.py:305` became the typed 19-space line with `"Fog export snapshot"` appended to the literal tuple; `tools/test_f16_costs.py:311` became `        self.assertEqual(len(scanned), 15)`. `ctest -R f16_costs_python`: 1/1 passed (1.35 s). Then the full ready script: GREEN at 1a45f567ab (output at the end of this report). The deleted lines of the amended files count against gate 17-DELETED-LINES' file list only for the files it names (the `tools/` files and `tests/test_transparency_lit_csm.cpp` are outside that list).

## History: status before Amendment A2 (BLOCKED a second time, after Amendment A1). Amendment A1 (T3 (g)) is applied and works: `F16 15b P1` passes with every canary, the step 3 filter list is green (297 cases) and the ready script's lint, tidy, both builds and both ctests now pass except ONE test, `f16_costs_python` (`tools/test_f16_costs.py:311`, `assertEqual(len(scanned), 14)` against `kPassNames`, now 15 with H8 (d)'s `kFogExportSnapshot`). The fix lives in `tools/` (`tools/f16_costs.py:55-57` `F16_PASSES` and `tools/test_f16_costs.py:305-311`), which is outside the allow list and in gate 17-UNCHANGED, so I stopped again; see "Blocker 2" below. The ready script is therefore RED at ctest and its later steps (shaders, hygiene) were not reached. Slot `/Users/danielsan/Documents/phosphor/.claude/worktrees/f16-slot-C`, branch `f16/17`, base 3373bc19fb. Everything below the "Blocker 2" section is the earlier report, still valid except where it says "ready script not run green".

## Blocker 2 (second brief defect): `tools/test_f16_costs.py` mirrors `kPassNames`

Ready run 2 (`f16_ticket_ready 17`, commit 997d2257 at the tip): lint ok, tidy ok (after one tidy fix of mine, 997d2257), build f16-writer and f16-writer-asan ok, ctest release 154 tests: 153 passed, 1 failed; ctest asan 1/1 passed. Output: `f16_ticket_ready 17: RED at ctest (test-failure): failing tests: ['f16_costs_python']`. The failure (`build/f16-ready/ctest-release.log`):

```
FAIL: test_pass_names_follow_the_engine_header (__main__.TablesTest.test_pass_names_follow_the_engine_header)
  File ".../tools/test_f16_costs.py", line 311, in test_pass_names_follow_the_engine_header
    self.assertEqual(len(scanned), 14)
AssertionError: 15 != 14
```

The test reads `src/renderer/f16_names.h`, scans `kPassNames` (now 15 entries with `pass::kFogExportSnapshot`, the brief's H8 (d)) and requires `tools/f16_costs.py:55-57` `F16_PASSES` (a 14-entry tuple, "kPassNames, src/renderer/f16_names.h:37-43") to equal it; the same tuple is typed in `tools/test_f16_costs.py:303-306`. `F16_PASSES` is used once, `tools/f16_costs.py:460` (the D2 final arms must list none of the F16 passes). `Fog export snapshot` only appears with `--export-fog`, never in a cost band, so adding it is semantically harmless. Same class of defect as 15b P1: a mirror of `kPassNames` the brief's step 0 / T3 did not list (T3 (f) covers only `tests/test_blend_clip.cpp:531`).

Suggested amendment A2 (orchestrator): add `tools/f16_costs.py` and `tools/test_f16_costs.py` to `allow`, remove them from gate 17-UNCHANGED's `tools/` entry (the gate lists the whole `tools/` directory), add `allow_test_change` entries for `tools/test_f16_costs.py` lines 305 (the literal tuple's last line) and 311 (`14` -> `15`), and amend `tools/f16_costs.py:55-57`: append `"Fog export snapshot"` to `F16_PASSES` and update the comment to `f16_names.h:37-44`. I changed none of them. No other `tools/` or `tests/` non-C++ file mentions the pass-name list (`rg 'Transparency lag copy|Decal mask snapshot'` outside `.cpp`: only these two).

Not evidenced by ready run 2: its later steps (`bash tools/syntax_check_macos.sh`, hygiene). The seven MSL ctests (which cover the touched shaders) and the `phosphor` target build are green (earlier in this report); `phosphor_tests` (all 1841 cases) passed inside the release ctest.

## Amendment A1 applied (commit ead5336e) and the tidy fix (997d2257)

- ead5336e `17: amendment A1, T3 (g)`: `tests/test_transparency_lit_csm.cpp:654` is now exactly `    REQUIRE(countOf(csm, "1.0f/in.position.w") == 4); // F16 ticket 17: 15b's two visibility view depths and 17's two fog view depths`; `git diff --numstat` showed 1 / 1 and no other line of that file changed.
- After rebuilding `phosphor_tests`: the step 3 filter (`F16 17 *,14a*,14b*,15a*,15b*,16 *,26*,09*,10 *,12 *,13b*,20a*,20b*,22 *,24*,33b*,35a*`, one run): 297 test cases, 297 passed, 0 failed; 13844127 assertions, 0 failed. `F16 15b P1` is in that run and passes with every canary (lines 655-664 now execute).
- First ready run (committed tip ead5336e): RED at tidy: `tests/test_transparency_fog.cpp:597:20: error: suspicious string literal, probably missing a comma [bugprone-suspicious-missing-comma]` (the split string literals in P6's `eachOnce` list). 997d2257 moves the two split literals into named constants `ACCESSOR_FOG` and `EXPORT_CREATE`; the strings and every assertion are unchanged. Ready run 2 then passed lint and tidy (above).

## Blocker 1 (resolved by Amendment A1; kept for the record): `F16 15b P1`

`tests/test_transparency_lit_csm.cpp:654` is `REQUIRE(countOf(csm, "1.0f/in.position.w") == 2);` (15b P1's canary precondition on the whitespace-free CSM module code). The typed S4 block contains `min(fog.farDistance, 1.0f / in.position.w)` and is inserted into BOTH CSM bodies, so the count is now 4:

```
shaders/transparency_lit_csm.metal:44   transparencyCsmVisibility(..., 1.0f / in.position.w, ...)   (15b, body 1)
shaders/transparency_lit_csm.metal:73   fogOn ? fogLookup(..., min(fog.farDistance, 1.0f / in.position.w), ...)   (17, body 1)
shaders/transparency_lit_csm.metal:132  transparencyCsmVisibility(..., 1.0f / in.position.w, ...)   (15b, body 2)
shaders/transparency_lit_csm.metal:162  fogOn ? fogLookup(..., min(fog.farDistance, 1.0f / in.position.w), ...)   (17, body 2)
```

Message: `tests/test_transparency_lit_csm.cpp:654: FATAL ERROR: REQUIRE( countOf(csm, "1.0f/in.position.w") == 2 ) is NOT correct!  values: REQUIRE( 4 == 2 )`. The brief's "Code at the base" says 15b P1 holds ("the fog block is inserted at the same place of all six, so they hold"); the Python replica evidently did not port this REQUIRE. P2's `FOG_BLOCK` and T3 (a)'s `EXPECTED_BODY` pin the typed text, so the code cannot avoid the literal without changing those too.

Evidence this is the only red: full `phosphor_tests` run at the blocked state (commit 9b132a42 code): 1841 test cases, 1840 passed, 1 failed (`F16 15b P1`); 19298567 assertions, 1 failed. In the same case `CHECK(csmModuleOk(csm, lit, vc))` (line 649, before the REQUIRE) passed: the six bodies stay identical and 15b's twin pins hold. The REQUIRE is FATAL, so lines 655-664 of that case did not run; by reading, line 655's canary (`replaceOnce(csm, "1.0f/in.position.w", "in.position.z")`) replaces the FIRST occurrence, the visibility one at :44, so it still bites, and none of 656-664 touches the fog block (TRANSPARENCY_PARAM_SUN_CSM count stays 2). Not verified by running.

Suggested fix for the orchestrator (one existing test line, to be added to `allow` and `allow_test_change` of the brief, file `tests/test_transparency_lit_csm.cpp`, lines `654`): `REQUIRE(countOf(csm, "1.0f/in.position.w") == 2);` becomes `== 4` (comment: 15b's two visibility expressions and ticket 17's two view depths). Everything else here then stands. Alternatively the typed S4 expression would have to change in S4, T3 (a), P2's `FOG_BLOCK` and `EXPECTED_BODY` together; I did not do that.

## Steps and commits

- Step 0 (no commit): every check passed, no anchor moved, no line drift. Details: sentinel `rg '__[LN]17_'` prints nothing on either copy of the brief; ancestors 3a0865e3, 32dd45cf, 50094844, edb2499a, 493a2c4e, 53531b4d, 3373bc19 all exit 0; `f16_names.h` `:33` `kTransparencyLagCopy`, `:37` `kPassNames{` with size 14, `:42`; `transparency_passes.cpp` `:132` `declareLag`, `:169` `lagRef_.valid() ? lagRef_`, `:238` `bindTexture(lagRef_`; `tests/test_blend_clip.cpp:531` `== 14u`; `giIrradiance(` 1/1/2/2; `giRefs_  = giReads();` `:134`, `bindGiSlots` `:207` / `:276`, `prepareGi(executor);` `:239`; body count `fragment OitOut transparency_lit` 1/1/2/2 (csm 2, lit 1, vc 1, rt 2; rg prints the files in another order); `materials[...].flags);$` 1/1/2/2; cut-out statement 1/1/2/2, old `saturate(value.alpha) == 0.0f) discard` absent; `transparency_shading.h` `:79` `transparencyRowAt`, `:25` gi_common, `:26` raster_transport; `declareRasterTransportRead` `:133`; header `:81`, `:82`, `:86`, `:104`; `cutOutsOk` `:786`, `fallbackCoverageOk` `:841`; nothing of ticket 17 anywhere; `fog.metal` `:5-7`, `:139-149`, `fog_apply` `:150`; T3 lines 373-374, 868, 286 / 297, 362-363, 536 / 540 / 557 / 559, 531 and the T2 range ends (`tests/test_transparency_lit.cpp` 29 / 191, `tests/test_overflow_indexed.cpp` 124 / 157) as typed. Note: the copy of the brief inside the slot (`.scratch/f16/briefs/17.md`, 1975 lines) is the unfilled draft (`__BASE10__` in line 1, no re-typing record); I followed the filled copy `/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16/.scratch/f16/briefs/17.md` (2096 lines) as instructed. Baseline after rebuilding `phosphor_tests` at the base: `-tc="F16 26*"` 21 cases, 379 assertions, all passed.
- Step 1 red: d55c4b87 (T1 `tests/f16/17.cmake`, T2 `tests/test_transparency_fog.cpp` 906 lines, T3 (a)-(f), the final `TransparencyFogRefs` / `TransparencyDrawRefs::fog` / `TransparencyFrameParams::fog` declarations, `src/renderer/fog_export_files.h` with the three `// F16 ticket 17 (red stub)` bodies). `--red` recorded "1 failing tests at d55c4b8797" (`build/f16-ready/red-17.json`: failing = `phosphor_tests` only; `f16_17_msl_fog` not failing).
- Step 2 portable: 2baf0e01 (H1 bit line, the two Fragment reads and the composite reads; H8 (a) stubs replaced; H8 (d) `kFogExportSnapshot`, `kPassNames` 14 -> 15). `-tc="F16 17 F*"` 3 cases, 78 assertions passed; the step-2 regression list (`F16 14a L*,15a R*,09a*,13b I*,16 G*,20b L*,26 S*,37*`) 72 cases, 29856 assertions passed.
- Step 3 code: 9b132a42 `17: WIP (blocked)` (S1-S5, H2-H7, H8 (b) (c)) and 5cf6e68d (restores one comment line, see Deviations). `-tc="F16 17 *"` 9 cases, 142 assertions passed; regression filter list in four groups: 14a/14b/15a/15b 58 cases 57 passed, 1 failed (`F16 15b P1`, the blocker); `F16 16 *,26*` 27 cases / 476 assertions passed; `F16 09*,10 *,12 *` 92 cases / 13795017 assertions passed; `13b*,20a*,20b*,22 *,24*,33b*,35a*` 111 cases / 46909 assertions passed. `ctest -R 'f16_17_msl_fog|f16_14a_msl_transparency_lit|f16_14b_msl_transparency_lit_vc|f16_15a_msl_transparency_lit_rt|f16_15b_msl_transparency_lit_csm|f16_09a_msl_transparency|f16_09b_msl_transparency_draw'`: 7/7 passed. `tools/f16_build.sh f16-writer --target phosphor`: exit 0 (log `build/f16-build-logs/f16-writer-20261201T142711.900451Z.log`: `transparency_passes_fog.cpp.o` and `fog_export.cpp.o` built, `phosphor.metallib` linked with the changed modules; the only warnings are the pre-existing unused-function ones of `atmosphere_common.h` / `texture_transform*.h` / `surface_geometry.h`).
- Step 4 (ready, report): ready script not run green (blocked). This report is the last commit.

## Red failures (`--red` run, `build/f16-ready/ctest-release.log`)

Doctest: 1841 test cases, 1824 passed, 17 failed; 19298476 assertions, 37 failed. The 17: the nine new cases (`F16 17 F1`, `F2`, `F3`, `P1`-`P6`) and the eight pins T3 changes (`F16 20b L5`, `F16 10 P1`, `F16 26 P3`, `F16 26 P4`, `F16 26c C5`, `F16 20a M7`, `F16 16 P1`, `F16 14a P3`); `F16 15b P1` was green at red. Three messages:
- F1: `tests/test_transparency_fog.cpp:646: ERROR: CHECK( transparencyLitParams(transparencyParams(f), f, 1u).flags == 137u ) is NOT correct!  values: CHECK( 129 == 137 )`
- F3: `tests/test_transparency_fog.cpp:743: ERROR: CHECK( fogExportFrame(0u, 128u, true, 127u) == 127u ) is NOT correct!  values: CHECK( 0 == 127 )`
- P1: `tests/test_transparency_fog.cpp:817: FATAL ERROR: REQUIRE( lookup.find(LOOKUP_HEAD) != std::string::npos ) is NOT correct!` (the missing `shaders/fog_lookup.h`)
Others: `tests/test_blend_clip.cpp:531: CHECK( f16::kPassNames.size() == 15u )`, `tests/test_raster_transport.cpp:916: CHECK( fallbackCoverageOk(shading) )` (26c C5, T4's note).

## Green counts

`F16 17 *` 9 / 9 cases (142 assertions); F1-F3 3 cases (78); full run at the blocked state 1840 / 1841 (the blocker above). Numbers the tests printed: none beyond counts (F3 writes `build/f16-writer/f16-test-17/export/{integrated.bin 96 B, cells.bin 288 B, params.json}`).

## Deleted lines (`git diff --numstat 3373bc19fb HEAD`, gate 17-DELETED-LINES string)

fog.metal 14, transparency_lit.metal 1, _vc 1, _rt 2, _csm 2, transparency_shading.h 3, transparency.metal 2, transparency_pass_rules.h 0, transparency_passes.h 0, transparency_passes.cpp 0, engine_f16_oit.cpp 0, App.cmake 0, atmosphere_passes.h 0, atmosphere_passes.cpp 2, f16_names.h 1, test_oit_overflow.cpp 1, test_reactive_mask.cpp 2, test_blend_clip.cpp 1: all equal the typed expected values (shading.h counted 3 after 5cf6e68d; it was 4 at 9b132a42). Not run: the orchestrator's gates (17-PINS-BITE, 17-SHADER-FILES, 17-INCLUDERS, 17-BASE-AIR, 17-UNCHANGED); only the numstat above.

## Deviations and rule breaches

- One slip of mine, fixed: in S3's first edit the Edit tool stripped the meaningful trailing space of my anchor (`//   transparencyCutOut ` + the existing line) and moved the existing 26c comment line `//   transparencyCutOut          F16 ticket 26c: ...` by one column (a 4th deleted line in `shaders/transparency_shading.h`). Found by the numstat; restored in 5cf6e68d (a follow-up commit, no amend). The WIP commit 9b132a42 therefore contains the 9-space version of that comment line; the tip is correct.
- Beyond the brief's steps I ran, while blocked, the full `phosphor_tests` binary (no filter, a real run), the `phosphor` target build and the seven MSL ctests, to show the blocker is the only red. All are command forms the brief allows. No GPU process, no push / fetch / gh, no `cp` / `mv` / `rm`, no redirection, no pipe, no heredoc, no `cd`, no subagent, no Artifact tool, no amend. Waiting rule kept (no tool call while a background command ran).
- In T2 I added `<span>` and `<iterator>` includes (used by F3 and P3) next to the listed ones; `with` is a template (`template <typename T> T with(const T&, std::string T::*, const std::string&)`) shared by P2-P6.
- No other deviation: every item text (S1-S5, H1-H8, T1-T4) was applied as typed; the copied helper ranges were verified line for line against their sources with `rg -v -x -F -f` (no line missing; counts 163 and 34 lines).

## Not sure of

- `fogExportParams`: `j["integratedStride"] = sizeof(GPUFogIntegrated)` stores a `size_t`; F3 reads it back as `u32` and it passes (16 / 48). Nothing else uncertain in the code; the lit-module and composite behaviour on the GPU is untested (below).
- Residual risk in the suggested fix: lines 655-664 of `F16 15b P1` were not executed (FATAL REQUIRE); read as unaffected (see above).

## Frozen for 17b / 35b / 19 / 27 (as implemented in 5cf6e68d)

- `shaders/fog_lookup.h` (`#pragma once`, includes `atmosphere_common.h` inside a `-Wunused-function` pragma region; every function `static __attribute__((unused))`): `float fogSlice(float normalized, constant GPUFogParams& p)`, `uint fogIndex(uint3 c, constant GPUFogParams& p)` (`(c.z * gridY + c.y) * gridX + c.x`), `float3 fogRay(uint2 cell, constant GPUFogParams& p)`, `GPUFogIntegrated fogPrefix(uint2 column, float viewDepth, constant GPUFogParams& p, const device GPUFogIntegrated* integrated, const device GPUFogCell* cells)`, `float4 fogLookup(uint2 pixel, float viewDepth, constant GPUFogParams& p, const device GPUFogIntegrated* integrated, const device GPUFogCell* cells)` returning `float4(L, T)` (`pixel` in the render size `outputWidth / outputHeight`, pixel centre `+0.5` applied once inside; `viewDepth` clamped by the caller to `farDistance`), `float fogOpaqueViewDepth(uint2 pixel, texture2d<float, access::read> depth, constant GPUFogParams& p)`, `half4 fogOpaqueRow(half4 accumulated, uint2 pixel, texture2d<float, access::read> depth, constant GPUFogParams& p, const device GPUFogIntegrated*, const device GPUFogCell*)`. `fog.metal` includes it (`fogSlice` ... `fogPrefix` moved verbatim) and keeps its own blend and view depth (declared duplication, pinned equal by P1).
- Accessor `AtmospherePasses::ReadResources` (set only with `--fog on`): `rg::BufferRef fogIntegratedRef, fogCellsRef` ("Integrated froxel volume" / "Filtered froxel injection", `ImportPerFrame`, the filtered injection, not the fresh one), `MTL::Buffer* fogIntegrated, fogCells` (the frame slot's `fogIntegrated` / `fogFiltered`), `MTL::GPUAddress fogParams` (this frame's `GPUFogParams` upload).
- Header and bits: `transparencyFog(float3 C, float a, float transmittedWeight, float4 fog) -> float3` = `a * (C * fog.w + (1 - transmittedWeight) * fog.xyz)`; `transparencyRowFog(ShadingResult, float4 fog)`; `transparencyRowAt(value, pyramid, pixel, width, height, levels, materialFlags, bool fogOn, float4 fog)` fogs the key's early branch (`transparencyRowFog(value, fog)`), 26c's zero-weight branch (`transparencyRowFog(covered, fog)`, coverage `a`) and the raster row (`transparencyFog(value.color, a, tl, fog) + a * (value.transmittedWeight * bgR - tl * bg0)`, `tl` = `rasterTransportLuminance(transmittedWeight)`). `TRANSPARENCY_PARAM_FOG` (8) is set by `transparencyLitParams` when `TransparencyFrameParams::fog && corrupt != TRANSPARENCY_CORRUPT_FOG_OPAQUE_DEPTH`.
- The six bodies: right after 26c's cut-out statement, `const bool fogOn = (p.flags & TRANSPARENCY_PARAM_FOG) != 0u;` and `const float4 fogLT = fogOn ? fogLookup(uint2(in.position.xy), min(fog.farDistance, 1.0f / in.position.w), fog, fogIntegrated, fogCells) : float4(0.0f, 0.0f, 0.0f, 1.0f);`, and `fogOn, fogLT` as the last two arguments of the `transparencyRowAt` call. `transparency_lit_csm.metal` now has four `1.0f / in.position.w` (the blocker).
- Module: `TransparencyFogRefs { rg::BufferRef integrated, cells; rg::TextureRef opaqueDepth; }`, `TransparencyDrawRefs::fog`, `TransparencyFrameParams::fog`; `TransparencyPasses::setFogSource(const AtmospherePasses*, bool opaqueDepthControl)` and `fogRows()`; private `declareFogReads(TransparencyDrawRefs&, rg::TextureRef depth)` (after `declareRasterTransportRead`, before `giRefs_  = giReads();`), `prepareFog()` (last statement of `bindFrame`), `bindFogSlots(table)` (after `bindGiSlots` in both draws), `bindCompositeFog(ctx, acc)` (before `lighting::dispatch(` in `encodeComposite`); members `fog_`, `fogControl_`, `fogRefs_`, `fogParams_`, `fogIntegrated_`, `fogCells_`. The "Transparency" pass reads the two buffers at `StageFragment` (`ShaderRead`); under `--debug-transparency-corrupt fog-opaque-depth` the composite reads the scene depth and both buffers at `StageDispatch` (`opaqueDepth` valid only then). Fog off: lit tables keep 14a's zero buffer at 23-25; the composite's slots 23-25 hold one zeroed `GPUFogParams` from the frame upload ring and `TF_COMPOSITE_DEPTH` holds the accumulation texture. The composite reads the depth only when `params.corrupt == TRANSPARENCY_CORRUPT_FOG_OPAQUE_DEPTH`.
- `--export-fog DIR` (`src/renderer/fog_export_files.h`, `src/platform/metal/fog_export.{h,cpp}`): files `integrated.bin` (gridX*gridY*gridZ `GPUFogIntegrated`, 16 B, float32 LE, index `(z * gridY + y) * gridX + x`), `cells.bin` (same count of `GPUFogCell`, 48 B), `params.json` (keys `schema` = `phos.f16-fog-export.v1`, `frame`, `gridX`, `gridY`, `gridZ`, `nearDistance`, `farDistance`, `outputWidth`, `outputHeight`, `view[16]`, `inverseViewProjection[16]`, `cameraPosition[3]`, `integratedStride` 16, `cellStride` 48, `index` `"(z * gridY + y) * gridX + x"`; `dump(1)`). Exported frame `fogExportFrame(warmup, frames, captureLinear, captureLinearFrame)` = the `--capture-linear-frame` when `--capture-linear` is given, else `warmup + frames - 1`. Pass `"Fog export snapshot"` (`f16::pass::kFogExportSnapshot`, `kPassNames` now 15) on that frame only (blit, `CopySrc` / `CopyDst`, `ImportPerFrame | ImportOutput` imports "Fog export integrated" / "Fog export cells"); files written from `AtmospherePasses::consumeDiagnostics` once the frame's shared-event value passed; log line `F16 fog export: frame N written to DIR`; a write failure throws.
- No option, report field, GPU struct, slot, pipeline descriptor, request, readiness rule or archive entry was added; one pass name.

## What needs the GPU (not checked)

The lit mesh / indexed pipelines of the six bodies and the composite compile, link and pass the 56-byte imageblock admission with the fog branch (only the metallib link and `-fsyntax-only` are evidenced); that the Dispatch -> Fragment queue barrier orders the froxel buffers before the lookup; that ICB-executed fragments of the indexed draw read the inherited buffers 23-25 (R12); FOG-1 (p99 of `e` <= 1 % per pane) and its `fog-opaque-depth` control (> 1 %), FOG-2 (mean `e` <= 5 %) and its doubled-extinction control (> 10 % on pane B), the forced-Apple9 pair, the `@csm` rerun, `fog-pane-400`; the F14 cases `fog-slicing`, `fog-slicing-height`, `fog-homogeneous-oracle` 0 ULP; "Fog off" identity of 14a's `lit-grid-alpha1` and the composite on blended scenes without fog (R13); `fog-pane` under `--debug-async-compute` / `--debug-graph-transients`; API + shader validation 0 messages (the composite's stand-ins, R10); `GPU allocations 0` in measured frames (the export buffers are created at construction); the export files of a real run (snapshot pass, shared-event test, JSON values); identity (`tools/f16_exact.sh`, `visual_check` x4); the D2 band.

## Ready-script output

`--red` run (at d55c4b87):
```
f16_ticket_ready: 15:07:11 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 15:07:34 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 15:07:44 ctest release
f16_ticket_ready: 15:13:08 ctest asan
f16_ticket_ready --red: recorded 1 failing tests at d55c4b8797
```
Green run 1 (tip ead5336e, after Amendment A1):
```
f16_ticket_ready: 15:33:39 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 15:33:41 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready 17: RED at tidy (lint): bash tools/f16_tidy_diff.sh --base... exit 1
```
Green run 2 (tip 997d2257, after the tidy fix):
```
f16_ticket_ready: 15:34:50 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 15:34:56 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 15:35:14 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 15:35:32 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 15:35:50 ctest release
f16_ticket_ready: 15:41:06 ctest asan
f16_ticket_ready 17: RED at ctest (test-failure): failing tests: ['f16_costs_python']
```
Green run 3 (tip 1a45f567, after Amendment A2): GREEN.
```
f16_ticket_ready: 15:51:21 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 15:51:27 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 15:52:01 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 15:52:02 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 15:52:02 ctest release
f16_ticket_ready: 16:02:43 ctest asan
f16_ticket_ready: 16:15:21 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 17: GREEN at 1a45f567ab
```
(The statements above that say "blocked" or "not run green" are the history of runs 1 and 2 and the earlier stops; the ready script is GREEN at the commit above, before this report commit.)
