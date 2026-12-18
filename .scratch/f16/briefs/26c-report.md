# Brief 26c report (engine side: keyed alpha cut-out of routed MASK / OPAQUE glass, zero-weight coverage, signed half range)

Status: written. The ready script is GREEN at e368569bbf (scope, tests, lint, tidy, build x2, ctest release and asan, shaders, hygiene). Base 510072eb06 (slot C, branch `f16/26c`).

## Steps and commits
- Step 0 (no commit): every check passed at the base, no anchor moved, no drift. `merge-base --is-ancestor 53531b4d HEAD` exit 0; the `rg` for `rasterTransportDiscard|transparencyCutOut|oitResolveHalfRange|F16 26c` printed nothing; 14a's discard line six times (lit :50, vc :168, rt :80 / :163, csm :66 / :147) and the `fragment OitOut transparency_lit` counts csm 2, lit 1, vc 1, rt 2 (rg printed them in another file order than the brief, same values); `raster_transport_math.h` :10, :32, :57, :68; `oit_rows.h` :43, :46, :48; `oit_composite_math.h` :97, :105; resolve return :86; `transparency_shading.h` :15, :74, :77, :90 and 92 lines (the quoted early return and argument lines read as in the brief); the three T3 base lines and the three file tails match. Baseline after rebuilding `phosphor_tests` at the base: `-tc="F16 26*"` 16 cases, 267 assertions, all passed.
- Step 1 red: 98ae9184 (T1 appended to `tests/test_raster_transport.cpp`, T2 to `tests/test_oit_rows.cpp`, T4 (a) in the MSL math file, T4 (b) stubs in `raster_transport_math.h` and `oit_composite_math.h`; no shader change). `--red` recorded "1 failing tests at 98ae9184c7" (`build/f16-ready/red-26c.json`: failing = `phosphor_tests` only; `f16_26_msl_math` stayed green).
- Step 2 code: e368569b (S1-S6 replacing the stubs, T3 (a) / (b) / (c)). `phosphor_tests` built; `F16 26c*` 5 cases green; the 15-filter regression list green; the ten MSL ctests passed; `--target phosphor` exit 0 with no warning or error line in its output.
- Step 3 green: ready run GREEN at e368569bbf; this report committed afterwards.

## Red failures (ctest-release.log of the `--red` run)
Doctest: 1832 test cases, 1827 passed, 5 failed; 19298428 assertions, 44 failed. The five failing cases are exactly `F16 26c C1`, `C2`, `C3`, `C4`, `C5`; no other case failed. Three messages:
- `tests/test_oit_rows.cpp:732: ERROR: CHECK( oitHalfRange(-65520.0f) == -65504.0f ) is NOT correct!` (C4; 14 failed CHECKs in the case)
- `tests/test_raster_transport.cpp:850: ERROR: CHECK( rasterTransportDiscard(0.0f, 0.0f, MATERIAL_FLAG_BLEND) ) is NOT correct!` (C1, the stub returns false)
- `tests/test_raster_transport.cpp:878: ERROR: CHECK( cutOutsOk(files, shadingCode, mathCode) ) is NOT correct!` (C2), followed by `:779: FATAL ERROR: REQUIRE( at != std::string::npos ) is NOT correct!` (the first canary's `replaceLast`). C3 and C5 stop on `:196: FATAL ERROR: REQUIRE( countOf(code, from) == 1 ) is NOT correct!` (`damage` of the absent anchor), after `CHECK( halfRangesOk(rows, composite, resolve) )` (:906) and `CHECK( fallbackCoverageOk(shading) )` (:916) failed.

## Green counts
- `-tc="F16 26c*"`: 5 cases, 112 assertions, all passed.
- Regression list (`F16 09a*,09b*,10 *,12 *,13b*,14a*,14b*,15a*,15b*,16*,20a*,20b*,26 *,33b*,35a*`): 256 cases, 13 842 173 assertions, all passed.
- ctest of the ten MSL checks (f16_26_msl_math, 09a, 09b, 12, 33a, 33b, 14a, 14b, 15a, 15b): 10/10 passed.
- Ready run: ctest release 153/153 passed, ctest asan 1/1 passed (`build/f16-ready/ctest-*.log`).

## Deleted lines (`git diff --numstat 510072eb06` at e368569b; gate 26C-DELETED-LINES, fourteen files)
transparency_shading.h 5 (added 20), oit_rows.h 4 (added 6), transparency_lit.metal 1, _vc 1, _rt 2, _csm 2, transparency.metal 1, raster_transport_math.h 0 (added 9), oit_composite_math.h 0 (added 8), tests/f16/msl/26_raster_transport_math.metal 0, test_oit_rows.cpp 0 (added 45), test_raster_transport.cpp 1 (added 189), test_transparency_lit.cpp 1, test_transparency_pass.cpp 1. All equal the brief's expected values. Line counts: `transparency_shading.h` 107, `test_transparency_lit.cpp` 656, `test_transparency_pass.cpp` 921, `test_raster_transport.cpp` 923 (735 + 188). T3 (a) line is 230 characters, T3 (c) line 1035, the S2 statement line 136 characters (all checked with `rg '^.{N}$'`).

## Deviations
None. Every item text was applied as typed in the brief. I used Edit with `replace_all` for the rt and csm modules; the red stubs are exactly T4 (b) (no `(void)` casts). No existing line changed other than the three of T3.

## Rule breaches
None known. I ran no gate command, no GPU process, no list flag; the build and test commands were run plain and in the background, and I made no tool call while a background command ran.

## Moved anchors
None at step 0. After the edit (as the brief predicted): statement line at lit :51, vc :169, rt :81 / :165, csm :67 / :149 (comment line one above); row call at lit :52-53, vc :170-171, rt :82-83 / :166-167, csm :68-69 / :150-151; `transparency_shading.h` entry `transparencyCutOut` :17-18, `#ifndef` block :19-21, comment :70-78, `transparencyRowAt` :79-99, F4 (i) lines :88-93, helper comment :101-103, `transparencyCutOut` :104-107.

## Not sure of
- Nothing found uncertain in the code. The compile of the eight changed modules into the device metallib is evidenced by the `--target phosphor` build and the ready script's `syntax_check_macos.sh`; their behaviour on the GPU is not (below). I did not run the orchestrator's gates 26C-SHADER-FILES / 26C-BASE-AIR / 26C-BLEND-AIR / 26C-DELETED-LINES / 26C-UNCHANGED (only the numstat counts above).

## Frozen for 17 / 19 / 27 (as merged, e368569b)
Shader statement in all six lit bodies (two lines, four-space indent, the comment line directly above the statement; statement line 136 characters; lit :50-51, vc :168-169, rt :80-81 / :164-165, csm :66-67 / :148-149):
```
    // F16 ticket 26c: the alpha cut-out (transparency_shading.h): 14a's a == 0, or the glTF alpha mode under raster transport
    if (transparencyCutOut(value.alpha, materials[in.materialIndex].alphaCutoff, materials[in.materialIndex].flags)) discard_fragment();
```
`transparencyRowAt` (`shaders/transparency_shading.h:79-99`, its comment :70-78):
```
static __attribute__((unused)) TransparencyRow transparencyRowAt(ShadingResult value, texture2d<float> pyramid, uint2 pixel, uint width,
                                                                uint height, uint levels, uint materialFlags) {
    if ((kTransparency & TRANSPARENCY_RASTER_TRANSPORT) == 0u) return transparencyRow(value);
    const float a = rasterTransportCoverage(value.alpha, materialFlags);
    if (!lobeHas(value.lobes.features, MATERIAL_FEATURE_TRANSMISSION) || all(value.transmittedWeight == float3(0.0f))) {
        ShadingResult covered = value;
        covered.alpha = a; // saturate(a) == saturate(alpha) for a blended material, 1 for any other
        return transparencyRow(covered);
    }
    const float3 bg0 = levels != 0u ? pyramid.read(pixel, 0u).rgb : float3(0.0f);
    ... (bgR, :89-93 unchanged) ...
    const RasterTransportRow row =
        rasterTransportRow(RasterTransportRgb{value.color.r, value.color.g, value.color.b},
                           RasterTransportRgb{value.transmittedWeight.r, value.transmittedWeight.g, value.transmittedWeight.b},
                           RasterTransportRgb{bgR.r, bgR.g, bgR.b}, RasterTransportRgb{bg0.r, bg0.g, bg0.b}, a);
    return TransparencyRow{half3(half(oitHalfRange(row.r)), half(oitHalfRange(row.g)), half(oitHalfRange(row.b))), half(row.t)};
}
```
`transparencyCutOut` (`shaders/transparency_shading.h:101-107`, the file's last function and last line):
```
// F16 ticket 26c: the alpha cut-out of a lit body (each lit body discards on it right after shadeSurface, before its row).  On a
// pipeline without TRANSPARENCY_RASTER_TRANSPORT every fragment is blended: 14a's rule a == 0 (no coverage, no row) in 14a's own
// expression, so those pipelines keep 14a's code; with the bit, the glTF alpha mode (renderer/raster_transport_math.h).
static __attribute__((unused)) bool transparencyCutOut(float alpha, float alphaCutoff, uint materialFlags) {
    if ((kTransparency & TRANSPARENCY_RASTER_TRANSPORT) == 0u) return saturate(alpha) == 0.0f;
    return rasterTransportDiscard(alpha, alphaCutoff, materialFlags);
}
```
Other texts: `rasterTransportDiscard` (`src/renderer/raster_transport_math.h`, right after `rasterTransportCoverage`, header entry `cut-out` at :11-12), `oitHalfRange` (`src/renderer/oit_rows.h:43-51`, body `return x < 65504.0f ? (x > -65504.0f ? x : -65504.0f) : 65504.0f;`), `oitResolveHalfRange` (`src/renderer/oit_composite_math.h`, last function before `} // namespace phosphor`), resolve return (`shaders/transparency.metal:86`, in place). Existing test lines: `tests/test_transparency_lit.cpp:373`, `tests/test_transparency_pass.cpp:313`, `tests/test_raster_transport.cpp:559` are T3 (a) / (b) / (c). C5's needles (`ROW_KEY`, `ROW_UNCOVERED`, `ROW_COVERAGE`, `ROW_NO_WEIGHT`, `ROW_COVERED`, `ROW_FALLBACK`, `ROW_RASTER_A`) hold once and in order in the body above.

## What you cannot check (needs the GPU)
- The pipelines' behaviour of the eight changed modules (the lit pairs, `transparency`, `transparency_draw`, `transparency_burst`, `particles_raster`): the TransmissionTest raster capture and its pre-26c control (procedure 3 (a)), the class (b) identity captures (procedure 3 (b)), validation of the lit raster pipelines with the new statement.
- Defect 2 and the zero-weight fallback (R10) have no device rig: the clamp is CPU evidence (C3, C4) only, the fallback is text evidence (C5) only. C4's +inf / NaN rows are C++ evidence only (the MSL build uses fast math).
- The orchestrator's gates 26C-BASE-AIR, 26C-BLEND-AIR (constant 28 = 9), 26C-SHADER-FILES, 26C-UNCHANGED and the CPU archive build were not run by me.

## Ready output
```
f16_ticket_ready: 14:17:59 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 14:18:01 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 14:18:13 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 14:18:14 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 14:18:31 ctest release
f16_ticket_ready: 14:23:52 ctest asan
f16_ticket_ready: 14:29:34 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 26c: GREEN at e368569bbf
```
(`ready.json`: scope, tests "no weakening markers", lint, tidy, build, build, ctest "deferred to merge: []; base red: []", shaders, hygiene all passed; 729.5 s.)
