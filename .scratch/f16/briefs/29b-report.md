# Brief 29b report (29 correctness follow-ups, engine side: one dispersion predicate for the support report and the packed record word, renamed glTF refusal test)

Status: written. The ready script is GREEN at c52ac75546 (scope, tests "no weakening markers", lint, tidy, build x2, ctest release 175/175 and asan 1/1, shaders `tools/syntax_check_macos.sh`, hygiene; 678.2 s). Base da0ae77a (slot B, branch `f16/29b`). The followed brief is `.../worktrees/phase-f16/.scratch/f16/briefs/29b.md`. Nothing was run on a GPU.

## Step 0 (no commit)
- `log --oneline -1 --grep '^29: merge'` prints `aa9b4f76`; `log --oneline aa9b4f76..HEAD -- <the five allow files>` printed nothing; `rg -n 'packedDispersion'` over `src` and `tests` printed nothing; branch `f16/29b`, HEAD = `da0ae77ac87734fcb893c995d8b43730e8d58385`, tree clean.
- Every anchor found by text at the brief's line numbers (no drift): `#include <array>` `material_description.h:18`, `#include <functional>` `:19`, `VolumeBlock::dispersion` `:174` (the spelling is column-aligned, `float                dispersion          = 0.0f;`), `featureActive` `:299`, `sceneDepthThickness` `:301`, blank `:302`; `material_support.cpp:368` (condition) / `:369`, the comment `:365-367`, `withTransmissionTransport` `:528`; `material_extension_pack.cpp:4` `#include <cmath>`, `:91` the dispersion line, comment `:89-90`; `tests/test_raster_transport_dispersion.cpp` 509 lines, `parseOne` `:186`, `glass` `:204`, `encodingOf` `:223`, last case `F16 29 P4` ending at `:509`; `tests/test_gltf_loader.cpp:525` the old case line exactly as quoted (and `rg -F 'whose feature is not rendered'` over `tests`, `src`, `tools` printed only that line).
- Baseline: `phosphor_tests` built in the slot (exit 0), then `-tc="F16 29*,glTF loader*,support report*"`: 30 cases, 326 assertions, all passed.

## Steps and commits
- Step 1 red: `2e3907b7` (H1: `#include <cmath>` and `packedDispersion` in `src/renderer/material_description.h`; T1: `F16 29b D5` appended to `tests/test_raster_transport_dispersion.cpp`). Built `phosphor_tests` (exit 0); `-tc="F16 29b*"` : 1 case, 0 passed, 1 failed; assertions 30, 27 passed, 3 failed. `--red` recorded "1 failing tests at 2e3907b787" (`build/f16-ready/red-29b.json`, failing `phosphor_tests`).
- Step 2 code: `c52ac755` (S1 `material_support.cpp:368`, P1 `material_extension_pack.cpp:91`, T2 `tests/test_gltf_loader.cpp:525`). Built `phosphor_tests` (exit 0); `-tc="F16 29b*"`: 1 case, 30 assertions, all passed. The brief's regression list `-tc="F16 29*,glTF*,support report*,material description*,extension records*,F16 02*,f16 02*,F16 03*,F16 06*,F16 24*,F16 27b*,F16 28*"`: 212 cases, 9161 assertions, all passed (no case of those families turned red).
- Step 3: ready run GREEN at `c52ac75546` (output below); this report is the last commit.

## Red failures (`-tc="F16 29b*"` at 2e3907b7, and the `--red` run's ctest-release.log)
The ready `--red` run (`build/f16-ready/ctest-release.log`): `[doctest] test cases: 1929 | 1928 passed | 1 failed`, `assertions: 19311739 | 19311736 passed | 3 failed`. The one failing case is `F16 29b D5`; no other case failed. The three messages (identical in my direct run and in the ready run):
- `tests/test_raster_transport_dispersion.cpp:528: ERROR: CHECK( encodingOf(buildSupportReport(infinite, info), "dispersion") == nullptr ) is NOT correct!  values: CHECK( 1 == nullptr )`
- `tests/test_raster_transport_dispersion.cpp:536: ERROR: CHECK( encodingOf(buildSupportReport(p.description, p.info), "dispersion") == nullptr ) is NOT correct!  values: CHECK( 1 == nullptr )` (the glTF `"dispersion": 1e39` material)
- `tests/test_raster_transport_dispersion.cpp:555: ERROR: CHECK( (encodingOf(buildSupportReport(d, info), "dispersion") != nullptr) == row.listed ) is NOT correct!  values: CHECK( true == false )  logged: row.value := inf`

These are exactly the three report checks the brief names; every `packedDispersion` check and every `packMaterialExtensions` check passed at the red commit.

## Green counts
`F16 29b*` 1 case / 30 assertions; regression list 212 cases / 9161 assertions; baseline before the change 30 / 326 (`F16 29*,glTF loader*,support report*`); ready run: ctest release 175/175 (`phosphor_tests` Passed; `f16_29_msl_dispersion`, `f16_28_msl_liquid`, `f16_27b_msl_foreground`, `f16_27_msl_volume`, `f16_26_msl_math` and the lit-module MSL units Passed), ctest asan 1/1.

## Deleted lines (`git diff --numstat da0ae77ac8`, gate 29B-DELETED-LINES; the gate command itself was not run)
`material_description.h` 5 added / 0 deleted, `material_support.cpp` 1 / 1, `material_extension_pack.cpp` 1 / 1, `test_raster_transport_dispersion.cpp` 49 / 0, `test_gltf_loader.cpp` 1 / 1. These equal the gate's expected deleted counts (0, 1, 1, 0, 1). No file outside the five (and this report) is changed. Gate 29B-ONE-PREDICATE's counts by reading the committed files: `material_description.h` 1 `packedDispersion(` and 1 `std::isfinite(`, `material_extension_pack.cpp` 1 and 0, `material_support.cpp` 1 and 0 (the doc comment of H1 does not contain `packedDispersion(`).

## Deviations
None. H1, S1, P1, T1 and T2 are the brief's texts verbatim (T1's blank line, banner comment and case; the S1 / P1 replacement lines). The ready script's tidy item passed on the first run (no finding on an added line).

## Rule breaches
None known. No GPU process, no `MTL_*`, no push / fetch / pull / `gh`, no `cd`, no heredoc, no redirection, no pipe, no `cp` / `mv` / `rm`, no `sed -i`, no `patch`, no amend, no subagent, no Artifact tool, no gate command of the brief. I made no tool call while a background command ran; the output files of finished background commands were read only after their completion notifications. `cat` was used on `build/f16-ready/red-29b.json` and `ready.json` (read-only, after the runs finished).

## Not sure of
- Nothing in the code. The brief's claim "the pack's result is bit-identical for every float" holds by construction (the helper body is the old pack expression); I did not compare record bytes against the base build over a float sweep (D3 of 29, `F16 29 D3`, and D5's rows cover inf / -inf / NaN / -1 / 0 / 1 / 20 / 1e38 for word 17, all passing).
- `material_support.cpp:368` is now a longer line (about 150 columns, as the brief's text prescribes); `clang-format` was not run (not part of the ready script).

## Needs the GPU
Nothing of this brief needs the device: the record words are unchanged for every asset and the report change is portable. (The orchestrator's final battery still runs 29's keys through 29a1.)

## Frozen for 46
`[[nodiscard]] inline float packedDispersion(float dispersion)` in `src/renderer/material_description.h` (after `sceneDepthThickness`, `<cmath>` added to that header's includes) = `std::isfinite(dispersion) && dispersion > 0.0f ? dispersion : 0.0f`. Its two callers: the record's word 17 (`src/renderer/material_extension_pack.cpp:91`, `r.dispersion = packedDispersion(vo.dispersion);`) and the support report's condition (`src/renderer/material_support.cpp:368`, `packedDispersion(desc.volume->dispersion) > 0.0f`, so a +inf dispersion is no longer listed as `dispersion: approximated`). The test case `F16 29b D5` (`tests/test_raster_transport_dispersion.cpp:513`); the renamed loader case `glTF loader: a required extension not understood by this loader (KHR_texture_basisu) refuses the asset, an optional one loads` (`tests/test_gltf_loader.cpp:525`). Word 17 of record 1 is unchanged for every input; the report differs from the base only for a volume whose dispersion is +inf.

## Ready-script output
Red run (at 2e3907b787):
```
f16_ticket_ready: 07:20:58 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 07:21:17 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 07:21:54 ctest release
f16_ticket_ready: 07:26:39 ctest asan
f16_ticket_ready --red: recorded 1 failing tests at 2e3907b787
```
Green run (at c52ac75546):
```
f16_ticket_ready: 07:33:01 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 07:33:02 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 07:33:10 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 07:33:10 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 07:33:13 ctest release
f16_ticket_ready: 07:38:03 ctest asan
f16_ticket_ready: 07:43:45 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 29b: GREEN at c52ac75546
```
(`ready.json`: scope, tests "no weakening markers", lint, tidy, build, build, ctest "deferred to merge: []; base red: []", shaders, hygiene all passed; 678.2 s. ctest release 175/175, asan 1/1. The f16_b0_heavy_lock test passed in this run.)
