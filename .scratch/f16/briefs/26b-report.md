# Report 26b — raster transport, thin-walled: clip-glass-orbit rig, glass clip groups, key module (slot D, branch f16/26b, base fe30c21180)

Status: **written** (the full ready script is GREEN at 61366125bb). Nothing was run on the GPU. Not verified on a device.

## Step 0 (no commit)

- Merges in the base (`git log`): 26a1 `877bc580`, 26 `53531b4d`, 20b1 `dbd734b0`, 20b `493a2c4e`, 25b `ab23615a`, 24 `1865e01c`, 45 `e8c67e32`. NOT merged: 17b, 19b, 27a1, 35b1 (so no extra doctest filters and no extra registry consumers were added).
- Every anchor of the brief was found once in its scope, at the brief's own line numbers (no line moved): header `bool clipOrbit` :63, `ClipBlendOrbit` :360, `ClipOrbitCentreY` :361, `ClipCheckerWidth` :365, `clipOrbitCamera` :371; source `parse` branch :270, `stableBase` :488, `addClipPaneMaterial` :697, `unitQuad` :713, `spec` :799-800, wall statement :1144, `if (!s.bg) {` :1145 (the other `if (!s.bg) {` hits, :1273 :1390 :1408 :1478, are outside the pane-room block); clip tool 20b1 header :340, registration :545, 42b header :548, 42b registration :795, `if __name__` :798 (42b's registration is the last statement before it); 04's line 72 text is exactly the brief's base text; 25b `R11_EXTRA` :35, `FOG_EXTRA` :40; `fd` and `rg` for 26b / glass names found nothing.
- Engine / tool citations confirmed by text: `src/diagnostics/bench_report.cpp:221` (`pass_present`), `:232` (`pyramid_bytes`), `:236` (`raster_transport_instances`), `:194` (`sun_index`), `:207` / `:209` (`fog_homogeneous`, `volume_oracle`; the brief cites :205-209); `src/core/launch_options_f16.cpp:207` (`--transmission raster is refused with --transparency off`, inside the cited :206-211); `src/pipeline/pipeline_registry.cpp:26` (`fallbacks %u (draws %llu)`, inside :24-30); `src/app/engine.cpp:462` (60 degrees), `:673` (fixed dt 1/60), `:1531` (`scriptedCamera(sceneTime_ + dt, ...)`). Not looked up (used only in comments of the fog kind, no code depends on them): `engine_f16_glass.cpp:120`, `engine.cpp:2332-2333`, `volume_diagnostics.cpp:142-143`, `launch_options.cpp:727-728`, `:1355-1356`.

## Steps and commits

1. **Red** `3dd29389`: header A (a)+(b) real, `tests/test_glass_clip.cpp` (B, verbatim), `tests/f16/26b.cmake`, `tools/test_f16_clip_glass.py` (F), `tools/f16_keys/26b.py` (E, verbatim), clip tool section C with real constants and inert bodies (`()`, `{}`, `[]`, nothing, `None`; registration line present). `--red` recorded `f16_clip_glass_python` and `phosphor_tests` failing at `3dd2938902` (`build/f16-ready/red-26b.json`; the ready script prints no failure text, the text below is from my own runs of the doctest binary and the uv Python test at that commit).
   - Doctest `F16 26b*`: 4 test cases, 4 failed; 11 assertions, 8 failed. Quoted: `tests/test_glass_clip.cpp:85: ERROR: CHECK( TransparencyValidation::validScenario("clip-glass-orbit") ) is NOT correct!  values: CHECK( false )`; `test case THREW exception: Unknown transparency validation scenario: clip-glass-orbit` (G1 and G3); `CHECK( parseGlass(args, o, error) ) is NOT correct!  logged: error := --material-scenario: unknown scenario` (G4).
   - Python `tools/test_f16_clip_glass.py`: 34 tests, 18 not passing (11 failures, 7 errors), 16 passing (Constants, the Key tests, FogReport, Section and others). Quoted: `AssertionError: {} != {'pane-g': [592, 280, 96, 202]}` (Rois.test_the_rois_at_two_sizes); `AssertionError: Lists differ: [] != ['glass', 'glass-fog', 'glass-fog-seeds-0'[140 chars]s-3']` (Registry.test_the_entries); `KeyError: 'pane-g'` (SyntheticLag, from the inert `glass_rois`).
2. **Bench** `d62e9df0`: item A (c)-(g) in `transparency_validation.cpp` (`git diff --numstat` source 50 added / 2 removed; header 10 added / 0 removed, committed in step 1). Build `phosphor_tests`, then `phosphor_tests -tc="F16 26b*,F16 04*,F16 11*,F16 12*,F16 14a1*,F16 15a1*,F16 16b*,F16 20a*,F16 20b*,F16 22*,F16 23*,F16 24*,F16 25b*,F16 26a1*,F16 33b*,F16 45*"`: 202 test cases passed, 58864 assertions, 0 failed; `F16 26b*` alone: 4 cases, 125 assertions, all passed.
3. **Runner** `61366125`: item C real bodies (`git diff fe30c211 -- tools/f16_clip_check.py`: one hunk, 120 added, 0 removed) and item D (line 72 of `tools/test_f16_clip_check.py`, 1 line changed). `tools/test_f16_clip_glass.py`: 34 tests OK (68.4 s). ctest over the step-3 regex: 39 of 39 passed (including `f16_clip_glass_python` 73 s, `f16_clip_check_python`, `f16_clip_blend_python`, `f16_clip_decal_python`, `f16_check_python`, `f16_keys_25b_python`, `f16_keys_26_python`). Plans: `f16_check.py --only clip-glass-orbit` prints `# clip-glass-orbit: active (ticket 26b, gate temporal)`; `f16_clip_check.py --only glass` prints `# glass / clip-glass-orbit`, `# glass / clip-glass-orbit-lag` (the lag command ends `--report .../clip-glass-orbit-lag/report.json --transmission raster --debug-transparency-corrupt lag --offscreen`) and `NOT_EXECUTED: planned 2 cases of 1 clip groups, ...`.
4. **Green**: `python3 -I tools/f16_ticket_ready.py 26b --repo <slot>` output:
   ```
   f16_ticket_ready: 14:51:57 lint: bash tools/f16_trap_lint.sh --base
   f16_ticket_ready: 14:51:58 tidy: bash tools/f16_tidy_diff.sh --base
   f16_ticket_ready: 14:52:04 build: bash tools/f16_build.sh f16-writer
   f16_ticket_ready: 14:52:04 build: bash tools/f16_build.sh f16-writer-asan
   f16_ticket_ready: 14:52:07 ctest release
   f16_ticket_ready: 14:56:48 ctest asan
   f16_ticket_ready: 15:02:50 shaders: bash tools/syntax_check_macos.sh
   f16_ticket_ready 26b: GREEN at 61366125bb
   ```
   This report is committed afterwards as its own commit (the ready script had already recorded 61366125; no commit was amended).

## Numbers

- The tests assert within the brief's tolerances and do not print them, so exact values are not recorded beyond: `w` (transmitted weight, roughness 0.2, ior 1.5, N.V = 1, ms on) within 1e-4 of 0.9601; lag error-change ghost within 5e-4 of 0.6347, support ghost within 5e-4 of 0.7393 (the brief's probe: 0.634712 / 0.739322, w 0.960055), both above the 0.25 bound; the flat-checker control gives 0.0 / 0.0 and `dynamic_sensitivity` False. All passed with the typed values: none disagreed, no retyping.
- ROIs (asserted exactly): `glass_rois() == {"pane-g": [592, 280, 96, 202]}`, `glass_rois(160, 90) == {"pane-g": [76, 37, 8, 21]}`, with amplitude 6 degrees `[547, 281, 186, 199]`; `glass_rois(32, 18)` raises `ValueError`.
- The fog report (synthetic 160 x 90): 225 eroded pixels per pane, 900 in all, means 1 / 2 / 3 / 4 against 0.5, `fog-8bit.ppm` 43214 bytes, sRGB bytes 137 / 188 / 255: all as typed.
- Camera poses at frames 0, 30, 60 and the 1793 / 259 / 257 / 1792 instance counts: as typed, all passed.
- Runner doctest count literal at the base: `CHECK(withScene == 152)` (`tests/test_transparency_validation.cpp:798`), unchanged (the file is not edited).

## Deviations and notes

- No deviation from items A-H or R1-R20. Files changed against the base (8): the two bench files, `tests/test_glass_clip.cpp`, `tests/f16/26b.cmake`, `tools/f16_clip_check.py`, `tools/test_f16_clip_check.py` (line 72 only), `tools/f16_keys/26b.py`, `tools/test_f16_clip_glass.py` (plus this report).
- Python test shape (the brief fixes names only for some cases): `Key` holds four methods (registry and plan; the module's lists against 25b's, no `--volume-oracle` in `fog_spec(key)["extra"]`; the registry without `26b.py` refuses the key; the module text with its import canary); `Commands` holds an extra method for the builder-never-mutates control; `EndToEnd.invoke` is written in my file because 20b1's `EndToEnd` cannot be imported without re-running its test. `Judge.setUp` builds the small group once.
- 20b1's helpers are imported (`Tmp`, `FakeCapture`, `checker_frame`, `pattern`, `write_clip`, `column_zero_imports`, `last_line_before_main`, `LOG_LINES`, `DECAL_HEADER`, `REGISTRATION`, `SECTION_HEADER`, `W`, `H`, `FRAMES`); `Tmp` is a TestCase without tests.

## Not sure of

- `tools/test_f16_clip_glass.py` `SyntheticLag` takes about 60 s of the 300 s ctest timeout alone (the whole file 68 s alone, 73 s under `-j 4`).
- `tools/f16_keys/26b.py` `ras_thin_fog_report` has never read a real capture; only the synthetic ones of the test.
- The fogged key's line, its count line in the runner doctest and the activation are the orchestrator's (R13); nothing of them is written here.

## Needs the GPU (not checked)

- The glass clip on the device: the converged control's self-test, the candidate against the F13.6 thresholds on `pane-g`, the lag clip and 04's delayed control exceeding the ghost bound (expected error-change about 0.63, R11); per-process time against `--timeout 130`; the routing and pyramid fields of the real reports; the scripted orbit as rendered (the 2 px band covers sub-pixel differences).
- The raster glass with the ClipChecker texture through the lit Transparency pipelines (textures reaching the routed raster rows), the 1793-instance scene's load, the lag switch carrying the glass row.
- After 17 and 17b (activation commit): the fogged report, plain and `--validate`; the F14 oracle on `ras-thin-smooth` under fog; the kind's result on real captures; the `glass-fog` clips. Also the budget (45's row 7), the published F15 raster runs, and the shader syntax check was only the ready script's `syntax_check_macos.sh` (no shader changed).
