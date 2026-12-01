# Brief 26a1 report (runner side of ticket 26, raster transport thin-walled)

Status: written. The ready script is GREEN at 50d10d5ab8 (lint, tidy, builds release and asan, ctest release 153/153, ctest asan 1/1, shaders).

## Steps and commits
- Step 0 (no commit): every check passed.
  - `merge-base --is-ancestor` exit 0 for ab23615a (25b), 53531b4d (26) and e8c67e32 (45); base 2c7676cd.
  - `transparencyRowAt` found once, `shaders/transparency_shading.h:75`; 26-report.md section "Frozen for 26a1 ..." (`:32`) agrees with "Frozen by brief 26" (no option, report field, capture signal or log line added).
  - F4 (ii) not applied: `TRANSPARENCY_PARAM_INDEXED` only in `src/renderer/gpu_types.h`. Record: 26's F4 (i) guard `const float3 bg0 = levels != 0u ? pyramid.read(pixel, 0u).rgb : float3(0.0f);` is present at `shaders/transparency_shading.h:80`.
  - Count line `CHECK(withScene == 132);` at `tests/test_transparency_validation.cpp:795`, last `benchBases.insert` line = 16b's `giRoomScenarios()` loop `:781`; `sed -n '92p;96,97p;102p;116p'` of `tools/test_f16_keys_25b.py` printed item 6's base lines.
  - The overlap-name scan (`ras-thin-overlap|RasterThinOverlap|rasterBack|ras-p1-copy`) found nothing in `src/testbench`, the doctest file, `tools/f16_keys`, `tools/f16_raster_*.py`; over `src tests tools` its only hit is 26's M4 doctest name, `tests/test_raster_transport.cpp:292` (record). `fd` for the four new file names found nothing.
  - `rg -l "load_registry|f16_check\.main" tools` lists 36 files (the brief's list). Every bench anchor was read by name and matched the brief's numbers (kRaster `:55`, `struct Parsed` `:125-138`, `rasterStable`, `rasterPanes`, `bool seenMirror` `:328`, the setup `panes` line `:1261`, header `:68` and `:266`); no drift.
  - Baseline: `phosphor_tests` rebuilt in the slot first, then `-tc="F16 04*,F16 14a1*,F16 15a1*,F16 15b1*,F16 24*,F16 25b*,F16 45*"`: 55 cases, 7074 assertions, all passed.
- Step 1, red: 137c0302 (three doctests R1-R3, count 152, the three bench lines, `tools/test_f16_keys_26.py`, `tests/f16/26a1.cmake`; inert stubs: header field and constants, `tools/f16_keys/26.py` with its 20 key lines and `ACTIVATES = []`, `tools/f16_raster_layers.py` returning zeros; `tools/test_f16_keys_25b.py` unchanged). `--red`: "recorded 2 failing tests at 137c03029e" (`build/f16-ready/red-26a1.json`: `f16_keys_26_python`, `phosphor_tests`).
- Step 2, code: 50d10d5a (item 1 complete, item 2, item 3 with `ACTIVATES` and the four kinds, item 6's five hunks).
- Step 3: the ready script GREEN at 50d10d5ab8, then this report (next commit).

## Red failures (read from `build/f16-ready/ctest-release.log`)
- `phosphor_tests`: 4 failing doctest cases (1823 of 1827 passed), 14 failing assertions. Cases: `F16 04: the bench and the runner registry ...` (three `validScenario(key.scene)` checks for the scenes `ras-thin-overlap`, `ras-thin-overlap/back=1`, `ras-thin-overlap`; the count 152 and `runnerBases == benchBases` already held), `F16 26a1 R1`, `R2`, `R3`. Three messages:
  - `tests/test_transparency_validation.cpp:2020: ERROR: CHECK( TransparencyValidation::validScenario(valid) ) is NOT correct!` (R1)
  - `tests/test_transparency_validation.cpp:2042: ERROR: test case THREW exception: Unknown transparency validation scenario: ras-thin-overlap` (R2)
  - `tests/test_transparency_validation.cpp:2136: ERROR: CHECK( parse(rasBase(scenario), error) ) is NOT correct!` (R3)
- `f16_keys_26_python`: 41 tests, 35 failures and 4 errors. Three messages: `FAIL: test_a_states_owners_and_gates (__main__.Registry...)`; `FAIL: test_e_counts_outside_glass_and_differences ... AssertionError: 0 != 1`; `ERROR: test_f_a_negative_pixel_a_nan_and_a_wrong_routing_fail ... KeyError: 'negative_pixels'`.

## Green counts
- Doctest `-tc="F16 04*,F16 14a1*,F16 15a1*,F16 15b1*,F16 24*,F16 25b*,F16 45*,F16 26a1*"`: 58 cases, 7257 assertions, all passed (55 + the three of 26a1). The R3 launcher texts (`RT sun, local visibility and GI require --rt on`, `RT reflections/AO/probe capture require --rt on`) held on the first run.
- `tools/test_f16_keys_26.py`: 41 tests OK. `test_f16_keys_25b.py`: 23 OK (with item 6's hunks). `test_f16_check.py`: 67 OK.
- `ctest -j 4 -R <step 2 regex>`: 38 of 38 passed (includes `f16_keys_26_python`, `f16_keys_25b_python`, `f16_check_python`, `f16_clip_blend_python`, `f16_keys_16_python`, `f16_particle_light_check_python`).
- Ready: ctest release 153/153, asan 1/1.

## Numbers the tests printed (item 5 (d), computed by `tools/f16_raster_layers.py`, all equal the brief's)
- `quad_map((OVERLAP_COPY,))`: 21 025 pixels, columns 778-922, rows 193-337.
- `overlap_maps`: mask 5 904 (all label 1), columns 778-818, rows 193-336; roi 5 180, columns 780-816, rows 195-334; union 112 465; mask/union within 1e-5 of 0.05250.
- Controls: `quad_map` of `compare.PANES["ras-thin-smooth"]` at z = 0 equals `pane_map` element for element; the ticket's position (-0.45, 1.45, -0.3): 13 225 pixels, all label 0, ratio within 1e-5 of 0.12578.
- Item 5 (e) arithmetic: `x` (0.77, 0.665, 0.575), `ar` (0.025, 0.02, 0.015) within 1e-9; scalar expectation (0.56966, 0.83699, 1.37665) within 1e-9; two-row model (0, 0, -0.812586) and clamped 0; (0.9608 x 3).
- `ras-overlap` synthetic: `overlap.mean` 0, `model_negative_pixels` 5 180, `roi_pixels` 5 180, `pixels` 5 904.
- `m1-roi` synthetic: `region_pixels` 10 000; one channel +1e-3: `mean_abs` within 1e-10 of 1e-3 / 30 000; +0.01 on rows 600-719: `row_mean_abs` within 1e-6 of 0.0025.

## The 20 keys, plan mode (`f16_check.py --out build/26a1-scratch/plan-1 --only <all 20>`, plan-2 for key 9 with `--variant overflow`)
Every capture line is the runner's base command (`--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native --resolution 1280x720 --frames 8 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync --transparency on --capture-linear ... --capture-linear-signal hdr ...`) with these changes (R11 = `--lighting-denoise custom --specular-ms on --lighting-seed 1 --transmission raster`, R11a = the same with `--transmission auto`); `--lighting-denoise` occurs once in every line.

| # | key | state | `--material-scenario` | options changed or added |
|---|---|---|---|---|
| 1 | ras-thin-rough@opaque-apple9 | support | ras-thin-rough | R11, `--force-family apple9`, signal opaque |
| 2 | ras-thin-smooth@opaque-rt | support | ras-thin-smooth | R11, `--rt on --shadows rt --lighting restir --reflections rt` (in place), signal opaque |
| 3 | ras-blended-pane@opaque-rt | support | ras-blended-pane | R11a, `--rt on`, signal opaque |
| 4 | ras-thin-overlap@opaque | support | ras-thin-overlap | R11, signal opaque |
| 5 | ras-thin-overlap/back=1@opaque | support | ras-thin-overlap/back=1 | R11, signal opaque |
| 6 | route-glass@opaque | support | route-glass | R11, signal opaque |
| 7 | route-mixed@m1 | support | route-mixed | R11a |
| 8 | route-glass@m1 | support | route-glass | R11a |
| 9 | ras-thin-rough@overflow | active (RAS-1) | ras-thin-rough | R11; with `--variant overflow` the line ends ` --debug-meshlets 1 --debug-meshlets-corrupt count` (folder `ras-thin-rough@overflow@overflow`; its need `ras-thin-rough@opaque@overflow` ends the same way) |
| 10 | ras-blended-pane@overflow | active (RAS-1) | ras-blended-pane | R11a |
| 11 | ras-thin-rough@apple9 | active (RAS-1) | ras-thin-rough | R11, `--force-family apple9` |
| 12 | ras-thin-smooth@rt | active (RAS-1) | ras-thin-smooth | R11, `--rt on --shadows rt --lighting restir --reflections rt` |
| 13 | ras-blended-pane@rt | active (RAS-1) | ras-blended-pane | R11a, `--rt on` |
| 14 | ras-thin-rough@async | active | ras-thin-rough | R11, `--debug-async-compute` |
| 15 | ras-thin-rough@transients | active | ras-thin-rough | R11, `--debug-graph-transients` |
| 16 | ras-thin-smooth@mirrored | active | ras-thin-smooth/mirror=1 | R11 |
| 17 | ras-thin-overlap | active | ras-thin-overlap | R11 |
| 18 | route-glass@model | active (RAS-1, `gated` False) | route-glass | R11 |
| 19 | route-mixed@m1-roi | active (gate None) | route-mixed | no capture line (`own_capture` False) |
| 20 | ras-thin-smooth/mirror=1@opaque | support | ras-thin-smooth/mirror=1 | R11, signal opaque |

Plan states of 25b's keys: `ras-thin-rough@model: active (ticket 26, gate RAS-1)`; `NOT_EXECUTED: planned 25 keys, 12 of 40 gates pending` (RAS-2 is active; RAS-1 stays pending on 27, 27b, 28).

## Resolutions applied
R1 layout (key module `26.py`, helpers in the new `tools/f16_raster_layers.py`, registration `tests/f16/26a1.cmake`). R2 activation (`ACTIVATES` has the 17 names; item 6's five hunks). R3 `@overflow` keys active, judged only under `--variant overflow` (the kind refuses otherwise; the forcing is not an `extra`). R4 judges per the ticket's matrix (RAS-1 on the variant's own opaque capture; byte identity for `@async` / `@transients` / `@mirrored`). R5 evidence per variant (`hardware.effective_capabilities`, `rt.enabled`, the probe's PASS line, exactly one mirrored instance; no registry field, the variant is the last `@` part). R6 `tint-removed` control on `ras-thin-smooth@rt`. R7 `ras1-variant` delegates to 25b's `ras1_model` (loaded by path) and adds the opaque-identity count outside the glass (void rule for `rt` only). R8 the scalar contingency is written and inert (`OVERFLOW_MODEL = "pyramid"`, `tools/f16_keys/26.py:39`; tested by setting the attribute). R9 the overlap position (1.45, 1.65, -0.3) (the test pins 5 904 pixels, 5.25 %). R10 the declared two-row model from two constant-opaque renders (`layer_terms`). R11 the `/back=1` field. R12 `route-glass@model` on 25b's "not checked" branch, `gated` False. R13 no edit to `tools/f16_keys/24.py`. R14 the M1 judge `route-mixed@m1-roi` with the support keys `@m1`. R15 count 132 -> 152 and the three bench lines. R16 no backend script among the keys (no code needed). R18 the three bench lines. R19 `PANES` / `CHECKERS` not extended. R20 `ras-thin-smooth@mirrored`: 0-byte first, else the RAS-1 fallback against the mirrored run's own opaque capture (key 20), `differing_pixels` always published.

## Deviations (with reasons)
- Test (e), scalar expectation: the opaque image of that case is float64, not float32. The brief's "within 1e-9" for H = (0.8, 1.2, 2.0) cannot hold for float32 0.8 (the product moves by about 8e-9); the typed values and the tolerance are the brief's. The kind itself reads float32 PFMs.
- Test (d) `quad_map` "first quad wins" is an extra case that asserts only relations (second quad never wins, every pixel is -1 or 0), no typed pixel count.
- Extra tests beyond the brief's list (all of item 3's stated behaviour): a missing sibling file names the key to select (one per kind), a variant outside the list raises `ValueError` (`ras1-variant`, `ras-identity`), a blended overflow key has both controls (the routed count of that rig is 2), the plan test of the forced-overflow line and its control without the variant, a second RT-identity probe, an unserved skip in each log, an invalid-run test of the M1 shapes, and `layer_terms` refusing two different masks.
- `ras1_variant` prints nothing of its own: the delegated model prints 25b's `_line`; in scalar mode it prints that same `_line` form. The three other kinds print one line each. Early failures (missing file, wrong run mode, failed evidence) print nothing.
- `ras1_variant` in scalar mode: for a rig outside `compare.PANES` the routing and backdrop checks are "not checked" (the brief only states the `PANES[rig]` case); no such rig is in this brief's keys.
- `ras-identity` (`mirrored`) runs the RAS-1 fallback whenever the bytes differ, whether or not the evidence passed (the brief: "the fallback runs only when not equal"); `pass` still needs the evidence.
- `_missing` requires the own `snapshot` directory and `report.json` for `ras1-variant`, `ras-overlap`; need 1's `engine.pfm` for `mirrored` up front.
- `OVERFLOW_MODEL` carries the brief's comment on the same line (so the orchestrator's one-line flip keeps it).
- No rule broken. No GPU process, no `MTL_*`, no push, no heredoc or redirection, no pipe.

## Not sure of
- `tools/f16_keys/26.py:194-253` (`ras1_variant`): for `apple9` the evidence accepts any value whose lower-case text contains `apple9`, as `tools/f16_check.py:471` does; a report that holds the capability as a list is handled through `str()`.
- `tools/f16_keys/26.py:311-373` (`ras_overlap`): the real `layer_terms` of the front layer reads `ras-thin-smooth@opaque`'s snapshot; the real `main` render of the five-surface rig is the reference tool's (5.25 % dropped, below `SURFACE_LIMIT`); neither is checked on real exports.
- `tools/f16_keys/26.py:375-425` (`m1_roi`): the geometry-only mask of the reference tool on `route-glass`'s snapshot (slab, sphere, pane) is used as the brief states; the tool has never run on that rig.
- The order of the controls: `ras1_model` writes its own `evaluation.json` and `ras1_variant` writes it again with the extra fields (`opaque_outside_glass`, `variant`, `evidence`).

## Frozen for 27a1 (as implemented)
- Registry module `tools/f16_keys/26.py`, owner `26`; kinds `ras1-variant` (`ras1_variant`), `ras-identity` (`ras_identity`), `ras-overlap` (`ras_overlap`), `m1-roi` (`m1_roi`); signature `(context, name, spec, folder)`; the variant is `name.rsplit("@", 1)[-1]`, outside `RAS1_VARIANTS = ("overflow", "apple9", "rt")` / `IDENTITY_VARIANTS = ("async", "transients", "mirrored")` a `ValueError`.
- `ras1-variant` result: 25b's `ras1_model` fields plus `variant`, `evidence` ({} for overflow, else `{"field", "own", "need"}`), `opaque_outside_glass` (`{"differing_pixels", "pixels"}`, or the string `"not checked"` for a rig outside `compare.PANES`, with no void rule). The `rt` void reason contains "not reproducible". Scalar mode adds `model: "scalar"` and the control `pyramid-model`.
- `ras-identity` result: `pass`, `rule` (`"0-byte"` or `"ras1-fallback"`), `equal`, `differing_pixels`, `variant`, `evidence`, `fallback` (without its `controls`) only for `mirrored` with differing bytes, `controls` {}, `reason`. `mirrored` needs `[<rig>@model, <mirrored rig>/mirror=1@opaque]`, threshold `ras1`.
- `OVERFLOW_MODEL = "pyramid"` at `tools/f16_keys/26.py:39`; the F4 (ii) edit is that one line to `"scalar"`.
- Module constants: `R11_EXTRA`, `VARIANT_EXTRA`, `MIRROR_FIELD` (copied from 25b), `RT_EXTRA`, `M1_ROWS = (240, 720)`, `NOT_SERVED`, `PROBES`, `INSTANCE_FLAG_MIRRORED = 8`, `RAS1_VARIANTS`, `IDENTITY_VARIANTS`; helpers `sanitize`, `sibling`, `_tools()` (returns `np, ref, compare, layers`), `_keys_25b()`, `_finish`, `_missing(folder, name, wants)`.
- Keys (names of the table above); support captures `ras-thin-rough@opaque-apple9`, `ras-thin-smooth@opaque-rt`, `ras-blended-pane@opaque-rt`, `ras-thin-overlap@opaque`, `ras-thin-overlap/back=1@opaque`, `route-glass@opaque`, `route-mixed@m1`, `route-glass@m1`, `ras-thin-smooth/mirror=1@opaque`.
- `tools/f16_raster_layers.py`: `OVERLAP_RIG`, `OVERLAP_FRONT`, `OVERLAP_COPY = (1.45, 1.65, 1.0, 1.0, -0.3)`, `CONSTANTS = (1.0, 2.0)`, `LUMINANCE`, `quad_map`, `overlap_maps` (keys `front`, `copy`, `label`, `mask`, `roi`, `union`), `luminance`, `constant_image`, `layer_terms` (`x`, `ar`, `mask`; files `const-0.pfm`, `const-1.pfm`, `k0/`, `k1/` under its `out`), `scalar_expectation`, `two_row_model` (returns `(clamped, unclamped)`), `negative_pixels`, `nonfinite_pixels`, `outside_glass`, `differing_pixels`.
- Bench: rig `ras-thin-overlap` (fields `/back=1`, `/mirror=1`; not in `kRaster` / `rasterScenarios()`), `TransparencyValidation::RasterThinOverlap`, `RasterOverlapX/Y/Z` = 1.45 / 1.65 / -0.3, `TransparencyScenarioSpec::rasterBack`, `Parsed::back`, material `ras-p1-copy` (`kRasterOverlapCopy`), instance counts 389 and 385 (`/back=1`); the three bench lines of the doctest (`ras-thin-overlap`, `route-glass`, `route-mixed`); count 152.

## What needs the GPU (copied from "What you cannot check")
Everything on the device: the 19 own captures (keys 1-18 and 20); the launcher accepting the sets at run time (R3 checks the parser only); the reference tool on real exports of `ras-thin-overlap` (5.25 % dropped below the refusal), `route-glass` (slab and sphere: `route-glass@model` and the M1 mask of `route-mixed@m1-roi`) and the constant-opaque renders; RAS-1 / RAS-2 green on the merged 26 (the gates 26A1-RAS-GREEN and 26A1-OVERFLOW-M1); the controls failing on real captures; the evidence lines and fields at run time; whether two `--rt on` processes render the same opaque image (R7); the 0-ULP identity of `@async`, `@transients`, `@mirrored` (for `@mirrored` the orchestrator expects about 20 differing pixels from the swapped diagonal of the mirrored quad, then R20's RAS-1 fallback decides and the count is ledgered); the two-row overlap model against the engine and the clamp exercised; the M1 0 ULP, its mask fallback and R19's control (probe estimate in R14: about 0.27 against 0.002); whether ICB-executed draws read `TF_TEX_PYRAMID` (26's F4); validation messages (and whether shader validation perturbs RAS-1: memory note, `MTL_SHADER_VALIDATION` corrupts program-scope constant-array reads in fragment functions) and fallback draws.

## Ready output
```
f16_ticket_ready: 13:44:06 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 13:44:08 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 13:44:28 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 13:44:29 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 13:44:33 ctest release
f16_ticket_ready: 13:49:44 ctest asan
f16_ticket_ready: 13:55:57 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 26a1: GREEN at 50d10d5ab8
```
