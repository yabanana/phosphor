# Report 27a1 — raster transport through volumes, runner side

Status: **written** (the ready script is GREEN at 55bf9e8107; nothing was run on the GPU, so nothing is "verified" in the owner's sense).
Slot `/Users/danielsan/Documents/phosphor/.claude/worktrees/f16-slot-C`, branch `f16/27a1`, base `ce524992b9`.

## Commits
| step | sha | subject |
|---|---|---|
| 1 red | a78e4749 | 27a1: red, raster volume rigs and keys (four doctests, python test, inert stubs) |
| 2 code | 39972625 | 27a1: code, raster volume rigs and key module (B1, B2) |
| style | 55bf9e81 | 27a1: style, the space of the KINDS assignment in tools/f16_keys/27.py |
| 3 report | (this file's commit, last) | 27a1: report |

Files changed: `src/testbench/transparency_validation.{h,cpp}`, `tests/test_transparency_validation.cpp`, `tools/f16_keys/27.py` (new), `tools/test_f16_keys_27.py` (new), `tests/f16/27a1.cmake` (new), this report. No other file.

## Step 0 (all matched; no stop)
- `^27: merge` b88b0525, `^26a1: merge` 877bc580, `^17b: merge` e7c84dcd each one commit; `merge-base --is-ancestor ab23615a HEAD` exit 0 (25b); `shaders/fog_lookup.h` present; `tools/f16_check.py:323: def folder_tokens(spec, folder):`; `tools/f16_keys/26.py:426` `"ras-identity": ras_identity`; `src/renderer/raster_transport_math.h:132` `rasterTransportVolumeBoundary(u32 materialFlags)`.
- Doctest anchors by text: twelve `benchBases.insert` lines 774-785 with 25b's `rasterScenarios()` at 780; `799: CHECK(withScene == 169);`; `1452: "ras-volume-slab"}) {`; `sed -n 2166,2168p` = `}`, empty line, 17b's `// --- F16 17b: the fog-pane rigs` comment; `kRasterBudget`, `kRasterOverlapCopy`, `bool back = false;`, `bool seenBack = false;`, `s.rasterBack`, `addRasterGlass(scene, kRasterOverlapCopy, false)`, 14b's `litChecker(bool inverted)` declaration and definition, 25b's and 17b's camera lines (2063 / 2064), `pending:RAS-1:27` (04.py:92), `pending:RAS-3:27` (04.py:96): all found, no line drift.
- `rg 'ras-volume-slab|ras-absorption|rasterVolumeScenarios|budgetThickness'` over `src/testbench` and `tools/f16_keys`: empty. `fd '^27\.py$|test_f16_keys_27|27a1\.cmake'`: empty.
- Registry consumers (`rg -l "load_registry|f16_check\.main" tools`): 36 test files plus `f16_check.py` and the key modules `20b.py`, `26b.py`, `42.py`; every test file's ctest name is in the block's `tests` list (e.g. `f16_check_python`, `f16_reference_python`, `f16_keys_{09b,10,11,12,13b,14a,14b,15a,15b,16,17,18a,18b,25b,26,31a}_python`, `f16_activation_gate_python`, the clip / decal / particle / pyramid / reactive / guide-capture checks). No missing consumer.
- Baseline at the base (after rebuilding `phosphor_tests`): the step-2 filter without `F16 27 R*` = 149 test cases, 15120 assertions, all passed.

## Red (step 1)
`f16_ticket_ready.py 27a1 --repo ... --red`: `recorded 2 failing tests at a78e47496c` (`phosphor_tests`, `f16_keys_27_python`; `build/f16-ready/red-27a1.json`).
- doctest (`build/f16-ready/ctest-release.log`): `test cases: 1883 | 1878 passed | 5 failed`, `assertions: 19308355 | 15 failed`. Failing cases: `F16 04: the bench and the runner registry ... list the same OIT scenes` (`CHECK( runnerBases == benchBases ) is NOT correct!`, `validScenario(key.scene)` false for `ras-volume-slab`, `ras-absorption`, `ras-budget-pane/thickness=0.05`), `F16 27 R1`, `R2`, `R3`, `R4`.
- python: `Ran 35 tests ... FAILED (failures=16, errors=14)`.
- Three messages quoted from the log:
  1. `tests/test_transparency_validation.cpp:2220: FATAL ERROR: REQUIRE( volume.size() == 2 ) is NOT correct!  values: REQUIRE( 0 == 2 )` (R1)
  2. `tests/test_transparency_validation.cpp:2284: ERROR: test case THREW exception: Unknown transparency validation scenario: ras-volume-slab` (R2; R3 and R4 the same with `ras-absorption` / `ras-budget-pane/thickness=0.05`)
  3. `AttributeError: module 'f16_keys_27_under_test' has no attribute 'absorption_map'` (Geometry; the stub kinds fail the `Kinds` cases)
  (The line numbers are those of the red tree.) The red tree had the full `27.py` header, constants, KEYS and ACTIVATES (only the four kinds were stubs), so the registry tests (a), the plan tests (b) and the module-text test (c) already passed in red (5 of 35); the 30 failing python tests are the 2 geometry tests (d) and the 28 kind tests (e).

## Green (step 2 and 3)
- `F16 27 R*`: 4 cases, 690 assertions, passed.
- Step-2 filter (`F16 04*,12*,14a1*,14b1*,15a1*,16b*,17b*,19*,22*,23*,24*,25b*,26a1*,45*,27 R*`): 153 test cases (149 + 4), 15823 assertions, passed; the runner count `CHECK(withScene == 182)` holds.
- `uv run ... tools/test_f16_keys_27.py`: 35 tests OK.
- `ctest -R 'f16_.*_python' -j 4`: 100 % passed out of 56.
- Ready script (full) GREEN at 39972625b7, then again GREEN at 55bf9e8107 (after the style commit): ctest release 100 % of 161, asan 100 % of 1; lint, tidy, builds, shaders, hygiene, scope (only `allow` files; the changed existing test lines are 799 and 1452) and weakening checks passed; 729 s.

## Numbers the tests printed / computed (B4 d; all equal the brief's typed values)
- Absorption front-face map at 1280 x 720: 9025, 8930, 9025, 9025, 8930, 9025 pixels for panes 0-5; pane 0 columns 466-560, rows 376-470; pane 3 rows 249-343; eroded ROI 8281, 8190, 8281, 8281, 8190, 8281 (sum 49504, kept 0.9174 over all panes; pane 0 8281/9025 = 0.91756); `halves_map` puts column 639 in 0 and 640 in 1; `backdrop_misses(roi)` = 0.
- RAS-3 control on a synthetic image (A = C x the typed factors): worst pane mean 0.2619 on pane 0 and 0.2549 on pane 3 (asserted within 1e-3; the closed form by hand gives 0.2619 / 0.2548); a pane-5 scale of 1.02 gives worst mean 0.02.
- Printed lines asserted by the tests: `ras-absorption: roi 49504 kept 0.917...` (the kept fraction is 49504 / 53960 = 0.9174); the `@mirrored` line ends in ` identity False 1` (one pixel differs) and ` identity True 0` (identical captures).
- Doctest rig counts: ras-volume-slab 386 instances (384 + 2), ras-absorption 7 (1 + 6); backdrop sizes 384 and 1.

## Plan-mode lines of the 13 keys (`f16_check.py --out build/27a1-scratch/plan-1 --only ...`, NOT_EXECUTED, 13 keys)
Every line is the runner's base command (`--scene procedural --bench 2 --material-scenario <scene> --render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise custom --post --upscaler native --resolution 1280x720 --frames 8 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync --transparency on --specular-ms on --lighting-seed 1 --transmission raster --capture-linear <dir>/engine.pfm --capture-linear-frame 7 --capture-linear-signal <signal> --export-reference <dir>/snapshot --export-reference-frame 7 --report <dir>/report.json`, `--lighting-denoise custom` exactly once) with:
| # | key | state (gate) | `--material-scenario` | signal | other options on the line |
|---|---|---|---|---|---|
| 1 | ras-volume-slab@opaque | support | ras-volume-slab | opaque | |
| 2 | ras-volume-slab@model | active (RAS-1) | ras-volume-slab | hdr | |
| 3 | ras-volume-slab@rt-opaque | support | ras-volume-slab | opaque | `--rt on --shadows rt --lighting restir --reflections rt` (replace the off values) |
| 4 | ras-volume-slab@rt | active (RAS-1) | ras-volume-slab | hdr | the same four RT options |
| 5 | ras-volume-slab/mirror=1@opaque | support | ras-volume-slab/mirror=1 | opaque | folder `ras-volume-slab_mirror_1@opaque` |
| 6 | ras-volume-slab@mirrored | active (gate None) | ras-volume-slab/mirror=1 | hdr | |
| 7 | ras-volume-slab/double-sided=1 | active (gate None) | ras-volume-slab/double-sided=1 | hdr | folder `ras-volume-slab_double-sided_1` |
| 8 | ras-volume-slab@async | active (None) | ras-volume-slab | hdr | `--debug-async-compute` |
| 9 | ras-volume-slab@transients | active (None) | ras-volume-slab | hdr | `--debug-graph-transients` |
| 10 | ras-volume-slab@fog | active (None, report-only) | ras-volume-slab | hdr | `--atmosphere on --atmo-freeze-clock --start-hour 12 --fog on --clouds off --fog-homogeneous --debug-lighting 1 --volume-oracle <out>/ras-volume-slab@fog/oracle` (one `--volume-oracle`, last option before `--capture-linear`) |
| 11 | ras-absorption/clear=1 | support | ras-absorption/clear=1 | hdr | folder `ras-absorption_clear_1` |
| 12 | ras-absorption | active (RAS-3) | ras-absorption | hdr | |
| 13 | ras-budget-pane/thickness=0.05@load-raster | support | ras-budget-pane/thickness=0.05 | hdr | `--resolution 1920x1080` |
`--variant overflow --only ras-volume-slab@model` (plan test): the need is listed as `ras-volume-slab@opaque`, its folder `.../ras-volume-slab@opaque@overflow`, both lines end with `--debug-meshlets 1 --debug-meshlets-corrupt count`.

## Deviations and additions (reasons)
1. Added to the brief's cases, all consistent with its text: R1 also refuses `ras-volume-slab/mirror=1/mirror=1` ("each at most once"), checks `spec().raster.empty()` for the volume rigs (they must not take the thin raster branch of `setup` / `getDefaultCamera`) and compares the names with `rasterScenarios()`, `fogScenarios()` and `cullScenarios()` as well as the lit lists; R2 also pins four checker cells (25b's table), the slab world matrices for the `/double-sided=1` and `/mirror=1` rigs, and the "only the mirrored slab's slot carries INSTANCE_FLAG_MIRRORED" rule on all three rigs; R3 checks both `/clear=1` and plain; R4 as listed.
2. Python test extras beyond (a)-(e): a plan test of the overflow need suffix, void ROI, missing-capture and invalid-run (`KeyError` of a rig outside `VOLUME_RIGS`, shape mismatch) cases for the kinds, `@mirrored` with a mirrored instance in the unmirrored capture, identical mirrored captures (`identity.equal` True), `ras_double_sided` picking the volume materials by feature bits (a leading checker material, a double-sided non-volume material, one volume material instead of two), the fog kind with a negative pixel, and the per-pane ratio / typed factor of RAS-3.
3. `tools/f16_keys/27.py` exposes two helpers the brief describes without naming: `absorption_map(np, compare, width, height)` (the analytic front-face map `pmap`) and `halves_map(np, width, height)`; B4 (d) calls them. Further module-level names: `CONTROL_SCALES = {"attenuation-distance-doubled": 2.0}`, `MATERIAL_FLAG_DOUBLE_SIDED = 1`, `VOLUME_BITS = 96`; helpers `_missing`, `_volume_flags`, `_differing`, `_factors`, `_line(name, m, dropped, misses, suffix)`.
4. `ras_double_sided` evidence is exact: the own snapshot's volume materials (feature_bits & 96 == 96, index order) must have double-sided flags `[True, False]` and need 0's `[False, False]`; any other count fails the evidence.
5. The existing comment above `addRasterGlass` was extended (brief: "its comment says so") and its pane-loop call changed (prescribed); 26a1's call is untouched.
6. I did not assert in the Python test that the RAS-3 gate is "active" (only `ras-absorption` in, `pending:RAS-3:27` out): another ticket may add a RAS-3 row.
7. The Edit tool dropped the trailing space of my `KINDS = ` replacement, leaving `KINDS ={...}` in the first green commit; fixed in the style commit 55bf9e81 and the ready script rerun (both runs GREEN).
8. The red commit already held the final header changes (constants, spec fields, declaration) and the final `27.py` header; only `rasterVolumeScenarios()` (returned `{}`) and the four kinds were inert.

## Not sure of
- `tools/f16_keys/27.py:201-269` (`ras1_volume`): no check that `--variant overflow` / `--family apple9` / `rt` took effect (RB4: the runner checks `fallbackDraws`; 26's `ras1-variant` has evidence logic, this kind has none, as the brief states).
- `tools/f16_keys/27.py:315-378` (`ras3_absorption`): the error uses `relative_error`'s ROI-wide floor (0.05 x the ROI mean of the closed-form luminance, decision 12's common rule); the synthetic test image (a 0.6-1.4 ramp) never reaches the floor, a real image with dark pixels was not tried.
- `src/testbench/transparency_validation.cpp:1572` (volume branch of `setup`): not run through the engine; the slab x for ras-absorption is `(column - 1) * AbsorptionX` (exactly -0.8, 0, 0.8 in float; R3's exact `instanceAt` position compare passes).
- `tools/f16_keys/27.py:201` `@mirrored` ROI/routing use the own capture's report; the mirrored run's snapshot export of the cube instances is untested on the device.

## Frozen for 27b1 / 28a1 / 29 / 46
Bench (`src/testbench/transparency_validation.{h,cpp}`):
- `static std::span<const std::string_view> TransparencyValidation::rasterVolumeScenarios()` (h:171, cpp:944) = {`ras-volume-slab`, `ras-absorption`}; file-local `kRasterVolume` (cpp:88), `rasterVolumeStable(base)` (cpp:214), `kAbsorptionColour` {{0.5, 0.75, 1.0}, {1.0, 0.65, 0.4}} and `kAbsorptionDistance` {0.05, 0.1, 0.3} (cpp:91-92), `Parsed::{volumeDoubleSided, absorptionClear, budgetThickness}` (cpp:154), `parse` volume branch (cpp:424: fields `/double-sided=1`, `/mirror=1` on ras-volume-slab; `/clear=1` on ras-absorption; each at most once, any order) and `thickness=0.05` on ras-budget-pane (cpp:411, refused with `/bg=1`), `stableBase` clause (cpp:601), `spec` blocks (cpp:1034 and :1037), `setup` volume branch (cpp:1572), camera line (cpp:2206: (0, 1, 4) -> (0, 1, 0), distance 4, not orbit).
- `TransparencyScenarioSpec::rasterVolume` (string_view), `volumeDoubleSided`, `absorptionClear`, `budgetThickness` (float, 0.05 or 0) (h:85-88). `spec()` of a volume rig: `base == rasterVolume == rig name`, `raster` empty, `mirror` for `/mirror=1`, `environment` 0.5 (ras-volume-slab) / 0.0 (ras-absorption).
- Constants (h:324-330): `RasterVolumeSlab`, `RasterAbsorption`, `RasterBudgetThickness = 0.05f`, `VolumeCubeHalfExtent = 0.5f`, `VolumeThicknessFactor = 1.0f`, `VolumeSlabX = 0.75f`, `VolumeSlabY = 1.0f`, `VolumeSlabDepth = 0.2f`, `VolumeSlabYaw0 = 25.0f`, `VolumeSlabYaw1 = -35.0f`, `VolumeSlabIor0 = 1.5f`, `VolumeSlabIor1 = 1.33f`, `VolumeSlabRoughness1 = 0.3f`, `AbsorptionSide = 0.6f`, `AbsorptionDepth = 0.1f`, `AbsorptionX = 0.8f`, `AbsorptionY0 = 0.6f`, `AbsorptionY1 = 1.4f`, `AbsorptionBackdropWidth = 10.0f`, `AbsorptionBackdropHeight = 8.0f`, `AbsorptionRadiance = 1.0f`, `AbsorptionIor = 1.5f`.
- `addVolumeGlass(GpuScene&, const std::string& name, float ior, float roughness, bool doubleSided, const std::array<float, 3>& attenuationColour, float attenuationDistance)` (cpp:810): base (1,1,1,1), metallic 0, lit, Opaque, transmission 1, specular ior, `VolumeBlock{VolumeThicknessFactor, colour, distance}`. `addRasterGlass(scene, pane, untinted, float thickness = 0.0f)`: a volume block only when thickness > 0.
- `setup` volume branch: the cube of `generateCube(VolumeCubeHalfExtent)` uploaded once, local lambda `cubeInstance(position, rotation, scale, material)` (static, visible, casts shadows, appends nothing itself); ras-volume-slab: 25b's narrow checker (materials `ras-checker-bright` / `ras-checker-dim`, 16 x 24 cells, row outer, into `backdrop_`: 384), then `ras-slab-0` (at (-0.75, 1, 0), yaw 25, scale (+/-1, 1, 0.2), `/mirror=1` = -1 in the local X, `/double-sided=1` = its description double-sided) and `ras-slab-1` (at (0.75, 1, 0), yaw -35, scale (1, 1, 0.2), roughness 0.3, ior 1.33) into `lit_`: 386 instances; ras-absorption: material `ras-absorption-backdrop` (emissive 1.0) on one quad at (0, 1, -3) scale (10, 8, 1) in `backdrop_`, then `ras-abs-0` ... `ras-abs-5` (k = 3 r + c, centres x in {-0.8, 0, 0.8}, y in {0.6, 1.4}, scale (0.6, 0.6, 0.1), identity rotation, colour (0.5, 0.75, 1.0) lower / (1.0, 0.65, 0.4) upper row, distance 0.05 / 0.1 / 0.3 by column or +inf with `/clear=1`) into `lit_`: 7 instances.
- `ras-budget-pane/thickness=0.05`: the glass `ras-budget-glass` carries `VolumeBlock{0.05}`.
Keys (`tools/f16_keys/27.py`, owner `27`, module "27"):
- Support: `ras-volume-slab@opaque`, `ras-volume-slab@rt-opaque`, `ras-volume-slab/mirror=1@opaque`, `ras-absorption/clear=1`, `ras-budget-pane/thickness=0.05@load-raster`. Active: `ras-volume-slab@model` (RAS-1 / ras1, controls `lod-zero`, `no-offset`, needs `@opaque`), `ras-volume-slab@rt` (RAS-1, needs `@rt-opaque`), `ras-volume-slab@mirrored` (gate None, threshold ras1, needs [`ras-volume-slab/mirror=1@opaque`, `ras-volume-slab@model`], scene `ras-volume-slab/mirror=1`), `ras-volume-slab/double-sided=1` (kind `ras-double-sided`, needs [`ras-volume-slab@model`]), `ras-volume-slab@async` / `@transients` (26's `ras-identity`, needs `@model`), `ras-volume-slab@fog` (kind `ras-fog-report`, gated False, `folder_extra` `["--volume-oracle", "oracle"]`, needs `@model`), `ras-absorption` (RAS-3 / ras3, control `attenuation-distance-doubled`, needs `ras-absorption/clear=1`). ACTIVATES = `pending:RAS-1:27`, `pending:RAS-3:27` and the eight active keys. `@overflow` / `@apple9` are run modes (`--variant overflow`, `--family apple9`), not keys.
- Module constants: `R11_EXTRA`, `VARIANT_EXTRA`, `FOG_EXTRA`, `MIRROR_FIELD` (= 25b's), `RT_EXTRA`, `INSTANCE_FLAG_MIRRORED = 8`, `VOLUME_RIGS = {"ras-volume-slab": 2, "ras-absorption": 6}`, `ABSORPTION_PANES`, `ABSORPTION_HALF = 0.3`, `ABSORPTION_FRONT_Z = 0.05`, `ABSORPTION_COLOURS`, `ABSORPTION_DISTANCES`, `ABSORPTION_PATH = 0.1`, `CONTROL_SCALES`; no oracle constant (27b extends `VOLUME_RIGS` for its rigs or registers its own kind).
- Kinds (signature `(context, name, spec, folder)`, results also written to `<folder>/evaluation.json`; any failure after the argument checks is `RuntimeError("<kind>: invalid run: ...")`):
  - `ras1-volume`: 25b's `ras1_model` fields (`pass`, `mask_pixels`, `band_pixels`, `roi_pixels`, `kept_fraction`, `void`, `floor`, `mean`, `p95`, `p99`, `max`, `dropped_pixels`, `unrefracted_pixels`), `backdrop_misses`, `raster_transport_instances`, `routing` ("ok" / "mismatch"), `per_slab` (2 entries of `per_pane`, split at column `W // 2`), `controls` {name: {`fails_gate`, `mean`, `p99`}}, `reason` when not passed. `@mirrored` (name ends in `@mirrored`) adds `evidence` {`mirrored_instances`, `unmirrored_capture_mirrored_instances`, `ok`} (required by `pass`) and `identity` {`of`, `gated` False, `equal`, `differing_pixels`, `note`} (reported only).
  - `ras-double-sided`: `pass`, `equal`, `differing_pixels`, `max_abs`, `of`, `evidence` {`own_volume_materials_double_sided`, `need_volume_materials_double_sided`, `ok`}, `controls` {}, `reason`.
  - `ras3-absorption`: `pass`, `void`, `kept_fraction`, `roi_pixels`, `mask_pixels`, `worst`, `gate`, `raster_transport_instances`, `routing`, `per_pane` (6 x `pane`, `pixels`, `mean`, `p95`, `p99`, `max`, `ratio`, `factor`), `controls["attenuation-distance-doubled"]` {`fails_gate`, `worst`, `per_pane` [{`pane`, `pixels`, `mean`}]}, `reason`.
  - `ras-fog-report`: `pass`, `report_only` True, `finite`, `non_negative`, `nonfinite_pixels`, `negative_pixels`, `roi` ("not available" or {`pixels`}), `per_half` [{`half`, `pixels`, `fog` {`mean`, `p99`}, `model` {`mean`, `p99`}}] when the ROI exists, `controls` {}, `reason`.
- Helpers `absorption_map(np, compare, width, height)`, `halves_map(np, width, height)`, `sibling`, `sanitize`.

## What needs the GPU (not checked)
Everything on the device: the 13 captures, the launcher accepting the sets at run time (R4 checks the parser), the snapshot export of the cube instances and their `feature_bits` / `flags`, the reference tool on real exports, RAS-1 / RAS-3 values and their controls, the three identity keys (`@async`, `@transients`, `double-sided=1`), routing counts (2 and 6), `@mirrored` RAS-1 and the reported `identity`, the `@fog` publication and its oracle lines, validation messages and fallback draws, the cost check of `ras-budget-pane/thickness=0.05`, and the pre-27 control-binary red proof.

## Rule breaches
None known. No GPU process, no `MTL_*`, no push / fetch / pull / `gh`, no `cd`, no heredoc, redirection or pipe, no `cp` / `mv` / `rm`, no `sed -i`, no amend, no inline interpreter code, no subagent, no Artifact tool; the brief's gate commands were not run; no tool call while a background command ran (the output files were read after completion). Commands used: `f16_build.sh f16-writer --target phosphor_tests`, the doctest binary with filters, `ctest -R 'f16_.*_python' -j 4`, the uv line for `test_f16_keys_27.py`, `f16_check.py` plan mode (`build/27a1-scratch/plan-1`), the ready script (`--red`, then twice complete), and read-only `rg` / `fd` / `jq` / `cat` / `ls` / `sed -n` / `git status|log|add|commit`.

## Ready-script output
```
f16_ticket_ready: 01:49:31 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 01:49:33 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 01:50:11 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 01:50:11 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 01:50:11 ctest release
f16_ticket_ready: 01:55:24 ctest asan
f16_ticket_ready: 02:00:56 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 27a1: GREEN at 55bf9e8107
```
(The first complete run, before the style commit: `f16_ticket_ready 27a1: GREEN at 39972625b7`. The `--red` run: `f16_ticket_ready --red: recorded 2 failing tests at a78e47496c`.)
