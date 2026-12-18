# Report of brief 17b (runner side of ticket 17) - written, ready script GREEN (Amendment A1 applied)

Status: `written`, ready script GREEN at `0bfe74cbb2`. Slot `/Users/danielsan/Documents/phosphor/.claude/worktrees/f16-slot-A`, branch `f16/17b`, base `ca69418e`.
History: at step 3 the writer stopped on one typed number: brief B6 (g) typed "every mean below 1e-12" for synthetic captures built by `fog2_reference`, and the
measured mean on pane A was 1.1433e-08 (float32 PFM rounding); it committed `17b: WIP (blocked)` and reported. The orchestrator answered with Amendment A1
(phase-f16 `b5ae7bd2`, brief section "### Amendment A1", B6 (g) line 406): the bound of that one assertion becomes **1e-6**; nothing else changes (B6 (d) keeps its float64
in-memory export and its 1e-9 / 1e-12). The bound was changed in `tools/test_f16_keys_17.py` only, the test line of step 3 passed 7 of 7 (pane B and the doubled-extinction control
included), and the ready script is GREEN.

## Commits

| step | commit | content |
|---|---|---|
| 1 red | `56140d55c4` | B5 doctests R1-R3 + the runner doctest's two lines (bench set, `CHECK(withScene == 168)`), `tools/test_f16_keys_17.py`, `tests/f16/17b.cmake`, `tools/f16_keys/17.py` (KEYS, ACTIVATES, stub kinds), `tools/f16_reference.py` names as `NotImplementedError` stubs, `fogScenarios()` as an empty span (`// F16 ticket 17 (red stub)`) |
| 2 bench | `f949a1f3` | B1: the four rigs (C-a ... C-g, spec fields, `Fog*` constants, setup block, camera) |
| 3 runner | `c1a8014b` | B2 (closed forms + `fog` subcommand), B3 (`folder_extra`), B4 (kinds); message `17b: WIP (blocked) ...` (the stop at B6 (g)) |
| 3 amendment | `0bfe74cb` | `17b: B6 (g) fog2 self-test bound 1e-6 (Amendment A1)`: the one assertion of `tools/test_f16_keys_17.py` (no amend, no other change) |
| report | `2bbebe71`, then this update | the blocked report, then this report with the amendment and the green ready output |
| 4 | `0bfe74cbb2` | the code tip the ready script checked: GREEN |

## Step 0 records (all anchors matched by text; no stop)

- 17 merged: `git merge-base --is-ancestor c5a5b6f1 HEAD` exit 0; `fd` printed `shaders/fog_lookup.h` and `src/renderer/fog_export_files.h`.
- `fog_export_files.h`: `:31` schema, `:34` params, `:44` `j["schema"]`, `:63` `writeFogExport`, `:77` params ofstream (the five lines); `fogExportFrame` `:37-39`
  and `fogExportParams` `:42-60` read: as "Engine facts". `launch_options_f16.cpp:105`, `:237` (`fog-opaque-depth`); `launch_options.cpp:682`, `:728`
  (`--volume-oracle`), `:767`; `volume_diagnostics.cpp:142` (`frame-` file name). `fog_lookup.h` helpers (`fogSlice` `:21` ... `fogLookup` `:35-44`,
  `fogOpaqueRow` `:53`) read: the same text as "Engine facts".
- Bench anchors: header `:64` (`clipGlass`), `:125` (`rasterScenarios();`), `:341` (`PaneRoom`), `:375` (26b comment), `:381` (`ClipGlassWallColumns`);
  `.cpp` `:89`, `:137`, `:208`, `:277`, `:496`, `:780`, `:836`, `:1230`, `:1802`: all at the brief's lines. No `cullScenarios|kCull|rasterVolumeScenarios|kRasterVolume`
  hit (19 and 27a1 are not in the base); no rig extends the pane-room run beyond 20b's clip-blend-orbit and 26b's clip-glass-orbit.
- Doctest: `withScene == 152` at `:798`, last `benchBases.insert` `:784` (`RouteMixed`). Runner: `OPTIONAL_FIELDS` `:66`, `tokens = [*spec.get("extra", []), *extras]` `:328`.
  04.py `:86-88`. Nothing of mine existed (`17.py`, `fogScenarios|kFogPane|fogStable|FogGroundSide`, `folder_extra` in `f16_check.py`, the four reference functions).
- RB2: `src/renderer/volume_math.h:21-27` returns `(1 - exp(-tau)) / sigma` for `tau >= 0.1` and `distance * (1 + tau (-1/2 + tau (1/6 + tau (-1/24 + tau/120))))` below:
  the exact integral (series truncated after `tau^4`); `fog_prefix` uses the exact form. Not a stop.
- Baseline before my edits: `-tc="F16 04*,16b*,20a*,20b*,25b*,26a1*,26b*,45*"`: 60 cases, 5908 assertions, all passed.
- The slot's copy `.scratch/f16/briefs/17b.md` is an older unsubstituted draft (`__BASE10__`, `__SLOT__`); I read the substituted brief of `phase-f16/.scratch/f16/briefs/17b.md`
  (read-only). The ready script reads the brief from `phase/f16`.

## Red (`--red` at `56140d55c4`, recorded in `build/f16-ready/red-17b.json`)

36 failing tests recorded: `phosphor_tests`, `f16_keys_17_python` and 34 other Python tests (`f16_check_python`, `f16_keys_09b ... 31a`, `f16_reference_python`, the decal / particle /
clip / guide checks ...). The 34 are a consequence of the stub `17.py` (its keys carry `folder_extra`, which `f16_check.py` does not know until step 3), so every
test that calls `load_registry()` raises `RegistryError`; all are green again at step 3 (below). Three failure messages of `phosphor_tests`:

1. `F16 17b R1 ... FATAL ERROR: REQUIRE( fog.size() == 4 ) is NOT correct! values: REQUIRE( 0 == 4 )`
2. `F16 17b R2 ... test case THREW exception: Unknown transparency validation scenario: fog-pane`
3. `F16 17b R3 ... CHECK( parse(args, error) ) is NOT correct! logged: error := --material-scenario: unknown scenario`

(also the runner doctest: `CHECK( validScenario(key.scene) ) is NOT correct` for each fog key and `CHECK( runnerBases == benchBases )`; `withScene == 168` held with the stub keys.)
`f16_keys_17_python`: `f16_check.RegistryError: key 'fog-pane@fog' of 17: unknown field(s) ['folder_extra']` and `NotImplementedError: F16 ticket 17 (red stub)`.

## Green counts

- Step 2: `-tc="F16 17b *,F16 04*,F16 16b*,F16 20a*,F16 20b*,F16 25b*,F16 26a1*,F16 26b*,F16 45*"`: 63 cases (60 + R1-R3), 6260 assertions, 0 failed. This includes the runner doctest with
  `withScene == 168`, `runnerBases == benchBases`, and R3's four launcher refusals with the brief's messages.
- Step 3 before the amendment (at `c1a8014b`): `test_f16_keys_17.py` 44 tests, 43 passed, 1 failed (B6 (g) at 1e-12); `ctest -R` of the eight Python tests 7 of 8.
- Step 3 after Amendment A1 (at `0bfe74cb`): `ctest --test-dir .../build/f16-writer -R 'f16_keys_17_python|f16_check_python|f16_keys_15b_python|f16_keys_15a_python|f16_keys_26_python|f16_clip_glass_python|f16_reference_python'`:
  100 % passed, 7 of 7 (`f16_keys_17_python` 44 tests, pane A and pane B below 1e-6 and the doubled-extinction control above the 0.05 gate on pane B).
- Ready script GREEN, final run at `0bfe74cbb2`:
  ```
  f16_ticket_ready: 23:42:54 lint: bash tools/f16_trap_lint.sh --base
  f16_ticket_ready: 23:42:55 tidy: bash tools/f16_tidy_diff.sh --base
  f16_ticket_ready: 23:43:14 build: bash tools/f16_build.sh f16-writer
  f16_ticket_ready: 23:43:14 build: bash tools/f16_build.sh f16-writer-asan
  f16_ticket_ready: 23:43:14 ctest release
  f16_ticket_ready: 23:48:14 ctest asan
  f16_ticket_ready: 23:53:48 shaders: bash tools/syntax_check_macos.sh
  f16_ticket_ready 17b: GREEN at 0bfe74cbb2
  ```
  Earlier ready run (before the amendment, at `c1a8014b`): lint, tidy and both builds green, `RED at ctest (test-failure): failing tests: ['f16_keys_17_python']` (B6 (g) only).

## B6 (g) and Amendment A1 (resolved)

- Brief B6 (g) as first typed: "`fog2` over synthetic captures built by `fog2_reference` with sigma 0.01 and J (0.02, 0.02, 0.02) ... passes (every mean below 1e-12)".
- Measured before the amendment: `result["panes"]["A"]["mean"] = 1.1433463524056567e-08` (the loop stopped at pane A).
- Cause: the test writes the captures as float32 PFMs (`test_f16_reference.write_pfm_bytes`; `read_pfm` returns float32) while the reference is float64 (B2): the relative rounding of a float32 value is up
  to 2^-24 = 6e-8 per channel, so a mean below 1e-12 cannot hold for any implementation of the brief's text.
- Amendment A1 (orchestrator, phase-f16 `b5ae7bd2`): the bound is 1e-6 in that one assertion; applied at `tools/test_f16_keys_17.py:697` with its comment (commit `0bfe74cb`). Pane B and the doubled-extinction control
  (pane B mean above 0.05) pass in the same test. No other line of the test or of the implementation changed for it.

## Per item

B1 (bench, `src/testbench/transparency_validation.{h,cpp}`): C-a ... C-g and the header members / constants exactly at the brief's anchors (the `kFogPane` table right after `kFeatureColour`, the `Parsed::fogOpaque`
member after `costEnv0`, `fogStable` after `costPaneRects`, the parse branch after the clip-glass-orbit branch, the `stableBase` clause after the `ClipGlassOrbit` clause, `fogScenarios()` after `rasterScenarios()`
in the header and the source, the `spec` block after the `clipGlass` block, the `setup` block between the pane-room block and `pyramidChecker`, the camera line after 20a's). Instance order: ground, wall (not
`fog-pane-400`), parked quad, then the panes; materials are created into named locals before their instances. Environment 0.
B2 (`tools/f16_reference.py`, between `# ticket 17 (brief 17b)` and `# end ticket 17 (brief 17b)`; subparser lines and the first statement of `main`'s `try:` each marked): all binding names, plus the helpers below.
B3 (`tools/f16_check.py`): `OPTIONAL_FIELDS` `:68`, `validate_key` `:164-172`, `folder_tokens` `:323`, `tokens` `:344`, docstring sentence `:22-23`.
B4 (`tools/f16_keys/17.py`): sixteen key lines, constants, kinds; the key lines spell their tokens out.
B5: R1, R2, R3 and the two runner-doctest lines (the bench line after `:784`; the count line `:798` -> 168 with the comment extended, the one `allow_test_change` entry).
B6: `tests/f16/17b.cmake` (as 15a1's) and `tools/test_f16_keys_17.py` with cases (a)-(h) plus extras (below).

## Deviations from the brief (with reasons)

1. B6 (d) inside-slice closed form: with a synthetic export whose records integrate from the camera, `T = exp(-sigma d / viewCos)` (the brief's `s = d / viewCos`) holds from the second slice on; the FIRST slice
   starts at `near` (`fogPrefix`: L = 0, T = 1 until `near`, `ds = (d - near) / viewCos` for z = 0), so the test uses depths in slices 1..7 for the brief's form and a separate test (`test_d_prefix_in_the_first_slice_starts_at_near`)
   with `s = (d - near) / viewCos` for slice 0. My first draft used depth 0.15 m (slice 0) in the brief's form and failed on exactly this; the implementation follows the shader and decision 05.
2. Oracle missing / unreadable (B4, B6 (g)): a missing `<pane>/oracle/frame-000127-view-0.json` is a RuntimeError (invalid run) naming the file and the key to select, as (g) says "invalid run"; a missing capture PFM or a missing
   `fog/params.json` of a need with `folder_extra` is a failing result `{"pass": False, "reason": "missing <file>: select <key>"}` (15b's pattern, B6 (f) "a missing capture names the key to select").
3. Extra functions in `f16_reference.py` (additions only): `fog_rays_at` (rays through continuous pixel coordinates), `fog_pane_hit`, `fog_camera_params` (the analytic camera for `fog-pane-400` without an export, RB5),
   `fog_command`, `_fog_matrix`, `_fog_check_size`, constants `FOG_CAMERA_POSITION`, `FOG_CAMERA_TARGET`, `FOG_FOV_Y_DEGREES`, `FOG_EXPORT_SCHEMA`, `FOG_INTEGRATED_STRIDE`, `FOG_CELL_STRIDE`.
4. Extra Python test cases beyond (a)-(h): the frozen option sets, plan mode of `fog-pane@fog2` and `fog-pane-csm`, the error metrics (p99 / mean / void with typed numbers), the `fog-ap-report` kind (typed shifts 0.02 / 0.04
   giving 0.01 / 0.02 and the relative values over 0.41312), the `fog` command line, frame-126 exports, a missing export, a pane fogged at the opaque depth. Extra doctest refusals: `fog-pane-400/` (empty rest).
5. `folder_extra` validation also refuses an empty value token (not in the brief's list; a path must be non-empty).
6. `fog_black_validation` returns `{"p99", "limit", "void", "ok"}` (`ok` exactly as B2: every p99 <= gates.fog1.p99 / 3; `limit` and `void` added for the result file).
7. In the red state the stub `17.py` breaks the registry for every other Python test (see Red); that is the TDD state, not a deviation of the final tree.

## Frozen for 35b1 / 26b activation / 27a1

`tools/f16_reference.py` (float64; `export` = the dict `read_fog_export` returns):
- `read_fog_export(directory)` -> `{"params": parsed params.json, "integrated": (gridZ, gridY, gridX, 4), "source": (gridZ, gridY, gridX, 3), "extinction": (gridZ, gridY, gridX)}`; ValueError for a wrong schema
  (`phos.f16-fog-export.v1`), `integratedStride` != 16, `cellStride` != 48 or a file size != count x 16 / x 48; the exported frame (`params["frame"]`) is the caller's check.
- `fog_lookup(export, px, py, view_depth)` -> `(L (..., 3), T (...))`: `px`, `py` render pixels (floats allowed, centre = i + 0.5 convention inside), `view_depth` broadcast; the caller clamps the depth to `farDistance`.
  `fog_prefix(export, cx, cy, view_depth)` the same for one froxel column (integer arrays); the first slice starts at `near`.
- `fog_pixel_rays(params, width=None, height=None)` (H, W, 3); `fog_rays_at(params, x, y, width=None, height=None)` (continuous pixel coordinates); `fog_view_cos(params, rays)`.
- `fog_pane_masks(params, panes=FOG_PANES, width=None, height=None)` -> `{name: (mask, roi, t)}`; `fog_pane_hit(params, rays, pane)`; `fog_camera_params(width, height, position=..., target=..., fov_y_degrees=60.0, near=0.1)` (a params dict with
  `outputWidth`, `outputHeight`, `view`, `inverseViewProjection`, `cameraPosition`).
- `fog1_reference(background, export, panes, colour=FOG_PANE_COLOUR, alpha=FOG_PANE_ALPHA)` (`panes` = the masks dict), `fog2_reference(background, params, oracle, panes, colour=..., alpha=..., extinction_scale=1.0)`,
  `fog_pane_error(candidate, reference, masks, thresholds)` -> `{"panes": {name: {mask_pixels, roi_pixels, kept_fraction, void, floor, p99, mean}}, "void", "max_p99", "max_mean"}`,
  `fog_black_validation(black_capture, black_export, black_masks, thresholds)` -> `{"p99", "limit", "void", "ok"}`.
- Constants: `FOG_PANES = (("A", (-7.0, 3.5, -20.0), (5.0, 3.0)), ("B", (22.0, 8.0, -60.0), (12.0, 7.0)))`, `FOG_PANE_400 = (("far", (0.0, 30.0, -400.0), (60.0, 30.0)),)`, `FOG_PANE_COLOUR = (0.9, 0.3, 0.1)`, `FOG_PANE_ALPHA = 0.5`.
- CLI: `f16_reference.py fog --candidate PFM --background PFM --export DIR [--black PFM --black-export DIR] [--model export|homogeneous --oracle JSON] [--extinction-scale X] [--rig fog-pane|fog-pane-400] [--out DIR]`
  prints `{"rig", "model", "error", ["validation"]}` as JSON, writes `fog.json` to `--out`; exit 0, 2 for a usage error (`--black` without `--black-export`, `homogeneous` without `--oracle`, `--oracle` / `--extinction-scale` with the export model).

`folder_extra` (`tools/f16_check.py`): optional key field, a list of strings that starts with an option (`--...`); every other token is a VALUE token and must be a non-empty relative path, not starting with `/`, with no `..` component
(else `RegistryError`); `capture_command` turns each value `v` into `str(folder / v)` and merges the group like `extra` after `extra` and the command-line extras (`folder_tokens(spec, folder)`, defined before `capture_command`), so
the folder options are the last ones before `--capture-linear`. Consumers: 26b's `ras-thin-smooth@fog` `["--volume-oracle", "oracle"]`, 27a1's key 10, 35b1's `["--volume-oracle", "oracle", "--export-fog", "fog"]` (the
`oracle` directory holds `frame-000127-view-0.json`).

`tools/f16_keys/17.py`: keys `fog-pane@fog`, `fog-pane-bg@fog`, `fog-pane-black@fog`, `fog-pane@fog@fog-opaque-depth` (support, scenes `fog-pane`, `fog-pane-bg`, `fog-pane-black`, `fog-pane`; `extra` FOG_EXTRA, `folder_extra` FOG_FOLDER);
`fog-pane` (gate FOG-1, kind `fog1`, threshold `fog1`, controls `["fog-opaque-depth"]`, gated, own_capture False, needs those four in that order); `fog-pane@fog2` (FOG-2, kind `fog2`, threshold `fog2`, controls `["extinction-doubled"]`, needs
`fog-pane@fog`, `fog-pane-bg@fog`); the same four support keys with FOG_CSM_EXTRA as `fog-pane@csm-fog`, `fog-pane-bg@csm-fog`, `fog-pane-black@csm-fog`, `fog-pane@csm-fog@fog-opaque-depth` and `fog-pane-csm` (FOG-1 over them);
`fog-pane-400@h12`, `fog-pane-400/opaque=1@h12`, `fog-pane-400@h7`, `fog-pane-400/opaque=1@h7` (support, scenes `fog-pane-400` / `fog-pane-400/opaque=1`, AP_EXTRA_12 / AP_EXTRA_7, no `folder_extra`) and `fog-pane-400` (gate None, kind `fog-ap-report`,
gated False, own_capture False, needs those four). `ACTIVATES = ["fog-pane", "fog-pane@fog2", "fog-pane-csm", "fog-pane-400", "pending:FOG-1:17", "pending:FOG-2:17"]`; 04's `fog-pane@csm` stays pending.
Constants: `FOG_EXTRA`, `FOG_CSM_EXTRA`, `FOG_FOLDER = ["--volume-oracle", "oracle", "--export-fog", "fog"]`, `FOG_ORACLE = "oracle/frame-000127-view-0.json"`, `AP_EXTRA_12`, `AP_EXTRA_7`, `FRAME = 127`, `EXPORT_DIRECTORY = "fog"`.
Result files: `evaluation.json` in the key's folder. `fog1` result: `pass`, `void`, `validation`, `panes`, `max_p99`, `controls["fog-opaque-depth"] = {fails_gate, p99 per pane}`; `fog2`: `pass`, `void`, `panes`, `max_mean`,
`controls["extinction-doubled"] = {fails_gate (pane B mean > gate), mean per pane}`; `fog-ap-report`: `pass` True, `hours["12"|"7"] = {mean, max, mean_relative, max_relative, blended_luminance}`, `kept_fraction`, `mask_pixels`, `roi_pixels`.

Bench (`TransparencyValidation`): `fogScenarios()` returns `fog-pane`, `fog-pane-bg`, `fog-pane-black`, `fog-pane-400` in that order; `fog-pane-400` takes `/opaque=1` only; `spec().fog` / `spec().fogOpaque`; constants `FogGroundSide` 400, `FogGroundBase` 0.5, `FogWallWidth` 200,
`FogWallHeight` 60, `FogWallZ` -120, `FogWallBase` 0.6, `FogPaneR/G/B` 0.9 / 0.3 / 0.1, `FogPaneAlpha` 0.5, `FogPaneAX/AY/AZ/AWidth/AHeight` -7 / 3.5 / -20 / 10 / 6, `FogPaneBX/BY/BZ/BWidth/BHeight` 22 / 8 / -60 / 24 / 14,
`FogPane400Y/Z/Width/Height` 30 / -400 / 120 / 60, `FogParkedZ` 50, `FogCameraY` 1.7. Materials: `fog-pane-ground`, `fog-pane-wall`, `fog-pane-parked`, `fog-pane-pane`, `fog-pane-black`, `fog-pane-far`, `fog-pane-far-opaque`.

## Not sure of

- `tools/f16_keys/17.py:124-157` (`fog1`) and `tools/f16_reference.py:1819-1828` (`fog_black_validation`): the ticket's black-quad validation compares the engine's fog of the opaque black quads with the closed form `L`. If the engine also applies aerial
  perspective to the opaque black quads (the ticket says the opaque image has it, decision 05 omits it for the blended row), the validation's p99 <= 1/3 % may fail on the device; it voids the run (never a gate fail), as RB6 says.
- Exposure: the closed forms compare the HDR linear capture with `C = (0.9, 0.3, 0.1)` and the froxel `L`, `T` in scene units; the ticket notes a pre-exposure of 1/64 under fog (`engine.cpp:1824`). I assumed the `--capture-linear-signal hdr` capture is unscaled,
  as the brief does; only a device run shows it.
- Mask pixel counts (B6 (e)): the test passes with the typed counts within 30 pixels (58344 / 57846, 36105 / 36105, 17672 / 17112); the exact counts of my implementation were not printed.
- `tools/f16_reference.py:1658` (`fog_prefix`) uses `np.floor(log(d / near) / log(far / near) * gridZ)` in float64, the shader's float32 `uint(...)` can differ by one slice for a depth within float32 rounding of a boundary; both give the same value at a boundary
  (continuity of the integral), so the key is insensitive to it.

## What needs the GPU (not checked)

All of the brief's list: the captures and exports of the twelve capture keys; FOG-1 (p99 <= 1 % per pane, kept fractions >= 0.9) and its `fog-opaque-depth` control; FOG-2 (mean <= 5 %) and its doubled-extinction control on pane B; the black-quad validation (<= 1/3 %);
the forced-Apple9 pair; the CSM rerun; `fog-pane-400`'s omitted term at both hours; the engine's projection equal to the exported `inverseViewProjection` and the 60-degree analytic camera of `fog-pane-400`; the oracle directory with frame 127's file; the F14 per-frame
checks under `--debug-lighting 1` on these rigs; that the base command's `--post --upscaler native --transparency on` and the CSM option set (`--rt off --shadows csm --lighting legacy` with `--debug-lighting 1` and `--fog-homogeneous`) are accepted by the renderer on a
real run (the launcher accepts them: R3).

## Rules

No rule broken: no GPU process, no `MTL_*`, no push / fetch / network, no heredoc / redirection / pipe, builds only through `f16_build.sh f16-writer --target phosphor_tests` and the ready script, Python only through the brief's uv command line and `ctest -R`.
Outside the slot I only read the brief copy of `phase-f16` (`.scratch/f16/briefs/17b.md`, read-only, including Amendment A1) and a harness-saved tool-output file under `/Users/danielsan/.claude/projects/...` (`tail`, `rg`); nothing was written outside the slot.
