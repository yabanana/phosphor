# Report 28a1 -- liquids, runner side (the flat-bed rigs, the closed-form liquid reference, the RAS-4 keys and kinds; `pending:RAS-1:28` stays pending)

Status: **written** (the ready script is GREEN at 4c3f4b500d, 703.7 s). Nothing was run on a GPU, so nothing is "verified" in the owner's sense.
Slot `/Users/danielsan/Documents/phosphor/.claude/worktrees/f16-slot-C`, branch `f16/28a1`, base `6e4fc56a`. The followed brief is
`/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16/.scratch/f16/briefs/28a1.md` (the copy inside the slot was not used).
RB10: `pending:RAS-1:28` is left PENDING as the brief says (no `ACTIVATES` entry, no comment, no mention of it in `tools/f16_keys/28.py`;
`tools/f16_keys/04.py` untouched); its assertions live in the one bound method `Registry.test_a_ras1_placeholder_rb10` and pass.

## Commits
| step | sha | subject |
|---|---|---|
| 1 red | fd96e7bc | 28a1: red, liquid rigs and keys of ticket 28 (three doctests, Python tests, inert stubs) |
| 2 code | 644719af | 28a1: code, liquid rigs, closed-form reference and RAS-4 key module (B1-B3) |
| fix | 4c3f4b50 | 28a1: restore the space after // in the runner count line comment (see Deviations 1) |
| 3 report | (this file's commit, last) | 28a1: report |

Files changed (all in `allow`): `src/testbench/transparency_validation.{h,cpp}`, `tests/test_transparency_validation.cpp` (count line 804: 229 -> 239 with its
comment tail extended, one `benchBases.insert` line at 790, three cases appended), `tools/f16_raster_reference.py`, `tools/test_f16_raster_reference.py`
(class `Liquid` appended; one import line `import f16_reference as fref`), `tools/f16_keys/28.py` (new), `tools/test_f16_keys_28.py` (new),
`tests/f16/28a1.cmake` (new: `f16_keys_28_python`, label `"f16;28a1;python"`, TIMEOUT 300), this report. `git diff --numstat 6e4fc56a` deletions: doctest file 1
(the count line), reference tool 5 (the docstring sentence 2 lines, the `glass_spec` def line, its refusal condition, the dispatch dict line: each prescribed by B2), every other file 0.

## Step 0 (all matched; no stop)
- `log --grep '^28: merge'` 6e4fc56a, `'^27b1: merge'` 686e5d27 (one commit each); `merge-base --is-ancestor 6e4fc56a HEAD` exit 0; `rg 'liquidInstances|ThicknessSource' src/renderer`
  finds 28's names (`scene_store.h:200`, `material_description.h:163`, ...); `26.py:426` has `"ras-identity": ras_identity`; `f16_check.py:73` `OPTIONAL_FIELDS = ... folder_extra`;
  `rasterExitScenarios|kRasterExit|rasterExitStable|toggleState` found in `src/testbench`; `tools/f16_keys/27b.py` exists; `rg 'RAS-1:28' tools tests src` prints only
  `tools/f16_keys/04.py:94`; `rg 'ras-liquid|rasterLiquidScenarios|budgetLiquid'` over `src/testbench` and `tools/f16_keys` and `fd '^28\.py$|test_f16_keys_28|28a1\.cmake'` found nothing.
- The anchors of "Code at the base" were found by text at the brief's numbers (header `:91`, `:179`, `:352`; bench `:94`, `:158`, `:225-230`, `:399`, `:420-423`, `:432`, `:466-482`, `:631`, `:983`, `:1083-1090`,
  `:1674-1764`, `:2354`; doctest `:789`, `:803`, last line `:3224`; the count line read `CHECK(withScene == 229);`).
- Registry consumers (`rg -l "load_registry|f16_check\.main" tools`): 43 test files plus the modules `42.py`, `20b.py`, `35b.py`, `26b.py` and the tools `f16_check.py`, `f16_battery.py`; every test file
  has its ctest name in the block's `tests` (65 ctests matched `f16_.*_python`, all green).
- Baseline: `phosphor_tests` rebuilt in the slot (exit 0), then the step-2 filter: **142 test cases, 13212 assertions, all passed**.

## Red (step 1)
`python3 -I tools/f16_ticket_ready.py 28a1 --repo ... --red`: `recorded 3 failing tests at fd96e7bc2f` (`build/f16-ready/red-28a1.json`: `f16_keys_28_python`, `f16_raster_reference_python`,
`phosphor_tests`). Before the commit I built `phosphor_tests` once (exit 0, no warning) and ran `F16 28 R*` plus the runner case.
- doctest (`build/f16-ready/ctest-release.log`): `test cases: 1919 | 1915 passed | 4 failed`, `assertions: 19311282 | 19311270 passed | 12 failed`. The four failing cases: `F16 04: the bench and the
  runner registry ...` (the ten validScenario CHECKs of keys 1-10 and `runnerBases == benchBases`; the runner count `CHECK(withScene == 239)` itself passed in the red tree: the eleven key lines are there) and
  `F16 28 R1`, `R2`, `R3`.
- Python: `f16_keys_28_python` 27 tests, failures 15, errors 6 (the stub kinds; the 6 registry / plan / module-text tests pass in the red tree because the stub module carries the final key lines,
  as 27b1's did); `f16_raster_reference_python` 38 tests, failures 9 (the nine `Liquid` tests, `refused (2): stub`).
- Three messages quoted from the log:
  1. `tests/test_transparency_validation.cpp:3244: FATAL ERROR: REQUIRE( liquid.size() == 1 ) is NOT correct!` (R1, the stub's `{}`)
  2. `tests/test_transparency_validation.cpp:3299: ERROR: test case THREW exception: Unknown transparency validation scenario: ras-liquid-flat-bed` (R2; R3 the same with `ras-budget-pane/liquid=1`)
  3. `AssertionError: 2 != 0 : refused (2): stub` (`Liquid.test_a_the_flat_bed_counts_the_path_the_exit_margin_and_one_pixel`; the key tests show `AssertionError: False is not true : {'pass': False, 'reason': 'stub', 'controls': {}}` and `KeyError: 'routing'`)
  (The line numbers are those of the red tree.)

## Green (steps 2 and 3)
- `-tc="F16 28 R*"`: 3 cases, 320 assertions, all passed (first run: every typed number of R2, the three texel bytes 203 / 243 / 196 included, agreed with the code).
- The step-2 filter (one string, `F16 04*,F16 12*,F16 22*,F16 23*,F16 24*,F16 25b*,F16 26a1*,F16 27 R*,F16 27b R*,F16 28*`): **145 test cases, 13542 assertions, all passed** (baseline 142 / 13212);
  the runner count `CHECK(withScene == 239)` holds.
- `test_f16_keys_28.py` through the uv line: 27 tests OK on the first run (0.38 s). `test_f16_raster_reference.py Liquid` through the uv line: 9 tests, 8 passed on the first run and 1 failed
  (my fixture, Deviations 2), then all passed inside the whole file (38 tests, `f16_raster_reference_python` 54.7 s, `SelfTest` S1-S11 still PASS).
- `ctest --test-dir build/f16-writer -j 4 -R 'f16_.*_python'`: **100 % passed, 65 of 65** (`f16_keys_28_python` 0.56 s, `f16_keys_27b_python`, `f16_check_python`, every registry consumer).
- Ready script (full) GREEN at 4c3f4b500d: scope, tests "no weakening markers", lint, tidy, build x2, ctest release 174/174 (`phosphor_tests` one of them), ctest asan 1/1, shaders, hygiene all passed
  (`build/f16-ready/ready.json`, 703.7 s). An earlier full run was GREEN at 644719af85 (707.1 s); the fix commit 4c3f4b50 followed it and the script was rerun.

## Numbers the tests printed / asserted
- `Liquid.test_a` (all within 1e-5 of the brief, first run): `mask_pixels` 293466, `roi_pixels` 288064, `path_min` 0.531375, `path_mean` 0.598499, `path_max` 0.682625, `exit_margin_min` 0.149016, the ROI pixel (640, 360)
  (column 640, row 360) path 0.590161 and Q (0.003755, -0.5, -1.308706) (read from the arrays handed to `transmitted_weight` / `Camera.project`), the print line `liquid: mask=293466 roi=288064 path=0.531375..0.682625 margin=0.149016`,
  `report["depth"]` 0.5, `report["ior"]` 1.33 (float32 1.3300000429), `hint_world` 0.05, `render.pfm` exactly 0 outside the ROI and > 0 inside.
- Control `thickness-from-hint`: `path_min == path_mean == path_max == hint_world == float(np.float32(0.05))` exactly (0.05000000074505806); the control image against the main image has mean `e` above 0.2 and p95 above 0.05
  (the ticket: about 40 % against RAS-4's 2 %); the mirrored water (scale (-4.8, 1, 4.5)) and the closed box (cube mesh, top face y = 0) give the same counts and path statistics; the box's control path is exactly 0.0 (its record's
  thickness factor 0).
- Refusals, all exit 17 with the message on stderr: two liquid instances (`exactly one liquid instance`), a rotated liquid (`axis aligned`), the bed at y = -0.6 (`no bed`), the water at z = -8 (`edge fade band`); no liquid at all
  (the same first message); `render` on the plain snapshot (`scene-thickness`). Not in B5 b, added: schema / linear (2), jitter (15), lights (11), fog (12), a non-grey sky (17), ior < 1 (17), a texture (10), metallic > 0 (13), usage errors (2).
- Doctests R2: bed at (0, -0.5, -2) scale (12, 1, 12), water at (0, 0, -1.75) scale (4.8, 1, 4.5) / (-4.8, 1, 4.5) / the box at (0, -0.225, -1.75) scale (4.8, 0.45, 4.5) (`sameMatrix` 1e-6), camera (0, 3, 2) -> (0, 0, -1) distance 4.2426407,
  `liquidInstances() == 1`, `rasterTransportInstances() == 1`, the box's applied record carries `MATERIAL_FLAG_DOUBLE_SIDED`, TRANSMISSION and VOLUME and `rasterTransportVolumeBoundary` is true, the plain record is single-sided,
  only the mirrored water's slot carries `INSTANCE_FLAG_MIRRORED`, the bed's lowered description has emissive (1, 1, 1), base rgb 0 and `emissiveTexture.index` = the one 1024 x 1024 upload (sRGB true).
- Kinds (synthetic folders, the tool's `main` replaced by a seam): render = candidate x 1.01 gives mean = p95 = 0.0099 (typed 0.01 / 1.01) and passes, the control x 1.6 gives 0.375 and fails the gate; routed 2 -> reason
  `raster_transport_instances 2, expected 1`; a ROI of 40 of 48 pixels (0.833) is void, 47 of 48 (0.979) is not; the `@rt` key needs `transmission_effective == "rt"`; a control equal to the candidate gives
  `verdict(...) == ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3)`.

## Plan-mode lines of the 11 keys (`f16_check.py --out build/28a1-scratch/plan-1 --only <all 11>`: `NOT_EXECUTED: planned 11 keys`, exit 0)
Every capture line is the runner's base command (`--scene procedural --bench 2 --material-scenario <scene> --render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi off --reflections off
--ao off --lighting-denoise custom --post --upscaler native --resolution 1280x720 --frames 8 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync --transparency on --specular-ms on --lighting-seed 1
--transmission auto --capture-linear <dir>/engine.pfm --capture-linear-frame 7 --capture-linear-signal <signal> --export-reference <dir>/snapshot --export-reference-frame 7 --report <dir>/report.json`,
`--lighting-denoise custom` exactly once) with:
| # | key | plan line | `--material-scenario` | signal | other options |
|---|---|---|---|---|---|
| 1 | ras-liquid-flat-bed | `active (ticket 28, gate RAS-4)` | ras-liquid-flat-bed | hdr | |
| 2 | ras-liquid-flat-bed/hint=0 | `active (ticket 28, gate RAS-4)` | ras-liquid-flat-bed/hint=0 | hdr | folder `ras-liquid-flat-bed_hint_0` |
| 3 | ras-liquid-flat-bed@rt | `active (ticket 28, gate RAS-4)` | ras-liquid-flat-bed | hdr | `--rt on --shadows rt --lighting restir` (replace the off values), `--transmission auto` kept |
| 4 | ras-liquid-flat-bed/mirror=1@opaque | `support (ticket 28, gate None)` | ras-liquid-flat-bed/mirror=1 | opaque | folder `ras-liquid-flat-bed_mirror_1@opaque` |
| 5 | ras-liquid-flat-bed@mirrored | `active (ticket 28, gate None)` | ras-liquid-flat-bed/mirror=1 | hdr | |
| 6 | ras-liquid-flat-bed@async | `active (ticket 28, gate None)` | ras-liquid-flat-bed | hdr | `--debug-async-compute` |
| 7 | ras-liquid-flat-bed@transients | `active (ticket 28, gate None)` | ras-liquid-flat-bed | hdr | `--debug-graph-transients` |
| 8 | ras-liquid-flat-bed@fog | `active (ticket 28, gate None)` | ras-liquid-flat-bed | hdr | `--atmosphere on --atmo-freeze-clock --start-hour 12 --fog on --clouds off --fog-homogeneous --debug-lighting 1 --volume-oracle <out>/ras-liquid-flat-bed@fog/oracle` |
| 9 | ras-liquid-flat-bed@transparency-off | `active (ticket 28, gate None)` | ras-liquid-flat-bed | hdr | `--transparency off` (replaces `on`) |
| 10 | ras-budget-pane/liquid=1@load-raster | `support (ticket 28, gate None)` | ras-budget-pane/liquid=1 | hdr | `--transmission raster --resolution 1920x1080` |
| 11 | ras-liquid-flat-bed/dispersion=20 | `pending (ticket 29, gate None)`, no capture line (scene None) | -- | -- | -- |
With `--variant overflow --only ras-liquid-flat-bed` (test): the plan holds the key alone (no need), the line ends `--debug-meshlets 1 --debug-meshlets-corrupt count` and the folder is `ras-liquid-flat-bed@overflow`;
with `--family apple9` the line gains `--force-family apple9`.

## `pending:RAS-1:28` as implemented (RB10)
`key_state(registry, "pending:RAS-1:28") == "pending"`, `gate_table(...)["RAS-1"]["keys"]` contains it, `["active"]` is False; `ACTIVATES` of `28.py` has the nine names of B3 (two lines, byte for byte, checked by the module-text test);
`Registry.test_a_ras1_placeholder_rb10` is the verbatim method of B5 and is the only place of the file that names the placeholder. Ticket 46's row 18 completeness fails on it until RB10's retirement commit or an owner alternative lands
(expected, ledger item RAS-1-28 OPEN). The retirement lines of RB10 were NOT written.

## Deviations and additions (reasons)
1. **The count line comment lost one space in the red commit, restored in a fix commit.** The Edit tool stripped the trailing space of my `old_string` `CHECK(withScene == 229); // ` so the base comment read `//twelve gate keys` (the same slip as
   brief 28's report). I noticed it after the first green ready run (GREEN at 644719af85), restored the space in 4c3f4b50 (`CHECK(withScene == 239); // twelve gate keys ...`; numstat of the doctest file: 1 deleted line) and reran the whole script
   (GREEN at 4c3f4b500d). No commit was amended.
2. **A defect of my own test fixture, fixed in step 2.** `liquid_snapshot` of `tools/test_f16_raster_reference.py` wrote the thickness factor 0.05 for the closed box too, so `Liquid.test_d`'s control path read 0.05 x 0.45 = 0.0225
   instead of the box's hint 0 (the tool was right: `thickness_factor * min column norm`). The fixture gained a `hint` parameter (0.05; the box passes `hint=0.0`, as the engine's `/hint=0` material has thickness 0); the assertions are unchanged.
3. **Additions to B5's lists** (all consistent with the brief's text): `Liquid` tests f-i (the snapshot-level refusals of B2 (1)-(2) with their codes, the other `glass_spec` refusals, the usage errors, `render` still refusing, the multiple-scattering switch),
   test d (the closed box through `liquid`), the key tests for `--family apple9`, the materials-only routing mismatch, the `@rt` evidence, the void ROI and its control, the scalar / pyramid overflow models, the fallback failing the key, the evidence
   failing the key with byte-identical images, the fog report without the rig's ROI, the route report with a flag that did not take effect.
4. **`command_liquid` has one refusal the brief does not list:** an empty ROI (`no water pixel: ...`, `EXIT_UNSUPPORTED`), so that the statistics never run on an empty array. It sits after B2's rules (5)-(7) (axis aligned, bed, H > 0) and before the exit points and rule (8) (the edge band).
5. **`_judge_liquid` is a helper of the key module** (returns the result dict, writes and prints nothing); `ras4_liquid` writes `evaluation.json` and prints its one line, `ras4_mirrored` calls it with `controls=[]` for the fallback so that a fallback run prints one line only.
   The control's ROI and mask are the main run's (the ROI never depends on the control).
6. **`ras4_route_report` publishes `as_expected`** (`effective is False and routed == 0`) next to `effective` and `raster_transport_instances`; `pass` stays `finite` (B3).
7. **Per-pixel check of B5 b** (path 0.590161, Q) is made through two recording wrappers of existing functions (`rr.transmitted_weight`, `rr.Camera.project`) that call the originals: the tool publishes no per-pixel value and B2 adds none.
8. I ran the `Liquid` class alone once through the uv line with the class name argument (the file's documented `[Class ...]` form); every other Python test ran as the brief's command forms say.
9. The tool's refusal message of `glass_spec` (`scene-thickness material (liquids belong to ticket 28)`) is unchanged (only its condition changed); `render` still prints it for a liquid.

## Not sure of
- `src/testbench/transparency_validation.cpp:900-985` (`liquidVolume`, `addLiquidWater`, `liquidBedTexels`, `addLiquidBed`) and `:1893-1931` (the setup branch) were never run through the engine; the bed texture's three texels and every
  description field are doctest-verified, the snapshot export of the plane / cube instances and the texture, and `rasterTransportVolumeBoundary` for the box under the real shaders, are device evidence.
- `tools/f16_raster_reference.py:743-844` (`command_liquid`) was only run on synthetic snapshots (the test's own export writer, `f15_transmission_fixtures` PLYs); a real export's `world`, mesh PLY and `feature_bits` keys follow `src/renderer/offline_reference.cpp:239-241`
  as the brief states, but are unconfirmed.
- `tools/f16_keys/28.py` `ras4_liquid` reads `transparency.raster_transport_materials` strictly (a KeyError is an invalid run); the field exists at `src/diagnostics/bench_report.cpp:235-236` per the brief.
- `bench_report.cpp:221` (`transmission_effective`) for the `@rt` evidence: the value `"rt"` is the brief's.
- The apple9 run of keys 1 / 2 (`--family apple9`) compares by the kind (RAS-4 against the absolute form), `preset_dependent` default: the runner's `apple9_comparison` asserts no byte identity (brief RB4).

## Frozen for 29a1 / 46
Bench (`src/testbench/transparency_validation.{h,cpp}`):
- Header: `TransparencyScenarioSpec::rasterLiquid` / `liquidHintZero` / `budgetLiquid` (`:92-94`), `rasterLiquidScenarios()` (`:186`, doc comment `:183-185`), constants (`:361-373`): `RasterLiquidFlatBed = "ras-liquid-flat-bed"`,
  `LiquidWaterZ -1.75`, `LiquidWaterWidth 4.8`, `LiquidWaterDepth 4.5`, `LiquidBoxHeight 0.45`, `LiquidBoxY -0.225`, `LiquidBedY -0.5`, `LiquidBedZ -2.0`, `LiquidBedSide 12.0`, `LiquidIor 1.33`, `LiquidHint 0.05`,
  `LiquidAttenuationDistance 1.0`, `LiquidAttenuationR/G/B 0.25 / 0.6 / 0.8`, `LiquidBedTextureSide 1024` (u32), `LiquidBedMean 0.6`, `LiquidBedAmplitude 0.3`, `LiquidBedPeriod 0.8`, `LiquidCameraY 3.0`, `LiquidCameraZ 2.0`,
  `LiquidTargetZ -1.0`, `LiquidCameraDistance 4.2426407` (all `static constexpr`, float except where said).
- cpp: `kRasterLiquid` (`:96`), `Parsed::liquidHintZero` / `budgetLiquid` (`:161`), `rasterLiquidStable` (`:236`), `parse`: field `liquid=1` of 25b's raster branch (`seenLiquid` `:410`, arm `:436-438`, post-loop refusal `:448`),
  the liquid branch (`:499-512`: the whole rest after the first `/` must equal `hint=0` or `mirror=1`; anything else, `dispersion=20` included, is refused -- 29a1 extends THIS branch for its field), `stableBase` clause (`:661`),
  helpers after `addVolumeGlass`: `liquidVolume(float hint)` (`:900`), `addLiquidWater(scene, name, hint, doubleSided)` (`:913`), `liquidBedTexels()` (`:936`), `addLiquidBed(scene, textures)` (`:962`), `rasterLiquidScenarios()` (`:1097`),
  `spec`: `s.budgetLiquid` (`:1188`) and the liquid block (`:1206-1211`: `rasterLiquid`, `mirror`, `liquidHintZero`, environment `RasterEnvironment`), `setup`: the budget liquid block (`:1737-1743`, inside `if (!s.bg)` after 26a1's copy block)
  and the liquid branch (`:1893-1931`, before 14a's lit branch), `getDefaultCamera` line (`:2523`, after 27b's).
- Rig content: library materials `ras-liquid-bed` (unlit, base (1, 1, 1, 1), the 1024^2 sRGB texture, lowered by `GpuScene`), `ras-liquid-water` (hint 0.05, single-sided) or `ras-liquid-water-0` (`/hint=0`: thickness 0, DOUBLE-SIDED, RB13):
  base (1, 1, 1, 1), metallic 0, roughness 0, lit, Opaque, transmission 1, ior 1.33, volume (hint, (0.25, 0.6, 0.8), 1.0, `ThicknessSource::SceneDepth`). Two instances only: the bed (`backdrop_`, plane at (0, -0.5, -2) scale (12, 1, 12)) and the
  water (`lit_`; plane at (0, 0, -1.75) scale (4.8 or -4.8, 1, 4.5), or the cube box at (0, -0.225, -1.75) scale (4.8, 0.45, 4.5)); the plane mesh is uploaded after the unit quad every rig uploads, the cube only for `/hint=0`.
  `ras-budget-pane/liquid=1`: `ras-budget-glass` gets `d.volume = liquidVolume(0.0f)` (thickness 0, attenuation (0.25, 0.6, 0.8) / 1.0, scene depth).
- Doctests (`tests/test_transparency_validation.cpp`): bench line `:790`, count line `:804` (239, comment tail extended), helpers `liquidMatrix`, `liquidBase` (anonymous namespace before R1), cases `F16 28 R1` (`:3242`), `R2` (`:3299`), `R3` (`:3415`);
  R3 is the file's last case, 29a1 appends after it and sums its keys into the count.
Reference tool (`tools/f16_raster_reference.py`):
- `LIQUID_BED_Y -0.5`, `LIQUID_BED_MEAN 0.6`, `LIQUID_BED_AMPLITUDE 0.3`, `LIQUID_BED_PERIOD 0.8`, `LIQUID_CONTROLS = ("thickness-from-hint",)` (`:78-82`; 29a1 appends its control), `glass_spec(root, data, instance, material, liquid=False)` (`:659`, condition `:672`),
  `command_liquid(args)` (`:743-844`), the subparser local `q` (`:1363-1368`: `snapshot`, `--specular-ms on|off` required, `--out` required, `--control` nargs `*` choices `LIQUID_CONTROLS`; 29a1 adds its option as one more `q.add_argument` line), dispatch `"liquid": command_liquid` (`:1376`).
- `command_liquid` reads only `args.snapshot`, `args.specular_ms`, `args.out`, `args.control`. Order of refusals (each `refused (<code>): <message>` on stderr, the code returned): schema != 1 or linear is not True -> 2 `unsupported or non-linear snapshot`; jitter -> 15
  `jittered snapshot: ...`; lights -> 11 `analytic lights: ...`; fog -> 12 `fog on the transparent fragment is not modelled ...`; a non-grey sky -> 17 `the declared environment must be isotropic and grey`; liquid instances (flags & 32 and feature_bits & 96 == 96)
  != 1 -> 17 `exactly one liquid instance`; `glass_spec(..., liquid=True)` (10 textures, 17 extension record / alpha cutoff / ior < 1, 13 metallic, 14 vertex colours); not axis aligned or y scale <= 0 -> 17 `the liquid's world matrix must be axis aligned with a positive y scale`;
  no other instance with world translation y = LIQUID_BED_Y (1e-6) -> 17 `no bed: ...`; H <= 0 -> 17 `the liquid's top face must lie above the bed`; an empty ROI -> 17 `no water pixel: ...`; an exit point with clip w <= 1e-6 or margin <= EDGE_BAND -> 17 `an exit point lies in the edge fade band`.
- The per-pixel arrays: `ior = np.full(count, glass["ior"])` (the value `glass_spec` returns), the path `x` (`depth / |r.y|`, or the control's `np.full(count, hint_world)`), the exit points `exit_point = point + refracted * x[:, None]`; the calls
  `transmitted_weight(base, rough, ior, transmission, np.zeros(count), x, att_color, att_distance, n_dot_v, ms)` (path = 6th positional) and `camera.project(exit_point)` (one positional argument, called once) are what `Liquid.test_a` records: keep these forms
  or update that test. `tr.declared_pixel(..., variant="spec", ms=ms)`; `radiance = (declared - env * t_rgb) + t_rgb * f[:, None]`.
- Outputs: `render.pfm` (b on the ROI, 0 elsewhere), `mask.pfm`, `roi.pfm`; `report.json` keys `caster` ("analytic-liquid"), `specular_ms`, `controls`, `width`, `height`, `mask_pixels`, `roi_pixels`, `depth`, `ior`, `path_min`, `path_mean`, `path_max`,
  `exit_margin_min`, `hint_world`; stdout `liquid: mask=<n> roi=<n> path=<min>..<max> margin=<m>` (`%.6f`).
- Test class `Liquid` after `ExitClasses27b` (`tools/test_f16_raster_reference.py:670`; `liquid_snapshot(...)` writer `:632`, parameters `water_mesh`, `water_position`, `water_scale`, `water_yaw`, `bed_y`, `second_water`, `ior`, `hint`).
Keys (`tools/f16_keys/28.py`, owner `28`, module "28"; key lines `:48-58`, `ACTIVATES` `:62-63`, `KINDS` `:384`):
- Constants: `R11_EXTRA`, `VARIANT_EXTRA`, `FOG_EXTRA`, `MIRROR_FIELD` (= 25b's), `R11_AUTO` (R11 with `--transmission auto`), `RT_EXTRA = ["--rt", "on", "--shadows", "rt", "--lighting", "restir"]`, `LIQUID_ROUTED = 1`, `INSTANCE_FLAG_MIRRORED = 8`.
- Keys in order: 1 `ras-liquid-flat-bed` (ras4-liquid, RAS-4 / ras4, controls `thickness-from-hint`, gated, no needs), 2 `.../hint=0` (the same, scene `ras-liquid-flat-bed/hint=0`), 3 `@rt` (the same kind, no controls, `R11_AUTO + RT_EXTRA`),
  4 `ras-liquid-flat-bed/mirror=1@opaque` (support, signal opaque), 5 `@mirrored` (ras4-mirrored, threshold ras4, needs [key 1], scene `.../mirror=1`), 6 `@async`, 7 `@transients` (ras-identity, needs [key 1]),
  8 `@fog` (ras4-fog-report, needs [key 1], not gated, `folder_extra ["--volume-oracle", "oracle"]`), 9 `@transparency-off` (ras4-route-report, not gated, no needs), 10 `ras-budget-pane/liquid=1@load-raster` (support, `R11_EXTRA` + `--resolution 1920x1080`),
  11 `ras-liquid-flat-bed/dispersion=20` (kind `ras4-liquid-dispersion`, owner `29`, scene None, no extra: the line 29a1 edits, with its kind and activation).
- `ACTIVATES`: the two lines of B3 (nine names, `pending:RAS-4:28` first). Kinds: `ras4-liquid`, `ras4-mirrored`, `ras4-fog-report`, `ras4-route-report`; `ras-identity` is 26a1's; `ras4-liquid-dispersion` is not registered.
- `ras4-liquid` result keys: `pass`, `mean`, `p95`, `roi_pixels`, `kept`, `routing` ("ok" | "mismatch": instances and materials both `LIQUID_ROUTED`, and for a key named `...@rt` `transmission_effective == "rt"`), `raster_transport_instances`, `raster_transport_materials`,
  `transmission_effective`, `path_mean`, `exit_margin_min`, `reason` when not passed, `controls` {name: {`fails_gate`, `mean`, `p95`}}; files `reference/`, `control-thickness-from-hint/`, `evaluation.json`; under `context["variant"] == "overflow"`
  and `26.OVERFLOW_MODEL == "scalar"`: `{pass True, report_only True, controls {}, not_applicable "26 F4 (ii): ..."}` without running the tool. The tool is called as `f16_raster_reference.main(["liquid", <folder>/snapshot, "--specular-ms", "on", "--out", <dir> [, "--control", NAME]])`
  (exit 0 required, else `RuntimeError`).
- `ras4-mirrored`: `pass`, `rule` ("0-byte" | "ras4-fallback"), `equal`, `differing_pixels`, `evidence` {`mirrored_instances`, `plain_capture_mirrored_instances`, `ok`}, `fallback` (the judgement dict without its controls) when not equal, `controls {}`, `reason`.
  `ras4-fog-report`: `pass`, `report_only`, `finite`, `non_negative`, `nonfinite_pixels`, `negative_pixels`, `roi` ("not available" | {`pixels`, `fog` {mean, p99}, `unfogged` {mean, p99}}), `images`, files `fog-8bit.ppm`, `unfogged-8bit.ppm`.
  `ras4-route-report`: `pass` (= finite), `report_only`, `finite`, `effective`, `raster_transport_instances`, `as_expected`.
- Test file `tools/test_f16_keys_28.py`: classes `Registry` (`:101`, the RB10 method `:131`), `PlanMode` (`:171`), `ModuleText` (`:236`), `Kinds` (`:271`); ctest `f16_keys_28_python` (`tests/f16/28a1.cmake`).

## What needs the GPU (not checked)
Everything on the device: the ten captures (keys 1-10), the launcher accepting the sets at run time (R3 checks the parser), the snapshot export of the plane / cube instances, the bed texture and the water material flags, the tool on real exports (mask / ROI counts on the real
capture, exit margin, the typed path statistics), RAS-4 on `ras-liquid-flat-bed` and `/hint=0` (meshlet, overflow, apple9, rt) with `thickness-from-hint` failing the gate, the `@mirrored` rule (byte identity or the RAS-4 fallback), the `@async` / `@transients` identities,
the routing and `transmission_effective` evidence, the `@fog` and `--transparency off` publications, the double-sided `/hint=0` box under brief 28's m7 discriminator, validation messages and fallback draws.

## Rule breaches
- The count-line comment slip (Deviations 1, corrected by a follow-up commit and a second ready run; no amend).
- Two read-only tool calls (`Grep`, `Glob`) were attempted and refused as unavailable in this session; I used `rg` / `fd` through Bash instead.
- No GPU process, no `MTL_*` variable of my own, no push / fetch / pull / `gh`, no `cd`, no heredoc or redirection or pipe, no `cp` / `mv` / `rm`, no `sed -i`, no amend, no inline interpreter code, no subagent, no Artifact tool, none of the brief's gate commands.
  No tool call was made while a background command ran. Commands used: `f16_build.sh f16-writer --target phosphor_tests`, the doctest binary with filters, the uv lines (`test_f16_keys_28.py`, `test_f16_raster_reference.py Liquid`), `ctest -R 'f16_.*_python' -j 4`, `f16_check.py` plan mode
  (`build/28a1-scratch/plan-1`), the ready script (`--red`, then complete twice), and read-only `rg` / `fd` / `cat` / `git status|diff|log|add|commit`.

## Ready-script output
Red run (at fd96e7bc2f):
```
f16_ticket_ready: 05:33:28 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 05:33:49 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 05:34:29 ctest release
f16_ticket_ready: 05:39:07 ctest asan
f16_ticket_ready --red: recorded 3 failing tests at fd96e7bc2f
```
Green run (at 4c3f4b500d):
```
f16_ticket_ready: 06:06:32 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 06:06:33 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 06:07:13 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 06:07:22 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 06:07:29 ctest release
f16_ticket_ready: 06:12:16 ctest asan
f16_ticket_ready: 06:17:41 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 28a1: GREEN at 4c3f4b500d
```
(`ready.json`: scope, tests "no weakening markers", lint, tidy, build, build, ctest "deferred to merge: []; base red: []", shaders, hygiene all passed; 703.7 s. ctest release 174/174, asan 1/1.)
