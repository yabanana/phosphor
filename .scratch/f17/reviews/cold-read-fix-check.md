# Check of the cold-read fixes (c9dced0d..bb9063ec, `.scratch/f17/tickets`)

Scope: tickets 03a, 08a, 09a, 13, 14, 30, 32, 37, 38, 90b and 93b, plus the small edits in 09b, 16, 16b, 38b, 49, 49b, 49c
and 96. Only changed or added tests, fixtures, typed values, mutants, counts and the numbers the diff wrote were checked.
Numbers were recomputed with independent `python3 -I` stdlib models: the motion-blur twin and export of ticket 30, the
rehearsal scene of ticket 37, and the arithmetic of 90b and 93b.
`python3 -I tools/phase_plan.py lint --anchors` → `96 tickets, 20 decisions: 0 problems`.

Totals: 0 B, 0 M, 8 m.

## Findings

### m1 — 03a: the new refusal row `{--debug-post-view, bloom-level}` is also refused by row 26
- **Where:** `03a-names-and-options-frozen.md:647`, refusal list of section E.
- **Evidence:** the row has no `--bloom on`. Row 26 (`debugPostView == BloomLevel and (not bloom.enabled or …)`, line 474)
  refuses it too, so in the final ctest the row stays refused even if the parser accepts the bare word `bloom-level` as
  level 0. The row tells the two cases apart only at Step 3, before row 26 exists. The fixer added `--bloom, on` to the
  `--bloom-dirt` row for this reason, but not to this row.
- **Needed:** write the row as `{--bloom, on, --debug-post-view, bloom-level}`.

### m2 — 08a: the gamut-chart shift check does not depend on the flag
- **Where:** `08a-post-fixtures-shared-header-and-kernel.md:403-405`.
- **Evidence:** with the flag, x 1280 gives column 16, clamped to 15. Without the flag, x 1279 gives `(1279*16)//1280 = 15`.
  Both give `grey(46.08)`, so the check tests the clamp (92.16 when unclamped) but not the shift. A gamut branch that
  ignores `POST_FIXTURE_FLAG_SHIFT` passes.
- **Needed:** use a pixel where the shift changes the column, for example (79, 0): column 0 without the flag, column 1
  with it (`(80*16)//1280 = 1`). Type both values.

### m3 — 08a: at the focus-chart shift point the cell index does not depend on the flag
- **Where:** `08a-post-fixtures-shared-header-and-kernel.md:383-387`.
- **Evidence:** at (1919, 0) the cell column is 3 with or without the shift (`4 3 0 1`); only the checker parity changes.
  An implementation that shifts x for the checker but takes the cell from the unshifted x passes. The impact is low,
  because the shift serves only a negative control.
- **Needed (optional):** add the boundary pixel (479, 0) with the flag: cell 1 (`(480*4)//1920 = 1`) instead of cell 0.

### m4 — 30: the pane test uses alpha 0.5, so swapping `alpha` and `1 − alpha` passes
- **Where:** `30-motion-blur-reference-and-gate-rehearsal.md:494` (pane `alpha: 0.5`); the blend rule is at line 212.
- **Evidence:** at alpha 0.5, `alpha·pane + (1−alpha)·color` equals the swapped blend, so a swapped implementation passes.
  Tickets 36 and 37 also use 0.5, so nothing downstream catches it either.
- **Needed:** use alpha 0.25 in this test and retype the expected pixels (0.125 → the value at 0.25, and so on).

### m5 — 30: Step 2 still lists "four mutants" and calls `blur-stale` the gate argument
- **Where:** `30-…:476`, against line 223 ("one of the five names … `'blur-stale'`") and line 147 / item 2 of the mutant
  test ("`'blur-stale'` forces 1").
- **Evidence:** the fixed mutant test needs a `'blur-stale'` branch of the `mutant` keyword. A writer who follows the
  Step 2 Do implements four branches and fails that test.
- **Needed:** "the five mutants `blur-scale`, `blur-sign`, `blur-stale` (forces the gate to 1), `blur-depth`, `blur-sky`".

### m6 — 30: a leftover answer-key line contradicts the fixed `near` rule
- **Where:** `30-…:573-574` ("the unit tests pass `near = 1`, the export and the rehearsals 0.05"), against line 243 as
  fixed ("the rehearsals of ticket 37 use `near = 1` with depths `1 / z`").
- **Evidence:** the two lines give different `near` values for the rehearsals. The answer key is what a cold reader
  checks against.
- **Needed:** "the unit tests and the rehearsals of ticket 37 pass `near = 1`, the export 0.05".

### m7 — 37: `test_37_sky_vector_error` builds its expected field with the same helpers it is meant to check
- **Where:** `37-motion-blur-runner-checks-and-keys.md:670-678` (test text); `sky_field` and `sky_vector_error` are at
  lines 262-269.
- **Evidence:** the test builds its array with the module's own `projection`, `yaw_view` and `mat_mul`, and
  `sky_vector_error` compares against `sky_field`, which uses the same three. A mirrored yaw (looking along
  `(−sin ψ, 0, −cos ψ)`) or a transposed `mat_mul` cancels, and the test passes. Nothing else in 37 checks these three
  functions by value (the stub returns zeros, line 651). The error would first show on the device: MBL-7 red with a
  correct engine.
- **Needed:** one direct value assertion. Either the sign of the centre vector for yaw 0 → 4 (R > 0, per ticket 30's
  convention, which 30's sky test pins), or two typed elements of `mat_mul(P, yaw_view(4))`.

### m8 — 90b: the new rule "f15 = exit 1 AND the line `RED (exit 1)`" has no test
- **Where:** `90b-tip-check-runner.md:412-415` (the new rule); test 6 `test_90b_f15_leg_expects_the_declared_red_exit`
  (line 178).
- **Evidence:** test 6 types exit 1 together with the line, and its mutant expects exit 0. A leg that checks only the
  exit code passes all 22 tests, yet it accepts an f15 run that crashed with exit 1. The line itself is right:
  `tools/f15_check.py:2656` prints `f"{status} (exit {code})"`, and `EXIT_UNEXPECTED` = 1.
- **Needed:** a second call in test 6 where the child exits 1 with output that lacks `RED (exit 1)`, asserting
  `LEG f15: capture failed (exit 1)` and exit 6. The test count and FAILED counts stay unchanged.

## Checked and found right

- **03a:**
  - The corruption-constant list prints the 23 names.
  - `len(' or resolve-normal')` = 18, against `launch_options.cpp:817`.
  - The help-block command prints `[] []`.
  - `%g` prints 1.5 → `1.5` and 100.5 → `100.5`.
  - The `static_assert`s hold against PostFixture (6), PostReference (2) and BloomLevel = 6.
  - The `f17EffectiveDebugView` contract matches its test.
  - Other users are consistent: `captureSignalIsF17` in 07b, and the corrupt constants in 06, 07 and 08b.
  - The rows `{--post-reference, none:4}`, `{--bloom, on, --bloom-dirt, --dof}` and `{--grade-lut, --dof}` discriminate.
- **08a:**
  - The JSON reorder makes case 11 the sites case, as 08b, 29 and 38 cite it.
  - The depth tolerances 3.507e-08 and 4.05e-06 reproduce, and the case-4 mutant still fails (0.00833).
  - The red/step counts 1/13, 4/10, 7/7, 10/4, 13/1 and 14 hold.
  - `postFixtureXy` fits ticket 05's prelude, and `PHOSPHOR_STATIC_ASSERT` is available.
- **09a:**
  - `MISS_LINE` matches the typed line.
  - `run_checked` writes `log.txt.status.json` with `elapsed_seconds`.
  - The `f16_check` alias line exists, and the PFM header matches `offline_reference.cpp:119`.
  - The gpu_busy test fits `gpu_lock.hold`.
  - The new "holds <option> twice" rule refuses no key argv of any ticket; composed preset + effects + MEASURE argvs have
    no duplicate options. The only hit is the 09c checker fixture `repeated`.
  - The new required-field rule (`outputs`, `owner`) is met by 90b and 93b, which declare them.
  - No other ticket parses `refusing to start <key>`; 09b's line is its own tool.
  - The `validate_registry` and stderr changes have no conflicting user. 93b and 90b read child output through a runner
    that merges the two streams.
  - Step 2 `FAILED 10`, and the run order b, c, a.
- **13 / 14:**
  - The kernel signatures agree with each other.
  - `kBloomGroup = 16` and `bloomLevelCount` come from 11.
  - The level-count table `[(2, False), (3, True), (4, True)]` is right.
  - The quoted site names occur once.
  - The new `blocked_by` entries (11, 03a, 09c) are right.
- **30:**
  - `blur_vector` reproduces unmutated (11.99998153848994, −4.99999230770414), blur-scale (5.999981538518343,
    −2.499992307715976), sign, gate 0 and stale. A post-clamp blur-scale is separable at 1e-12.
  - `depth_weights(0.5, 0.25, 1)` = (1, 0).
  - Case E: the early return is exact, and pixel 8 = 0.75000125 without it.
  - The export counts reproduce: 666/195/33/62/68/436, 121 stable, no ambiguous maximum, 0 early returns.
  - Sky lengths are 1.731–2.155, and the sky output pixels map to render (7, 0..1).
  - Pane values: 0.125, 0.5 and 0.25.
  - The literal names and types agree with ticket 32, the `command` form with tickets 20 and 40, and there are 13 test
    functions.
- **32:**
  - The 14-function MSL probe list matches items 1–11.
  - The "exact by construction" claims hold.
- **37:**
  - The 4×2 mask case holds.
  - Entries 38 / 42 and bytes 519782400 / 420249600 hold.
  - The marker values 15.600480761822693, 56.5670030965804, 30.989917715282818 and 15.58655426411255 reproduce (within
    the 1e-3 tolerance of 15.600480761822697).
  - Rehearsal model: value 0.16667, control 0.50197, noise 0.003631, threshold 0.20156.
  - `pane_band` row 250 lies in the band.
  - The metric names agree with 38 and 38b.
  - The floor command prints `[0.714, 0.961, 0.0]`.
  - Evaluator order (captures before threshold): `test_37_threshold_comes_from_the_context` must write the sibling
    captures. Step 2's general sentence ("the tests write small captures … into a temporary OUT") covers it.
- **38:**
  - Step 2 count: 13 named + 14 needed = 27 keys, plus 11 capture controls = 38 (`(8*2+3+1)+7+4+2+5`), and TOTAL BYTES
    420249600.
  - The Step 1 print and `open:` commands read fields that exist in ticket 00b's file format. The MBL-5/6 records have
    noise 2^−24 (37:622), so the margin print does not divide by zero.
  - Step 3: the probe → gate map. Step 4: the order and the `elapsed_seconds` path, which matches 09a.
  - Every Step 5 metric name exists in 37's metrics list.
  - The handoff path follows R5b.
- **90b:**
  - Test count: 22 tests (21 + the new still test). Step 2 `FAILED 15` (22 − 7: tests 1–4, 16, 17, 22).
  - Step 4 `launch args: 19 entries` (11 runs + 7 `second-effect` + 1 `still`).
  - LONG 1920x1080: `resizeToggle_` starts false (`engine.h:572`), so the first toggle goes to 1280×720
    (`engine.cpp:719-720`). `--resolution` divides by the density (`engine.cpp:234`). The python prints
    `[(1920, 1080), (960, 540)] [(1280, 720), (640, 360)]`.
  - The bloom level count is 6 at every size involved, so `post.passes` is size-independent.
  - The manifest key source is right: `build_manifest` writes `"keys": names` into `--out/manifest.json`; `key_dir` uses
    `re.sub(r"[/:=]", "_")` and the `family-apple9/` folder.
  - `--family apple9` sits right after `--wait-lock`, as in ticket 01 4.4.
  - `f16_band` rules: a non-empty out is refused (line 607) and at least two arms are required (line 127).
  - `compilations` reads `log.txt` (09a) and the `Render graph compiled:` text (`metal_graph_executor.cpp:337`).
  - Test 22 against its stub and its mutants: both mutants fail it. A hard-coded `no-chain` control equals the real
    control by construction.
  - The 09a rule "no control → non-discriminating" holds.
  - The f13 counts `2 compared` / `1 only left, 1 only right` stay consistent with the new rule for frame files.
  - The 47b dependency for `f17_identity33.cube` holds.
  - The leaks gate of ticket 94 uses two folders.
- **93b:**
  - `b/a = 1.0333333333333334`, `(y−x)/(b−a) = 0.9999999999999956`, so test 12's mutant prints CONTROL FAILS.
  - Control sum 1.75 (exact): below the medians 1.95 and 2.05, above the r2 value 1.0, so a per-repetition comparison
    fails. Test 10 at 1.75 = 1.75 catches a non-strict comparison.
  - Printed numbers: `round` gives `1.716667` and `0.1`. The test-8 mutant's 1.7166666666666666 equals
    `statistics.mean`.
  - Step 2 `FAILED 8` (18 − 10; tests 8, 9, 10, 12, 13, 15, 16, 18).
  - Test 18 against its stub and its two mutants: both mutants fail it.
  - The `denoise_effective` values `metalfx/custom/off` come from `engine.cpp:1148`.
  - The 15 and 47b dependencies hold.
  - The Step 4 `--variant` selection follows 09a lines 468-470.
  - Ticket 93 agrees: CST-1/CST-4 pass `--wait-lock`; CST-4's control reads `{OUT}/r1`; Step 6 `table --runs r1 r2 r3`.
    `{OUT}` is created empty by 00b, so the folder rule does not move gate-runner files.
  - CST-1 has `threshold_value` 2.0.
  - No other ticket imports `f17_budget` names.
- **Small edits:**
  - 09b creates the parent folder of `--argv-json`, which matches 09a line 425.
  - 16 / 16b → F17.1, 38b → F17.3, and 49 / 49b / 49c → F17.4 match `docs/ROADMAP.md:735-738` and R5b.
  - 96 reads `.scratch/f17/handoff/F17.*.md`.

## Resolution (fixers)

- m7 (37): resolved: `test_37_sky_vector_error` also checks pixel (48, 4) against the typed (1.4489708254967624, −0.2765158569179924). The value is computed from the camera geometry without `projection`, `yaw_view` or `mat_mul`, and the matrix model agrees within 4e-15. A mirrored yaw or a transposed `mat_mul` now fails the test.
- 90b m8: fixed: test 6 `test_90b_f15_leg_expects_the_declared_red_exit` gains a second call (Step 1 f15 fixture: a baseline `f15-check`, `TERRAIN_MATERIALS_DIR` set, a fake child exit 1 whose output is `Traceback (most recent call last):` without `RED (exit 1)` → `LEG f15: capture failed (exit 1)`, exit 6, no `diff` call). The stub fails it (no child, exit 0), and so does the named mutant "check only the exit code" (it goes on to the diff). The counts stay 22, `FAILED 22` / `FAILED 15` / `OK (22 tests)`.
- 03a m1: fixed: `{--bloom, on, --debug-post-view, bloom-level}` (the bare word of `kDebugViewNames` is not a value; with the bloom on, row 26 does not refuse level 0, so only the parser refuses this argv)
- 08a m2: fixed: case 6 adds, with the flag, (79, 0) = `grey(0.00281250011)` (the replaced x 80 is column 1; without the flag the pixel is column 0, `grey(0.00140625006)`). The command prints `0 1 0.00140625006 0.00281250011`. A gamut branch that ignores `POST_FIXTURE_FLAG_SHIFT` now fails, the stub (`grey(0)`) fails, and the clamp check at (1279, 0) stays. Counts unchanged (14; 1/13, 4/10, 7/7, 10/4, 13/1).
- 08a m3: fixed: case 3 adds, with the flag, (479, 0) = (2, 0, 0) (the replaced x 480 is cell column 1; without the flag `grey(0)`, cell 0). `python3 -I -c "W=1920; print((479*4)//W, ((479+1)*4)//W)"` → `0 1`. An implementation that shifts only the checker now fails, and so does the stub. Counts unchanged.
- 30 m4: fixed: pane `alpha: 0.25`. `render(scene, 0)` pixel 9 is 0.1875 and `render(scene, 2)` pixel 13 is 0.75; the swapped blend gives 0.0625 and 0.25, and a `render` that ignores the pane gives 0.25 at pixel 9. `python3 -I -c "a=0.25; print(a*0+(1-a)*0.25, a*0+(1-a)*1, (1-a)*0+a*0.25, (1-a)*0+a*1)"` → `0.1875 0.75 0.0625 0.25`. The stub (zero arrays) and the named mutant (mask ignored: colour 1 at pixel 9) still fail.
- 30 m5: fixed: Step 2 says "the five mutants `blur-scale`, `blur-sign`, `blur-stale` (forces the gate to 1), `blur-depth`, `blur-sky`, with the `ValueError` for any other name".
- 30 m6: fixed: the answer key says "the unit tests pass `near = 1`, as do the rehearsals of ticket 37; the export and the MBL-1 rehearsal of this ticket 0.05". The MBL-1 rehearsal of ticket 30 itself runs with `near` 0.05.
