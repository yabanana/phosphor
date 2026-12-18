# Brief 19c report (runner side of ticket 19 R5: the three lit OVF-1 reruns on the rigs of 15b, 16 and 17, `tools/f16_keys/19c.py`)

Status: written. The ready script is GREEN at 8f2901b61a (scope, tests "no weakening markers", lint, tidy, build x2, ctest release 177/177, ctest asan 1/1, shaders `tools/syntax_check_macos.sh`, hygiene; 714.3 s). Slot B, branch `f16/19c`, base 504e7da592.

## Steps and commits
- Step 0 (no commit): every check passed, no anchor moved. The five merge greps print one commit each (19b 74282748, 15b1 f2b5c5af, 16b f67999ef, 17b e7c84dcd, 44c f7763ebb). `fd '^(19c\.py|test_f16_keys_19c\.py|19c\.cmake)$'` on `tools` and `tests` printed nothing. The ICB-fallback `rg` on `src` printed nothing (R9). `rg -n '"pending:OVF-1:19c"' tools/f16_keys` printed only `19.py:132` (the exact line of the brief). `CSM_EXTRA` `15b.py:29` and `"lit-shadow-half@csm"` `:39`; `GI_EXTRA` `16.py:24` and `"gi-room-half@gi"` `:38`; `FOG_EXTRA` `17.py:33`, `FOG_FOLDER` `:35`, `"fog-pane@fog"` `:43`, `"fog-pane-bg@fog"` `:44`: their tokens are the ones B1 copies. Count line `tests/test_transparency_validation.cpp:805` read `CHECK(withScene == 256);` with the comment ending `the two RAS-6 rows of tools/f16_keys/04.py keep no scene)`. The pinned lines of B4 read as quoted (`test_f16_keys_19.py:164`, `:183-185`; `test_f16_keys_13b.py:146-150`). `ovf_lit` is at `19.py:456-532`, ACTIVATES `:141-143`, the lit OVF-1 keys of 14a / 15a at `:125-130`; the battery selectors exist at the names of the brief (`variant_only` `:789`, `rest` `:799`, `capture_rest` `:803`, `default_partition` `:819`, `check_partition` `:828`, `automatic_keys` `:1741`, `DEFAULT_DERIVED_RIG_KEYS` `:85`, `Invocation` `:318`, `PlanError` `:216`).
- Step 1 red: 30781f07 (`tools/test_f16_keys_19c.py`, `tests/f16/19c.cmake`, the four B4 edits). `--red` recorded "4 failing tests at 30781f0737" (`build/f16-ready/red-19c.json`: `f16_keys_13b_python`, `f16_keys_19_python`, `f16_keys_19c_python`, `phosphor_tests`); no `NOT red`.
- Step 2 keys: 8f2901b6 (`tools/f16_keys/19c.py`, B1 text verbatim). Results below.
- Step 3: ready run GREEN; this report is the last commit.

## Red failures (`build/f16-ready/ctest-release.log` of the `--red` run)
- `phosphor_tests`: 1 doctest case failed (`F16 04: the bench and the runner registry ...`): `tests/test_transparency_validation.cpp:805: ERROR: CHECK( withScene == 264 ) is NOT correct!  values: CHECK( 256 == 264 )`; 1933 cases, 1932 passed.
- `f16_keys_19_python`: `FAILED (failures=1)`, 16 tests: `AssertionError: 'pending' != 'retired'` (`test_a_registry`, `tools/test_f16_keys_19.py:164`).
- `f16_keys_13b_python`: `FAILED (failures=1)`, 19 tests: `AssertionError: False is not true` (`test_a_the_gate_table_has_ovf_1_active_once_19c_retires_its_placeholder`, `tools/test_f16_keys_13b.py:148`).
- `f16_keys_19c_python`: `FAILED (failures=2, errors=14)`, 10 tests (16 subTest-level failures). Three messages: `KeyError: 'lit-shadow-half@csm@ovf'` (`test_c_row_18_selectors`, `test_b_selection_and_folders` as `RegistryError: unknown key 'lit-shadow-half@csm@ovf'`, and every `ovf_run` case, for each of the three keys); `FileNotFoundError: [Errno 2] No such file or directory: '.../tools/f16_keys/19c.py'` (`test_a_flag_sets_follow_the_rigs`, `test_a_module_text`); `AssertionError: Lists differ: [] != ['lit-shadow-half@csm@ovf', 'lit-shadow-half@csm@overflow-opaque', ...]  Second list contains 8 additional elements` (`test_a_registry`); also `AssertionError: 'pending' != 'retired'` (`test_a_without_the_module_the_placeholder_stays_pending`, the with-module tree: no 19c.py there, so the placeholder stays pending).
- Every other ctest passed at red (177 - 4).

## Green counts
- `tools/test_f16_keys_19c.py` through the uv line: 10 tests OK on the first run (Registry 4, CaptureLines 2, Battery 1, OverflowLit 3).
- `test_f16_keys_19.py` 16 OK, `test_f16_keys_15b.py` 9 OK, `test_f16_keys_16.py` 16 OK, `test_f16_keys_17.py` 44 OK, `python3 -I tools/test_f16_keys_13b.py` 19 OK.
- `phosphor_tests -tc="F16 04*,F16 19*"`: 28 cases, 2479 assertions, all passed (after `tools/f16_build.sh f16-writer --target phosphor_tests`, exit 0).
- `ctest --test-dir build/f16-writer -R 'f16_.*_python' -j 4`: 100% tests passed out of 67.
- Ready run: ctest release 177/177 (1 doctest binary + the Python tests), asan 1/1.

## Numbers the tests printed or checked
No test prints. The typed values agreed with the code at the first green run, none retyped: ROI fixture `cover_pixels` 700, `roi_count` 2, `roi_pixels` [300, 300], `frame_mean_abs` 0.001, `lit_mean_abs` 0.002, `background_frame_mean_abs` 0.0 on each of the three keys; one ROI + 0.01 gives `roi_mean_abs[0]` 0.01 with `frame_mean_abs` below 0.002; control ROI + 1.0 gives `control_roi_mean_abs[0]` 1.0 and `fails_gate` True; capture lines: csm frames 128, gi frames 256 (`command_frames` 256), fog frames 128, `command[-4:]` = `--debug-meshlets 1 --debug-meshlets-corrupt count` on all three controls; `select` on each ovf key = [key, rig, control, background]; the row-18 layout (18.1 / 18.2 / 18.3 / 18.4 with `timeout` 900) passes `check_partition`, `select(copy, OVF_KEYS)` is the twelve names of the brief, the control layout with `lit-grid-half@ovf` in 18.4 raises `PlanError` containing `18.4 and 18.2 both select lit-grid-half@ovf`; OVF-1 table = the twelve names, active; runner doctest count 264 (256 + 8).

## Deviations and interpretations (plain facts)
1. No baseline test run before the red commit: step 0 of the brief says "Do not run any test before the red commit", which I followed over the prompt's mention of a baseline run; I did not rebuild `phosphor_tests` before the red commit either (the `--red` script builds it). The first doctest run is the post-keys one above.
2. The brief copy inside the slot does not exist (`.scratch/f16/briefs/19c.md` is only in the phase-f16 worktree); I read the brief there (read-only). The slot copy of ticket 19 has the Orchestrator note at line 7.
3. Test code beyond the brief's text: `test_a_registry` and the other cases keep the brief's assertions (the `preset_dependent` absence is checked for every listed key, as the brief says); `test_a_flag_sets_follow_the_rigs` also checks the csm `--shadow-map-size` through the control's `extra` with a one-occurrence guard (`value()` helper); `test_c_row_18_selectors` builds the layout with a small local function `layout(extra=())` so the control reuses the same layout. No assertion of the brief was dropped or weakened.
4. The B4 (a) edit is two `Edit` calls on line 805 (the count, then the comment's tail) so the long line keeps its text; `git diff -U0` shows only line 805 changed.

## Rule breaches
None known. No GPU process, no `MTL_*`, no push / fetch / pull / `gh`, no `cd`, no heredoc, no redirection, no pipe, no `cp` / `mv` / `rm`, no `sed -i`, no amend, no subagent, no Artifact tool, no `tools/f16_check.py` / `f16_battery.py` / `f16_gates.py` run in any mode (the test only imports and calls `capture_command`, `command_frames`, `select`, `has_capture`, `key_dir`, `load_registry`, `gate_table`, `key_state`, the battery's selectors and `check_partition`). No tool call while a background command ran (I read output files only after each notification). One `Read` of a task output file used a mistyped path (error, no effect). I did not run the orchestrator's gates.

## Not sure of
- `tools/f16_keys/19.py` `_components` (`:435`): runtime on a 1280 x 720 coverage image is unmeasured (19b's open item; the tests use 64 x 48).
- The real ROI counts on the three rigs (estimates in R2: about 1 / 3 / 2 for csm / gi / fog) are untested on real snapshots; `ovf_lit` accepts any count of at least one ROI.
- `tools/test_f16_keys_19c.py` `ovf_run` writes the snapshot of `ovf_fixture()` under the rig's meshlet folder for the fog key too, as 19b does; the fog rig's real snapshot (two panes) is not modelled.
- 46a's fallback partition without `rows.json` puts the three keys in 18.2 (`default_partition`); the brief's layout with 18.4 exists only as test data (the orchestrator writes `rows.json`).

## Frozen for 46
- Module `tools/f16_keys/19c.py`: 8 keys, one line each, in module order (owner `19c`; no `KINDS`; no `preset_dependent`; imports nothing; constants `CSM_EXTRA`, `GI_EXTRA`, `FOG_EXTRA`, `FOG_FOLDER`, `OVERFLOW_OPAQUE`):
  - `lit-shadow-half@csm@ovf` (gate OVF-1, kind `ovf-lit`, threshold `ovf1`, controls `["overflow-opaque"]`, scene `lit-shadow-half`, gated, `own_capture` false, needs `["lit-shadow-half@csm", "lit-shadow-half@csm@overflow-opaque", "lit-shadow-half/bg=1@csm"]`)
  - `lit-shadow-half@csm@overflow-opaque` (support, scene `lit-shadow-half`, extra `CSM_EXTRA` + `--debug-transparency-corrupt overflow-opaque`)
  - `lit-shadow-half/bg=1@csm` (support, scene `lit-shadow-half/bg=1`, extra `CSM_EXTRA`)
  - `gi-room-half@gi@ovf` (same fields, scene `gi-room-half`, needs `["gi-room-half@gi", "gi-room-half@gi@overflow-opaque", "gi-room-half/bg=1@gi"]`)
  - `gi-room-half@gi@overflow-opaque` (support, scene `gi-room-half`, extra `GI_EXTRA` + the control tokens: 256 frames, capture frame 255, no `--debug-lighting`)
  - `gi-room-half/bg=1@gi` (support, scene `gi-room-half/bg=1`, extra `GI_EXTRA`)
  - `fog-pane@fog@ovf` (same fields, scene `fog-pane`, needs `["fog-pane@fog", "fog-pane@fog@overflow-opaque", "fog-pane-bg@fog"]`)
  - `fog-pane@fog@overflow-opaque` (support, scene `fog-pane`, extra `FOG_EXTRA` + the control tokens, `folder_extra` `["--volume-oracle", "oracle", "--export-fog", "fog"]`, `--debug-lighting 1` and `--fog-homogeneous` kept)
- ACTIVATES (4): `pending:OVF-1:19c` (retired), `lit-shadow-half@csm@ovf`, `gi-room-half@gi@ovf`, `fog-pane@fog@ovf`. The five support keys are state `support`.
- OVF-1 gate table: 12 keys, active (13b's five, `cull-classes@ovf`, `vc-unlit-blend/alpha=0.5@ovf`, `lit-grid-half@ovf`, `lit-shadow-half@rt@ovf`, and the three above).
- Battery selectors on the real registry: the three ovf keys are `variant_only` (so in `automatic_keys(...)["18"]`, not in `rest`; `own_capture` false keeps them out of `automatic["19"]` and `["22"]`); the five support keys are in `rest` and `capture_rest`.
- Row-18 layout the test checks (the orchestrator's procedure 3 b): 18.1 `rest` without derived keys, 18.2 the other variant-only keys (`variant` `overflow`), 18.3 the nine derived rig keys, 18.4 = the three ovf keys, `variant` `overflow`, `timeout` 900, `--out {CHECK}` like every row-18 invocation; `check_partition` raises nothing; adding `lit-grid-half@ovf` to 18.4 raises `PlanError` "18.4 and 18.2 both select lit-grid-half@ovf".
- Folder names under `@overflow` (`key_dir`: `/`, `:`, `=` become `_`, `@` stays), in `expand` order of 18.4: csm `lit-shadow-half@csm@overflow`, `lit-shadow-half@csm@overflow-opaque@overflow`, `lit-shadow-half_bg_1@csm@overflow`; gi `gi-room-half@gi@overflow`, `gi-room-half@gi@overflow-opaque@overflow`, `gi-room-half_bg_1@gi@overflow`; fog `fog-pane@fog@overflow`, `fog-pane@fog@overflow-opaque@overflow`, `fog-pane-bg@fog@overflow`; evaluation folders (no capture): `lit-shadow-half@csm@ovf@overflow`, `gi-room-half@gi@ovf@overflow`, `fog-pane@fog@ovf@overflow`. The meshlet captures read from 18.1: `lit-shadow-half@csm`, `lit-shadow-half_bg_1@csm`, `gi-room-half@gi`, `gi-room-half_bg_1@gi`, `fog-pane@fog`, `fog-pane-bg@fog`. Fog captures write `<folder>/oracle` and `<folder>/fog`.
- Doctest count `tests/test_transparency_validation.cpp:805`: 264.
- Not mine (orchestrator procedure 3): `tools/f16_battery/19c.json` (`resolves` `["P11"]`), `rows.json` 18.4 and `automatic."18"` (19 -> 22 names), P11 in `pending.json`.

## What needs the GPU (not checked)
Every capture of the three reruns on the device: the meshlet captures in 18.1, the nine forced captures in 18.4 (three of them 256-frame gi-room captures), each key green with its control failing the gate; the real ROI counts and sizes of the three snapshots; the fog captures' `LIGHTING check` and volume oracle lines (`F14 sparse oracle frame N view V: PASS|FAIL`, `src/platform/metal/volume_diagnostics.cpp:144`) staying PASS in overflow frames, the control's included (R6); `meshlets.overflow_frames` = 256 on the gi-room captures; the duration of a forced 256-frame gi-room capture under `--debug-meshlets 1` (never measured; 18.4's `timeout` 900 s per capture is a margin, R8); the runtime of `_components` on a 1280 x 720 coverage image (19b's open item); the rows 19 / 22 captures of the five support keys.

## Ready-script output
```
f16_ticket_ready: 11:45:16 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 11:45:17 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 11:45:58 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 11:45:58 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 11:45:58 ctest release
f16_ticket_ready: 11:50:58 ctest asan
f16_ticket_ready: 11:56:33 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 19c: GREEN at 8f2901b61a
```
(`ready.json`: scope, tests "no weakening markers", lint, tidy, build, build, ctest "deferred to merge: []; base red: []", shaders, hygiene all passed; 714.3 s.) `--red` run: `f16_ticket_ready --red: recorded 4 failing tests at 30781f0737`.
