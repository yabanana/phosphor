```json plan-ticket
{
 "id": "53b",
 "title": "No live tool asks for the metalfx denoiser",
 "epic": "R3",
 "kind": "runner",
 "roadmap": [],
 "blocked_by": [
  {"id":"98","why":"the tool register must exist before a runner is deleted, and its check proves nothing else is orphaned"}
 ],
 "needs": ["owner"],
 "decisions": ["D01","D08"],
 "lane": "reflections",
 "size_waiver": "Nine files, three of them deleted; the ninth is the existing test of the preset, which gains one assertion.",
 "owns": ["tools/metalfx_denoise_fixture_check.py","tools/f13_f14_check.py","tools/harvest_f13_f14_pipelines.sh","tools/f17_presets.py","tools/test_f17_presets.py","tests/test_metalfx_fixture_runner.py","tests/test_native_radiometry_policy.py","tests/test_f13_f14_roles.py","tests/CMakeLists.txt"],
 "shares": ["tests/CMakeLists.txt"],
 "anchors": [
  {"file":"tools/f13_f14_check.py","find":"def evaluate_sdk_policy(case,lighting):","why":"the rule that judges the removed mode"},
  {"file":"tools/f17_presets.py","find":"\"denoised\": SCENE + LIT","why":"a live preset that passes the value"},
  {"file":"tools/harvest_f13_f14_pipelines.sh","find":"denoised-request) flags=","why":"the harvest mode that requests the adapter's pipelines"},
  {"file":"tests/CMakeLists.txt","find":"NAME f13_metalfx_fixture_runner","why":"registration of the runner's test"},
  {"file":"tests/CMakeLists.txt","find":"NAME f13_native_radiometry_policy","why":"registration of the policy test"}
 ],
 "tests": [
  {"id":"rf.53b.presets_request_custom","level":"L1","mutant":"leave metalfx in the denoised preset: the option read from the preset is not custom"}
 ],
 "gates": [],
 "state": "draft"
}
```

## Classification
- Finding: L09-06. Severity S3 · priority P3.
- Nature: contract change for the check tools; the renderer does not change.
- Certainty: read from the source.

## Objective
Every tool that is still run works on a binary without the native denoiser.

## Evidence
- `tools/f17_presets.py:26` and `tools/harvest_f13_f14_pipelines.sh:26` pass `--lighting-denoise metalfx`. `tools/f13_f14_check.py:261-263` adds a case for it and `:454-481` judges it.
- In the product the value already runs the custom denoiser (`src/app/engine.cpp:2087`), so replacing it with `custom` asks for the same work.
- `tools/metalfx_denoise_fixture_check.py` (583 lines) starts the fixture that ticket 53 removes. Its test (250 lines) uses recorded data only, so it would stay green without its program.

## Contracts
- `f13_f14_check.py` keeps every other case with the same name, flags and role.
- Harvest mode `denoised-request` also covers brute-force lighting with DDGI. That coverage stays; only the denoiser value changes.
- Presets keep their names `native`, `temporal` and `denoised`: F17 rows use them.
- Recorded manifests and evidence under `docs/` and `tools/f16_battery/` are not rewritten.

## Solution
- Replace the value with `custom` in the preset and in the harvest mode. Both already pass `--post` explicitly (`f17_presets.py:21`, `harvest_f13_f14_pipelines.sh:33`), which `custom` does not imply.
- Remove the policy case, `evaluate_sdk_policy`, the `--sdk-policy` option and the `sdk_policy` argument of `make_cases`.
- Delete the fixture runner, its test and the policy test.

Rejected:
- Moving the runner to an archive directory: a tool without its program cannot be checked. Git keeps it.
- Changing the F16 battery rows: they are the record of a closed phase.

## Removable
- 583 lines of runner, 250 and 32 lines of tests, 1 case, 1 rule, 1 option, 2 CTest entries.

## Callers, dependencies, risks
- `tests/test_f13_f14_roles.py:15` calls `make_cases` with the policy argument: update the call.
- A frozen manifest that holds the `metalfx-fallback` case can no longer be replayed. The written policy `docs/implementation/F13-RADIOMETRY-POLICY.md` stays.
- The presets file belongs to F17: step 2 waits for D01. Steps 1 and 3 do not.
- Ticket 53 comes after this one: it refuses the value and removes the four pipeline records.

## Metrics
| Live tools that pass the value | Today | Target |
|---|---|---|
| Presets, harvest, F13/F14 check | 3 | 0 |

## Steps
### Step 1 — F13/F14 check
- **Do:** remove the case, the rule, the option and the argument, and update the call in `tests/test_f13_f14_roles.py`; delete the policy test and its CTest line.
- **Red:** none: the role tests characterise the remaining cases.
- **Green:** the role tests pass.
- **Stop if:** another case name, flag or role changes.
### Step 2 — Preset and harvest
- **Do:** add one assertion to `test_03c_denoised_row_never_asks_for_the_temporal_scaler` in `tools/test_f17_presets.py`; change both values to `custom`.
- **Red:** `rf.53b.presets_request_custom` reads `metalfx`.
- **Green:** the test passes; `bash -n` accepts the script.
- **Stop if:** F17 is not integrated, or an open F17 gate compares the option text of the row.
### Step 3 — Fixture runner
- **Do:** delete the runner, its test and the CTest line; drop its entry in `tools/phase_tools.json` if ticket 98 wrote one.
- **Green:** the full CTest run and `python3 -I tools/phase_tools.py` pass.
- **Stop if:** the register reports a tool that only the deleted files reached and that has no recorded status.

## Verification
- CPU only: the preset test, the Python suites, the register check. Device: none; ticket 53 compares the images.

## Done when
- `python3 -I tests/test_f13_f14_roles.py` and the CTest entry of `tools/test_f17_presets.py` exit 0.
- `grep -n "metalfx" tools/f17_presets.py tools/harvest_f13_f14_pipelines.sh tools/f13_f14_check.py` prints nothing.
- The full CTest run passes.

## Rollback
Revert the three commits in reverse order.

## Out of scope
- `tools/f16_reactive_check.py`, `tools/f16_check.py` and the F16 battery files that name the mode: historical, status recorded by ticket 98.
- `bench/metalfx_denoised/`: removed with the other closed experiments (last revision `635f0134`).

## Cold-read answer key
- Files touched: the nine in `owns`, three of them deleted; possibly one entry of the register of ticket 98.
- First red test: `rf.53b.presets_request_custom` fails because the preset still holds `metalfx`.
- Command that proves the ticket is written: the full CTest run.
- Stops: another case changes; F17 not integrated; a tool becomes an orphan.
