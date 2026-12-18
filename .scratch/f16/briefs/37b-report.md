# Brief 37b report

Status: written (ready script GREEN at 6aeab55f0d).

## Steps
- Step 0: the frozen items matched the base. `DECALS check frame` has the two formats in `src/renderer/decal_mask.cpp` (`formatDecalCheck`, `formatDecalAbsent`). `decal-mask-appear` is in `src/testbench/decal_validation.cpp`. `tests/f16/37.cmake` exists. The report keys are in `src/diagnostics/bench_report.cpp:252-262`. The `PIPELINES` line format is in `src/pipeline/pipeline_registry.cpp:22-26`.
- Step 1, red: 25df2223. It adds the registration in `tests/f16/37.cmake` (appended), the full test (56 cases), the inert backend and the wrapper. `python3 -I tools/f16_ticket_ready.py 37b --red` recorded "1 failing tests at 25df22236d". The in-process unittest run at that commit ended `FAILED (failures=62, errors=15)`.
- Step 2, backend: 70ae3ddb. It writes `tools/f16_decal_mask_check.py` (command, verdicts, crash rule, `summary.json`). During this step I fixed a bug in my own test helper (`run_good` passed `checks` twice); no case was weakened.
- Step 3, keys: 6aeab55f. It adds `tools/f16_keys/37b.py` with the twelve keys; only `decal-mask-64` has the control `mask`. Unittest result: `Ran 56 tests ... OK`.
- Step 4: the ready script ran once, after the keys commit, and ended "GREEN at 6aeab55f0d". This report is committed afterwards.

## Deviations
- The wrapper `tools/f16_decal_mask_check.sh` was committed in the red commit, not in step 2. This makes the static wrapper test pass in red. Red is still recorded failing through the verdict and registry cases.
- Judge result: `judge` returns `(verdict, reason, info)`, where `info` feeds `summary.json`. The brief did not fix its signature.
- Control run: a control run that exits 0 with all PASS lines gives verdict 0 (non-discriminating). Exit 1 with no FAIL line gives 3 (generic rule).
- Rule breach: I ran the ready script and the first unittest/git commands with a `cd <slot>;` prefix, and piped output through `tail`. The ready script needs the slot as its working directory. All edits stayed inside the slot.
- No GPU process, `MTL_*` variable, network, push or inline interpreter was used.

## Unsure
- `tools/f16_decal_mask_check.py`, `gate_reasons`: for `appear-nosync` the "later lines PASS" rule is enforced through "every FAIL line is a reason" and "last line is PASS". An `absent` line after a PASS is caught by the absent-prefix rule.
- I assumed `report.json` is a JSON object. A valid-JSON non-object report crashes `judge`, and the crash rule turns that into verdict 3.

## Needs the GPU
- Every key on a real build and its verdict.
- The `mask` control's FAIL lines with outside-band > 0 and exit 1.
- That the runner and the backend's `summary.json` work together on a real run.
- The validation-layer part of the no-sync activation (the orchestrator's `MTL_DEBUG_LAYER=1` run).

## Ready output
```
f16_ticket_ready: lint, tidy, build f16-writer, build f16-writer-asan, ctest release, ctest asan, shaders
f16_ticket_ready 37b: GREEN at 6aeab55f0d
```
