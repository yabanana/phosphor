# Brief 38c1 report (runner side of 38c) - status: written (ready script GREEN at 630a99577a)

Base 4a486083. Slot f16-slot-D, branch f16/38c1.

## Steps and commits
- Step 0 (no commit): all four engine anchors found (decal_validation.cpp:54 and :234 `decal-footprint-vc`; launch_options_f16.cpp:358 `no-overflow`; bench_report.cpp:259 `unapplied_overflow_frames_total`; engine_f16_decals.cpp:64 and :130 `DECAL_CORRUPT_NO_OVERFLOW`). The control's log line was not re-searched (not parsed; the fake prints the text of the brief).
- Step 1 red: 4bc44885 (tests/f16/38c1.cmake, tools/test_f16_decal_overflow.py P1-P3 + P7, inert stub). `--red` recorded "1 failing tests" at 4bc4488515.
- Step 2 backend, wrapper, P1-P6: 0028e71f.
- Step 3 key module, item 10, P7: 630a9957.
- Step 4: this report.

## Red failures (dev run of the test at the red commit)
1. P1/P2: `AssertionError: judge None, expected 'hdr'` / `judge/mode None/None`.
2. P3: `AttributeError: module 'f16_decal_overflow' does not have the attribute 'mode_of'`.
3. P7: `AssertionError: tools/f16_keys/38c.py is not loaded by f16_check.load_registry`.

## Green counts
- `test_f16_decal_overflow.py`: 33 tests OK. `test_f16_decal_check.py` OK. ctest of the 16 registry consumers (the brief's regex): 16/16 passed.
- Ready script: lint, tidy, build, ctest release, ctest asan, shaders syntax check: GREEN.

## Deviations
- `plan()` returns extra fields (`pairs`, `native`, `snap`, `overflow_runs`, `lobe_guide`, `control`); `judge` returns `(exit, list_of_reasons)` and `run_rig` joins them.
- The Apple9 byte-identity result is under `summary["signals"]["apple9-identity"]` (no extra top-level key); summary also has `control_discriminates` under the control, as the decal backend.
- Control run order follows the brief (both M runs, then both O-noov runs).
- Red stub `main` returns 3 and imports nothing. Tests P1-P3 helper uses `check()` (explicit AssertionError).
- Item 10: the two test rows (lines 126-127 of test_f16_decal_check.py) now use `OVERFLOW_ARGS + " --debug-decals-corrupt no-overflow"`; line count unchanged.

## Not sure
- tools/f16_decal_overflow.py `roi()`: lit `valid` uses guide-albedo only (as the brief), so a lit `hdr` pixel that is 0 (shadowed) is not excluded (brief R7 says the same).
- Test harness uses 64 x 32 images so a footprint and its capture band stay below 10 % of the pixels.
- Rule breaks: none known (no pipes, redirections or heredocs; only the allowed command forms).

## Orchestrator device commands as implemented
`zsh tools/f16_decal_overflow_check.sh BINARY OUTDIR RIG [--control no-overflow]`; runner keys `dec-overflow/rig=<rig>` for DEC6_RIGS (`no-overflow` control inside each), then `--only` per key of tools/f16_keys/38c.py and `decal-footprint-overflow-undecorated`. Process counts: 12 per lit rig, 6 unlit, 10/2 pair, 4 temporal and control (budget 270 s = dc.BUDGET_SECONDS).

## Needs the GPU
Every key on the device (DEC-6 on the four rigs and its control, the 13 acceptance keys, path matrix), run times against the budget, real engine logs and reports, the activation pair (R12), the O-run lobe-guide exit behaviour.

## Ready script output
```
f16_ticket_ready 38c1: GREEN at 630a99577a
```
