# Report brief 45 (cost rigs, f16_costs.py driver, B5 fat magic)

Status: written, ready script GREEN at 0e21b72193 (branch f16/45, base 7d2b7b0d).

## Commits
- a5ce2769 red step (six doctests, test_f16_costs.py, two B5 archive tests, 45.cmake, inert stubs in the bench and f16_costs.py)
- bfef07e1 B1 the rigs in the bench
- bebcae34 B3 the driver and B5 the parser
- 0e21b721 doctest row index without integer division (clang-tidy bugprone-integer-division on two added lines; assertions unchanged)
- this report commit

## Step 0
All checks matched (no cost name in src/testbench, tests, tools; no new file existed; every anchor found once; the watch entry exists; the archive tool and test matched).

## Red
`--red` recorded 3 failing tests at a5ce27691d: f16_archive_metrics_python, f16_costs_python, phosphor_tests. The ready script's red file holds only the names; messages quoted from my own runs of the doctest binary and the archive test at the red commit:
- doctest: `F16 45 C1 ... REQUIRE( names.size() == 6 ) ... values: REQUIRE( 0 == 6 )`; 6 test cases, 6 failed, 27 failed assertions (of 34).
- `F16 45 C2 ... test case THREW exception: Unknown transparency validation scenario: cost-quad64/bg=1` (same for C3, C4).
- `F16 45 C6 ... --material-scenario: unknown scenario` for every cost rig.
- archive: `ValueError: not a 32-bit big-endian fat header (magic 0xcbfebabe)` in test_gpu_fat_magic_of_todays_metal_tt.
(f16_costs_python was recorded failing by the ready script; I did not run it separately at the red commit.)

## Green
- doctest `F16 45*`: 6 cases passed, 2351 assertions; the step-2 filter list (F16 04,11,12,14a1,15a1,16b,22,23,24,25b,33b,45): 176 cases, 58149 assertions, 0 failed.
- test_f16_costs.py 26 tests OK, test_f16_band.py 38 OK, test_f16_archive_metrics.py 18 OK.
- Ready script output: lint, tidy, build release, build asan, ctest release, ctest asan, shaders syntax check, `f16_ticket_ready 45: GREEN at 0e21b72193`. The first full run was RED at tidy (the two integer-division lines above), fixed and rerun.

## Numbers printed by the tests (as computed, all within the brief's tolerances)
C3 pixel rects within 1e-3 px of the typed rects (quad64 (928,508)-(992,572), panes, four panes), pane world z 2.0 / 1.5 / 2.0 / 1.8 / 1.6 / 1.4; coverage: four-panes every pixel 2, pane-2 2, pane-1 1, quad64 4096 pixels once. C4: glass instance at (-1.539601, 1, 2), bounds +-(1.539601, 1.732051), rect (0,0)-(960,1080). C5: 16 emitters, pool 65536 / 1048576 exact, 4 px check in [3.99, 4.01]. No value differed from the brief.

## Plan output
Full `plan` run (build/45-scratch/plan-1, wrote nothing). Row 4 line: `python3 -I tools/f16_band.py run --out <D>/row4/attempt-1 --scene-args <D>/row4/scene-args.txt --statistic p50 --timeout 600 --rest 20 --arm aa=build/release/phosphor,--material-scenario,cost-four-panes/bg=1 --arm a=... --arm b=build/release/phosphor,--material-scenario,cost-four-panes --arm t=build/release/phosphor,--material-scenario,cost-four-panes,--transparency,off --forbid-pass ... --budget-ms 2.8`. Row 6 prints `# row6: pending (ticket 27b): not run`; the rest is as B3 (full text was in the step-3 session output).

## Resolutions applied
R1-R30 as the brief; notable: R2 room ends at z = 1.0, R5 emitter grid and per-emitter rate, R6 arm order aa, a, b, R11 5.memory = median pyramid_bytes (5.transient reported), R12/R28 row 11 filter and >= 27 cases, R13 + B5 two magics, R14 fog off on the temporal arm, R20 smoke without battery rest, R26 f16_band timeout 600 s, R30 attempt index from attempts.json.

## Deviations and uncertainties
1. Memory category keys (B3 "over the category keys of arm b replica 1"): I take the union of the category keys of arm b r1 and arm a r1, because case (e) requires `arm b r1: no memory category 'Scene'` when b r1 lacks Scene; with b-only keys that case cannot pass. src: tools/f16_costs.py `memory_delta`.
2. `evaluate_xcheck` and `evaluate_overflow` take an optional `code` argument (default 0) so the exit code of the single run can be checked; the brief's three-argument call works unchanged.
3. Row 1 `a_arms` = ("base", "cost") (the brief lists none) so that B-type = final for the sha check; no forbids are sent for row 1 (special case in band_argv).
4. `--control` with a non-budget window selected is refused (exit 2); the brief only says budget windows.
5. `run` writes meta.json only when a GPU window is active (CPU-only runs of rows 10/11 write none).
6. Test fixtures use default B frame delta 10.2 / pass p50 0.01 so every default window is met.
7. C5 box-corner check uses a 1e-6 tolerance for y >= 0.2 and |z| <= 0.2 (float 0.6f - 0.4f).
8. `std::floor(float(k) / 4.0f)` replaces the integer-division row index in the doctest (tidy).
9. Unsure: tools/f16_costs.py `summary_text` format details beyond the brief (reported lines, A/A lines) are my own layout.

## Needs the GPU
Everything on the device (rigs rendering, archive coverage of the rigs, timings, smoke gates, controls on real reports, dump-graph labels, forced-overflow log, floor archive header). No GPU process, no `f16_costs.py run`, no rule breach that I know of (the doctest binary and Python tests only; one `plan` run).
