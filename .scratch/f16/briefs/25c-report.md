# Report of brief 25c

Status: written (ready script GREEN at 7ec2d75d).

## Commits
- 4f809a68 red tests (class `Residues25c`, `mock` import).
- 318659f9 restore the `HERE = ...` line: my first import edit dropped one space (`HERE =pathlib`), which made the file non-append-only and made `--red` refuse ("scope: 1 scope problem"). Fixed, then `--red` recorded 1 failing test (f16_raster_reference_python) at 318659f9.
- 7ec2d75d code (C1).
- report commit (this file).

## Steps
0. Step 0 checks passed (empty diff since d3a1daba, lines 66-67 present, `gates.pyr1` as stated).
1. Red run of the test file: exactly the four C1 cases failed (`test_pyr1_numbers_come_from_the_threshold_file` `(6, 0.03125, 3)` vs 1; `test_compare_counts_texels` 3 vs 1; `test_missing_pyr1_gate_is_refused` "Refusal not raised"; `test_cli_label_follows_the_threshold` label `above_2^-10`/count 3). The C2 and C3 cases passed on the merged tool (24 tests, 4 failures).
2. C1 code: `FLOOR`/`PYR_THRESHOLD` deleted; `THRESHOLDS_PATH`, `pyr1_gate()` (Refusal EXIT_USAGE naming `gates.pyr1`), `threshold_label()`, `relative_difference(engine, twin, floor)`, `compare_chain(..., gate=None)` counting texels, `command_pyramid` and S1 note use the computed label, docstring and classifying comment updated. Test file: 24 tests OK; `test_f16_pyramid_check.py`: 54 tests OK; selftest PASS (exit 0); `selftest --control coverage-ignored`: `S11 FAIL`, exit 1.
3. Ready script GREEN at 7ec2d75d (lint, tidy, builds, ctest release and asan, shader syntax check).

## Numbers the new tests check (all reproduced, none relaxed)
Thresholds: row 6 `(6, 0.03125, 1)`; relative 0.03125 -> count 0; relative 0.015625 -> count 1; floor 4.0 -> max_rel 0.00390625; level 0 `(0, 0.03125, 1)`; CLI lines `above_2^-11=1`, `above_0.0009=1`, `above_2^-10=1`, `texels=1`.
Depth: 166 columns x 110 rows = 18260 pixels; cross-check value <= 1e-6; control (a) value/721.5 within 1e-5 of 1; control (b) value within 1e-5 of 1.0. (I did not print the measured values; the asserts passed.)
Orientation: 798 mask pixels (reference, plain, mirrored, inward control), dropped 0, max |dt| <= 1e-5, min signed normal dot >= 0.999; inward-normal control median |dt| > 0.1.
S1 note now: "box control 539 texels above 2^-10 on level 1" (was elements 1617).

## Deviations
None in code. One process slip: the whitespace edit above, fixed in 318659f9 (extra commit).

## Not sure of
Measured values of C2/C3 (1.36e-7, 9.4e-7, 0.53 ...) were not independently printed, only asserted.

## Frozen for 25b, 26, 27, 27b, 28, 29
`pyramid SRC.pfm --out DIR` (`level<k>.pfm`); `pyramid --compare DIR` (rows, exit 0; fewer than two levels or no usable `gates.pyr1` -> 2; level lines `level k: max_rel=... above_<label>=N texels=W*H`); `render SNAPSHOT --specular-ms on|off --out DIR [--opaque PFM] [--depth PFM] [--control NAME ...] [--threads N]` -> `render.pfm`, `mask.pfm`, `roi.pfm`, `unrefracted.pfm`, `report.json` (`caster`, `specular_ms`, `controls`, `width`, `height`, `mask_pixels`, `roi_pixels`, `dropped_pixels`, `unrefracted_pixels`; glass: `mean_layer_transmittance`; `--depth`: `depth_cross_check_max_relative`); `selftest [--control NAME] [--only S1,..]`; exit codes 10-17 and 2; the nine `CONTROLS`; functions `source_level`, `reduce_level`, `level_sizes`, `build_pyramid`, `compare_chain(engine_levels, source=None, gate=None)`, `pyr1_gate`, `threshold_label`, `lod_for`, `beer_lambert`, `edge_weight`, `transmitted_weight`, `layer_transmittance`, `sample_pyramid`, `analyse`, `shade`, `scene_from_snapshot`, `AnalyticCaster`, `MitsubaCaster`, `Refusal`.

## What cannot be checked
Depth cross-check on a real `opaque-depth` capture (23b) and the Mitsuba path on a real mirrored export (25b): 27b / 27 in the final battery. The 1280 x 720 render cost (R8): first RAS-1 runs. PYR-1 on engine levels: 23's keys. Nothing here needs the GPU; no GPU process was run.

## Ready output
```
f16_ticket_ready 25c: GREEN at 7ec2d75dae
```
(--red: "recorded 1 failing tests at 318659f9eb")
