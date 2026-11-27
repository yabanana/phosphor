# Report 15a1 (runner side of ticket 15a)

Status: written (the ready script output is in the final message; it is run after this commit so the report does not change the recorded HEAD).

## Steps and commits
- Step 0: all anchors found (072b2155 ancestor, count 74 at :791, bench line :777, no lit-shadow name, no 15a.py, no shadow_rig/lit2/dilate).
- Step 1 red: 8dc9e382 (`--red` recorded 2 failing tests: phosphor_tests, f16_keys_15a_python).
- Step 2 code: b4b90e11 (B1, B2, B3).
- Step 3: this report.

## Verification (no GPU)
- `phosphor_tests -tc="F16 04*,F16 06*,F16 11*,F16 12*,F16 14a1*,F16 14b1*,F16 15a1*,F16 22*,F16 23*,F16 24*"`: 155 test cases, 12847 assertions, all passed.
- `test_f16_keys_15a.py` 14 tests OK; `test_f16_keys_14a.py` 17 OK; `test_f16_keys_14b.py` 27 OK.
- Red-run failure messages were not read by me (the ready script only records the count).

## Deviation (needs the orchestrator's decision)
- B5 (a) says `gate_table(...)["LIT-2"]` is active with keys `["lit-shadow@rt"]`. With `pending:LIT-2:15b` still pending (the same item of B5 (a) demands it), `gate_table` lists both keys (order: `pending:LIT-2:15b`, `lit-shadow@rt`) and `active` is False (all listed keys must be active). I asserted `sorted(keys) == ["lit-shadow@rt", "pending:LIT-2:15b"]` and `active` False, with a comment. The test failed with the brief's literal assertion (`False is not true`) before this change. The row becomes active when 15b lands. tools/test_f16_keys_15a.py:93-98.

## Values computed (all within the brief's tolerances; tests pass)
- R3 extents and centres (ticket values, tolerance 0.002) and the mirrored-sun tolerance check: passed in R3.
- (d): the five rig pixels, the kept fraction in [0.95, 0.96], shadowed share in [6 %, 8 %], dilate 25: passed. I did not print the exact values.

## Plan-mode capture lines
All six keys plan with `build/release/phosphor --scene procedural --bench 2 --material-scenario <scene> --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting legacy ... --frames 128 --lighting-seed 1 --specular-ms on --atmosphere off --fog off --clouds off ... --capture-linear-frame 127 --export-reference-frame 127`:
| key | scene | difference |
|---|---|---|
| lit-shadow-opaque@rt | lit-shadow-opaque | frame 127 |
| lit-shadow-opaque-f126@rt | lit-shadow-opaque | frames 126 / 126 |
| lit-shadow-alpha1@rt | lit-shadow-alpha1 | frame 127 |
| lit-shadow-alpha1@rt@visibility | lit-shadow-alpha1 | plus `--debug-transparency-corrupt visibility` |
| lit-shadow@rt | lit-shadow-alpha1 | no capture of its own (lit2-pair over the four above) |
| lit-shadow-half@rt | lit-shadow-half | frame 127 |

## Needs the GPU (orchestrator, after 15a is merged)
`python3 -I tools/f16_check.py ... --only lit-shadow@rt` and `--family apple9 --only lit-shadow@rt` (brief 15a procedure item 1): captures, LIT-2 p99 <= 1 %, max <= 3 %, kept fraction >= 0.9, noise below a third of the gate, the visibility control, the penumbra inside the 2-pixel band.

## Rules
No rule broken. The count line and bench-set line were edited as `allow_test_change` lists (74 -> 80, comment extended, one inserted line).
