# Report 38b3 (runner side of 38b1)

Status: written (the ready script is GREEN at c2f26e554b; see "Ready script (final)" at the end).

## Commits (on f16/38b3, history not rewritten)
| sha / subject | what |
|---|---|
| b8c15fc3 | step 1 red (registration, both tests, inert stubs); `--red` recorded 2 failing tests at b8c15fc37e |
| b7cb1502 `WIP (blocked)` | reference implemented; stopped at the 0.5 % bound |
| e84fed6d | blocked report |
| `38b3: reference validation (b) uses the lattice bound (D1)...` | D1; `tools/test_f16_reference_decal.py` green (13 cases) |
| `38b3: 37's appear-nosync rig runs 600 frames (the decal site pipelines compile cold)` | D2 |
| `38b3: backend, wrapper and the key module 38b1 ...` | step 3 + 4 |
| this report | final |

## D1: the four footprints (stage camera 1280x720, rig `footprint`, through `decal_validate_areas`)
| footprint | count N | area A | perimeter P | slack P/2+1 | |N-A| | in bound |
|---|---|---|---|---|---|---|
| D1 floor | 18333 | 18337.09 | 605.02 | 303.51 | 4.09 | yes |
| D2 wall | 11817 | 11906.61 | 438.06 | 220.03 | 89.61 (0.753 % of A) | yes |
| D3 floor | 2516 | 2469.84 | 261.93 | 131.97 | 46.16 (1.869 %) | yes |
| D3 wall | 7521 | 7527.43 | 351.85 | 176.92 | 6.43 | yes |

Control 1 (box scaled 1.05 rasterised, judged against the unscaled polygons): D1 20273 / 18337.09 (diff 1935.91 > 303.51), D2 13081 / 11906.61 (1174.39 > 220.03), D3 floor 2752 / 2469.84 (282.16 > 131.97), D3 wall 8327 / 7527.43 (799.57 > 176.92): violates on all four. Control 2 (rectangle [10.25,110.75]x[20.25,80.75]): N 6161, A 6080.25, P 322, slack 162 inside; grown by 2 px: N 6825, difference 744.75 violates. D2 wall and D3 floor |N-A| exceed 0.5 % of their areas (typed record test). Degenerate polygons (the away rig): no entries, count 0. `summary.json` of the reference and the backend carry count, area, perimeter, slack, ok per footprint.

## D2
`tools/f16_decal_mask_check.py`: `appear-nosync` is `--warmup 64 --frames 536 --no-pipeline-archive`; `total_frames("appear-nosync")` = 600 (the frame-count and absent-prefix checks use it). The backend has ONE renderer timeout for all rigs (`TIMEOUT_SECONDS = 240`, a constant, no per-rig value): I left it unchanged. `tools/test_f16_decal_mask_check.py`: `TOTAL["appear-nosync"]` = 600, the expected command, the other nosync cases moved to 600 frames, new case `test_nosync_400_absent_frames_then_pass_lines_to_599_is_met` (met, absent frames 0..399). `tools/f16_keys/37b.py` unchanged. 57 tests pass (`python3 -I`).

## Steps
2. Reference: `decal_read_camera`, `decal_rig`, `decal_footprint_polygon`, `decal_reference`, `decal_validate_areas`, `decal_polygon_metrics`, `decal_lattice_check`, subparser and dispatch (writes `decal.npz`, `summary.json`; exit 0 / 1 / 2); the 05 code is untouched except the usage line, the subparser and the dispatch branch.
3. `tools/f16_decal_check.py` (rig table of the brief, commands, judges, controls, crash rule: any exception, a failed `summary.json` write included, is verdict 3 with one stderr line carrying both reasons), `tools/f16_decal_check.sh` (not executable).
4. `tools/f16_keys/38b1.py`: 31 keys (34 owned by 38b1 with the three retired placeholders). `ctest -R "f16_(check|keys_31a|reference|pyramid_check|decal_mask_check|guide_capture_check|particle_check|decal_check|reference_decal)_python"`: 9 of 9 passed (backend test 53 cases, 22 s).

## Deviations / interpretations
- `box-scaled` judged on max-abs only (the scaled reference is self-consistent, validation (b) cannot discriminate): confirmed by D1, commented at the control.
- Command option order: base, mode, extras, capture tail (the brief does not fix the place of the extras); run names and snapshot folder `<run>-snap` are mine (the test pins them).
- Summary has two extra keys: `identical` (byte comparisons) and `control_discriminates`.
- A control run must still pass the per-run validity rules (count_last, deferred).

## Ready script
`python3 -I tools/f16_ticket_ready.py 38b3 --repo SLOT` was run once at the final code commit and ended `RED at scope (writer-violation): 5 scope problem(s)`, all in `tools/test_f16_decal_mask_check.py` lines 33, 63, 331-332, 335, 339 ("existing test lines changed outside allow_test_change"): exactly the D2 edits (frame counts 128 to 600 in an existing rig line, `TOTAL`, three existing nosync cases). The brief's JSON has no `allow_test_change` entry for that file. These edits are required by D2 and are not weakenings (frame counts changed, no assertion removed). I did not re-run the ready script (it needs the brief change first; the tree after that stage was not run, lint, tidy, builds, ctest and shaders did not execute because the scope check stops first).

## Not sure of
- `tools/f16_decal_check.py` `judge_inactive` takes run names (a leftover `hasattr(r, "name")` guard); behaviour is tested.
- The reference's miss pixels are zeros (the brief says only "stage values outside every box").

## What needs the GPU
Every key on a real build and its verdict; the controls failing for their reason; the runner, `summary.json` and the 270 s budget on real runs (largest rigs run 10 renderer processes); the reference's camera against a real snapshot (and whether the engine creates the `--export-reference` folder itself: the backend removes a stale one and never creates it); the readiness commands without `--pipeline-sync`; that 600 frames of `appear-nosync` make the cold decal pipelines final.

## Ready script (final)
scope: resolved by the brief's allow_test_change (D2). The earlier RED scope run described above is superseded. `python3 -I tools/f16_ticket_ready.py 38b3 --repo SLOT` at c2f26e554b (no code or test change since), output as printed:

```
f16_ticket_ready: 19:22:23 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 19:22:23 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 19:22:23 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 19:22:24 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 19:22:24 ctest release
f16_ticket_ready: 19:26:16 ctest asan
f16_ticket_ready: 19:31:03 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 38b3: GREEN at c2f26e554b
```

## Rules
No GPU process, no push / fetch / pull / `gh`, no `kill`, `sudo`, `chmod`, `sed -i`, no heredoc or here-string, no inline interpreter code; files written with Write / Edit only. Commands run: git add / commit / log / status, rg, the two uv test runs, `python3 -I` for the mask-check test, the ctest line above, the ready script (`--red` once, green stage once).
