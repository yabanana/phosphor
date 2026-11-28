# Report brief 16b (runner side of ticket 16)

Status: written. The ready script is GREEN at 158608693d.

## Steps and commits
- Step 0: no commit. Every anchor matched (`withScene == 121` at :794, 25b's `rasterScenarios()` line at :780, `sed -n 781p` prints `    size_t withScene = 0;`, `roomCasters` found, no `gi-room` name anywhere, no `16.py`, no `gi_room_patches` / `lit3`). 16's report matches the brief's assumptions (bindings, `gi-normal` bit set under the corrupt option).
- Step 1, red: bbed7de3 (B4's four cases, `tools/test_f16_keys_16.py`, `tests/f16/16b.cmake`, `16.py` with its keys and a stub `lit3_pair`, stubs in `f16_lit_compare.py`, header constants / enum / `giRoomScenarios()` declaration, the .cpp stub returning an empty span, count 132 and the bench line). `--red` recorded 2 failing tests (`phosphor_tests`, `f16_keys_16_python`) at bbed7de35c.
- Step 2: 1d2be067 (B1 rigs, B2 metric and CLI choice, B3 `lit3_pair`, R4 adjustment below).
- Step 2b: 15860869 (`constexpr` on the two doctest row tables: the first ready run failed clang-tidy `bugprone-throwing-static-initialization` on `kGiWalls` / `kGiPatches`, nothing else).
- Step 3: this report.

## Red failures
- `phosphor_tests`: 18 failed CHECK/REQUIRE lines in the release log. Messages: `test_transparency_validation.cpp:791: CHECK( (validScenario(key.scene) || ParticleValidation::validScenario(key.scene)) ) is NOT correct!` (repeated for the gi-room keys); `:796: CHECK( runnerBases == benchBases ) is NOT correct!`; and the 16b R1 to R3 checks over the empty list.
- `f16_keys_16_python`: ERROR `test_f_a_candidate_over_the_gate_fails`, ERROR `test_f_a_noisy_reference_fails_and_names_the_frame_and_ray_counts`, ERROR `test_d_the_erosion_rule_would_void_the_tilted_patches`, FAIL `test_f_a_control_equal_to_the_candidate_blocks_the_run`, FAIL `test_f_a_missing_capture_names_the_key_to_select` (`{'pass': False, 'reason': 'stub', ...}`), FAIL `test_f_the_pair_passes_and_its_control_fails_the_gate`.
- Note: the ready script's `red-16b.json` records only test names, not output; the counts and messages above are read from `build/f16-ready/ctest-release.log`.

## Green counts
- Doctests, the brief's filter plus `F16 16b*`: exit 0 (no failing case). 
- Python: 16b 16 tests OK; 14a 17, 14b 27, 15a 14, 15b 9, all OK.
- Ready script: lint, tidy, build, ctest release and asan, macOS shader syntax check all passed (GREEN).

## Numbers
Brief's (d) values all within the brief's ranges (the test asserts the ranges: masks 3060-3090 / 1665-1695, roi 3015-3045 / 1520-1550, kept >= 0.98 for P1 and 0.905-0.92 for P2 / P3, erosion of P2 keeps < 0.9). I did not print exact counts. R3 values (n.L, n.(camera - c), top y) pass within the brief's tolerances (doctest R3 green).

## Deviations
1. R4, the `gi-normal` with `--gi off` case: with `--gi-grid 16x8x16` present, the launcher refuses first with "GI volume controls require --gi" (`launch_options.cpp:1413`), not with "requires --gi" of the corrupt option (`launch_options_f16.cpp:234`; the message there is "--debug-transparency-corrupt gi-normal requires --gi"). The test now checks both: the full arg list is refused with "GI volume controls require --gi", and with `--gi-grid 16x8x16` dropped the refusal contains "--debug-transparency-corrupt gi-normal requires --gi". Both substrings contain the brief's "requires --gi"-style text; the brief's literal substring "requires --gi" does not occur in the first message ("require --gi").
2. Step 2b: an extra commit for clang-tidy (not in the brief).
3. The key module's `GI_EXTRA` constant is defined but the key lines spell the tokens out (as the brief says), so it is unused by code.

## Not sure about
- `tools/f16_lit_compare.py` `gi_room_patches` allocates (720, 1280, 3) float arrays four times per patch for the corner rule; fine on CPU, slow-ish only in the test (all Python tests run in seconds).

## Needs the GPU
Everything in the brief's "What you cannot check": the nine captures, LIT-3 on both pairs and the control, forced Apple9, the analytic vs engine projection, the 18a share.

## Plan-mode output (gi-room@gi, last lines trimmed to the capture options)
Every capture line has `--rt on --shadows off --lighting clustered --gi ddgi --gi-grid 16x8x16 --gi-rays 64 --frames 256 --lighting-seed 1|2 --atmosphere off --fog off --clouds off --capture-linear-frame 255`; the seed-2 line has `--lighting-seed 2`; the control line has `--debug-transparency-corrupt gi-normal`. The @rt keys replace `--shadows off` with `--shadows rt` (asserted in the Python test, case b).

## Ready output
```
f16_ticket_ready 16b: GREEN at 158608693d
```
