# Brief 10b report

Status: written (ready script GREEN at edd02845b7).

## Steps
- Step 0: all checks matched (brief 10 names present; five `"owner": "10"` keys in 04.py; no 11.py). Line 789 read `CHECK(withScene == 34); // ... and nine of 31a (...)` (number 34, so +3 = 37).
- Step 1 red: 1d2e9ff0 (`tests/f16/10b.cmake`, `tools/test_f16_keys_10.py`). `--red` recorded 1 failing test at 1d2e9ff0f6. The ready script printed no messages; I ran the test with the uv form: 6 failures and 8 errors. Two messages: `FileNotFoundError: .../tools/f16_keys/10.py` (evaluator cases) and `AssertionError: 'oit-quads@count' not found in {...activated...}` (registry case a); also `AssertionError: False is not true` (case b, OIT-3 inactive).
- Step 2: edd02845 (`tools/f16_keys/10.py` as the brief's item 1, text exact; `tests/test_transparency_validation.cpp:789` count 37). Cases (a)-(j): 14 tests green. ctest of the 12-test consumer regex: 12/12 passed; extra consumer found by the re-listing, `f16_particle_image_check_python`: passed. `phosphor_tests -tc="F16 04: the bench and the runner registry*"`: 1 passed, 42 assertions.
- Step 3: ready script GREEN at edd02845b7 (lint, tidy, builds, ctest release and asan, shader syntax check).

## Deviations
- The ctest regex needed single quotes in zsh (first attempt failed on glob expansion, nothing ran).
- Test (e) and others were typed from the brief; no value had to be changed, no test was weakened.
- No rule broken known to me.

## Unsure
- The `--red` output has no failure messages of its own; the quoted ones come from my own uv run of the same test file at the same state (before 10.py existed).

## Needs the GPU (item 6)
Every key on a real build and its verdict; magenta count == `overflow_pixels_last` == 401 920 on `oit-quads`; the view HDR exactly (1, 0, 1) / (0, 0, 0) in the PFM; `oit-planes-6` / `-8` all magenta and 921 600; `oit-planes-1..4` covered 821 520 / 921 600 / 921 600 / 921 600 and overflow 0; each control failing for its reason; OIT-4 and OIT-5 through 05's kinds; the `--family apple9` byte identity of the three captures.

## Ready output
`f16_ticket_ready 10b: GREEN at edd02845b7`
