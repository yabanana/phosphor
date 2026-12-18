# Brief 11b report

Status: written (ready script GREEN at 5d8a43de7c).

## Steps
- Step 0: brief 11's names found (`transparentUnsortedFrames`, `consumeTransparentOrder`, `latticeQuads`, `LatticeQuadMax`); no `11.py`; line 789 `== 37`; 10b's lines as quoted. The registry re-listing found one consumer not in the brief: `test_f16_decal_overflow.py` (ctest `f16_decal_overflow_python`, 38c1); added to the step-2 ctest regex.
- Step 1 red: a06ce925 (`tests/f16/11b.cmake`, `tools/test_f16_keys_11.py`, cases a-j). `--red` recorded 1 failing test (f16_keys_11_python) at a06ce9257d. Failing messages (uv run of the test: 6 failures, 16 errors, 23 tests):
  1. `FileNotFoundError: .../tools/f16_keys/11.py` (every evaluator / self-check case, setUp)
  2. `AssertionError: 'oit-quads' not found in {...activated...} : oit-quads`
  3. `test_b...: AssertionError: False is not true` (`table["OIT-5"]["active"]`)
- Step 2: 5d8a43de (`tools/f16_keys/11.py` exactly as item 1; item 4 lines in `tools/test_f16_keys_10.py` and `tests/test_transparency_validation.cpp:789`, 37 -> 40). Green: my test 23 of 23; ctest of 16 registry consumers (including f16_keys_11 and f16_decal_overflow) 16 of 16; doctest `F16 04: the bench and the runner registry*` 1 test, 45 assertions passed.
- Step 3: ready script GREEN at 5d8a43de7c; this report committed afterwards.

## Deviations
- Line 789's old comment text differed from the brief's quoted base (no ` ...` ellipsis issue; the count was `== 37` as required); I replaced the whole line with the brief's new text.
- Plan-mode test (e) for `oit-backdrop` asserts state `support` and a capture entry (typed by me, passed).
- No rule broken.

## Not sure
- `tools/test_f16_keys_11.py` case (e) assumes the plan state of `oit-backdrop` is `"support"`; it passed.

## Needs the GPU (item 6)
Every key on a real build and its verdict; OIT-5 p99 and max on `oit-quads` and unsorted_p99 / unsorted_max above 0.5 %; the three captures 0 ULP; `--debug-meshlets 1` on the two rigs, under apple9 and temporal twins, frame lines carrying `| transparent N`, controls failing with `transparent: entry 0 GPU`; `unsorted_frames_total` 0 / 8 on the lattice rigs; `--family apple9` byte identity of the three captures with a scene.

## Orchestrator device commands as implemented
Final battery (1)-(4) of the brief, unchanged: keys `oit-quads`, `oit-quads/order=sorted`, `oit-quads@unsorted`, `oit-quads@same-sequence`, `oit-quads/n=2048@limit`, `oit-quads/n=3000@limit`, `oit-quads@meshlets`, `oit-planes-4@meshlets`, `oit-quads@meshlets-apple9`, `oit-quads@meshlets-temporal`, `oit-backdrop`.

## Residue for 05 (RB3)
05's `declared.unsorted` of `oit-quads/order=sorted` reads the sibling `oit-quads` capture, which is now the sorted generated capture, so it no longer measures an unsorted submission. The unsorted number is `oit-quads@unsorted`'s `unsorted_p99` / `unsorted_max`. 05.py not edited; the ledger decides whether to repoint it.

## Ready output
`f16_ticket_ready 11b: GREEN at 5d8a43de7c` (lint, tidy, builds, ctest release and asan, shaders all ran).
