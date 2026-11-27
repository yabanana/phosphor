# 14b1 report: status BLOCKED

## Step 0 (no commit)
All anchors found (lines drifted slightly after 40 merged; no stop). `1e03a4e1` is an ancestor of HEAD. 14b and 15a1 are NOT merged (log tip 7b86268e). Doctest: `litScenarios()` loop at :776, `CHECK(withScene == 65)` at :790. 04.py placeholder at :80; `14b.py` and `f16_vc_assets` absent.

## Steps and commits
- Step 1 red: 55885dff. Doctests `F16 14b1*`: 3 cases failed (R4 `REQUIRE( 0 == 4 )`; R5 and R6 threw "Unknown transparency validation scenario: lit-features-alpha1" / "lit-textured-alpha1"). Python test failed with `ModuleNotFoundError: No module named 'f16_vc_assets'`. `f16_ticket_ready.py 14b1 --red`: "recorded 2 failing tests at 55885dff9e".
- Step 2 tools (G1, G2, M1, K1): written and committed in the WIP commit (see below). `test_f16_keys_14b.py`: 27 tests OK.
- Step 3 bench (B2 real bodies): NOT done (blocked at step 2).
- Step 4: NOT done.

## Block (binding stop rule: a registry consumer fails with the new module)
`ctest -L python`: 38 of 39 pass; `f16_keys_14a_python` FAILS at `tools/test_f16_keys_14a.py:87`:
`self.assertEqual(table["LIT-1"]["keys"], ["lit-grid"])` gives `['lit-grid', 'vc-lit-blend'] != ['lit-grid']`.
Cause: the brief's K1 puts `vc-lit-blend` on gate LIT-1 (the brief itself says LIT-1 = `lit-grid` + `vc-lit-blend`). 14a1's test pins the old list. `tools/test_f16_keys_14a.py` is outside the allow list, is covered by gate 14B1-PRODUCERS-UNCHANGED (git diff vs base must be empty), and is not in `allow_test_change`. Fix needed from the orchestrator: allow one-line change of `tools/test_f16_keys_14a.py:87` to `["lit-grid", "vc-lit-blend"]` (and drop that file from the PRODUCERS-UNCHANGED list), then step 3 and 4 can proceed.

## Not sure of
Nothing else; Python hashes, mask counts (188356, 37948/35996, 172584/163364, 248480/235356) and the exact capture line all matched the brief.

## State at hand-off
Inert stubs of `litVariantScenarios()` / `litChecker()` are still in `src/testbench/transparency_validation.cpp` (B2 parts (a)-(h) not applied); header B1 done. Doctests R4-R6 therefore still fail; the count line reads 74. Ready script (green) not run. No rule broken; no GPU process run.

## Orchestrator device commands / needs the GPU
Unchanged from the brief (final battery after 14b merge); nothing was run.
