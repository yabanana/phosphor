# 87a — One decal runner, one table of cases, one table of mutants

Second half of 87. The shared helpers (`tools/capture_run.py`, `tests/support/decal_cases.h`) are done.

## Objective and contract
Those of [87](87-decal-tool-pilot.md) and of `../prep/pilota-decal.md`: every defect of its section 2 is still detected, every device case still exists with the same arguments and thresholds.

## Steps
1. Freeze the parent: write the command lines and the verdicts of the six tools against the fake renderer, for every case and every mutant, to a temporary file outside the repository. It is the parity oracle of the next steps.
2. `tools/decal_check.py` with one table of cases and one wrapper replaces the six tools and their wrappers, one family per commit; the commit that moves a family deletes its old tool, its wrapper and its copied test helpers. Update the callers: battery, manifests, sweep, `tests/f16/*.cmake`, documents. No alias with the old names.
3. One fake renderer and one table of mutants in the Python tests. The key tables typed again in the tests go away.
4. C++ tests that read shader or product text: delete one only after a behaviour check kills the same mutant; otherwise keep it once and say why.
5. Merge the decal `tests/f16/*.cmake` files that only differ by names.

## Watch out
`frozenCommand` had the same text in four C++ files with a different `modeArgs` in each: compare values, not text, before you unify.

## Report
Lines before (revision `f8f7df38`) and after, with `.scratch/refactoring/proofs/count_code.py`: tools, Python tests, C++ tests. Say how much came from deleted duplication. The owner uses these numbers to decide about the other families: do not extrapolate.

## Stop if
A verdict differs from the oracle of step 1 and the difference is not one of the four that section 9 of the preparation declares.
