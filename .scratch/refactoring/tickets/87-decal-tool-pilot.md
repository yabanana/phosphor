# 87 — One runner and one case table for the decal device checks

Pilot of D27 (owner decision, 2026-12-22: try the decal family, then decide about the rest with real numbers).

## Objective
The decal family keeps every defect it can detect today with one shared runner, one table of cases and no copied helper.

## Contract
Follow `../prep/pilota-decal.md`: section 2 lists what each check detects, sections 3 to 5 the target structure and the replacements. Those lists are the acceptance criteria:
- every defect of section 2 is still detected: a table of mutants, run against the fake renderer, gives the same verdict with the parent tools and with the new ones;
- every device case that the parent commands can run still exists, with the same arguments and thresholds;
- a C++ test that reads shader or product text is deleted only after a behaviour check detects the same mutant. A text pin that no behaviour check can replace stays, once, and says why.

## Steps
1. Shared runner (`tools/capture_run.py`) and the fake renderer. Prove verdict parity on the prototype family (shade), then move the other tools one commit at a time; delete each old tool in the commit that replaces it.
2. Python tests: one table of mutants. The key tables typed again in the tests go away.
3. C++ tests of the family (`tests/test_decal_*.cpp`): shared rigs in `tests/support/`, then the text pins, one file per commit.

## Report
Count the lines before and after with `.scratch/refactoring/proofs/count_code.py`, separately for tools, Python tests and C++ tests. State which part of the reduction came from deleted duplication and which from denser code. Do not extrapolate to other families.

## Out of scope
Product code, shaders, other families, thresholds. `tools/f16_blend_ray.py` may import the shared runner only if that deletes its copy.
