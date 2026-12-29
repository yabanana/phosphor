```json plan-ticket
{
 "id": "03",
 "title": "Comparable dump of every validation scenario",
 "epic": "R0",
 "kind": "harness",
 "roadmap": [],
 "blocked_by": [],
 "needs": [],
 "decisions": [],
 "lane": "testbench",
 "owns": ["tests/test_scenario_contracts.cpp","tests/CMakeLists.txt"],
 "shares": ["tests/CMakeLists.txt"],
 "anchors": [
  {"file":"src/testbench/testbench.cpp","find":"if(TerrainFixture::validScenario(params.materialScenario))","why":"head of the family chain whose result is dumped"},
  {"file":"src/testbench/material_validation.cpp","find":"float MaterialValidation::environmentRadiance(std::string_view scenario) {","why":"environment lookup across families"}
 ],
 "tests": [
  {"id":"rf.03.one_family","level":"L1","mutant":"make DecalValidation::validScenario accept a particle name: two families claim one scenario"},
  {"id":"rf.03.dump_sees_order","level":"L1","mutant":"sort the dumped instances by position: swapping the creation of two panes no longer changes the dump"}
 ],
 "gates": [],
 "state": "draft"
}
```

## Classification

| Finding | Severity | Priority | Nature | Certainty |
|---|---|---|---|---|
| L12-04, L12-06 (precondition only) | S3 | P1 (gate for 75, 75b and 90a) | test only, no product change | deduced from the source |

## Objective
Two revisions can be compared scenario by scenario on the CPU, exactly.

## Evidence
- `src/testbench/testbench.cpp:66-74` selects one of nine families by the order of `validScenario` calls; `src/core/launch_options.cpp:717` repeats the list.
- `src/testbench/material_validation.cpp:878-888` repeats it for the environment radiance and returns 0 for two families through its last line.
- `src/testbench/transparency_validation.cpp:3079-3101` derives the camera by parsing the name again.
- Tests exist per family. The review found none that covers all families together, so an order or fallback error between families could pass.

## Contracts
- Scenario names are public: runners, references and thresholds use them. Fields after `/` are part of the name.
- The accepted language is larger than the listed names. The dump covers an explicit finite list and prints its size.
- Scenes that need external assets (chess glTF, unpacked terrain sets) dump name, family, camera and environment only, and are listed as such.

## Solution
One doctest file and one mechanism. When `PHOSPHOR_SCENARIO_DUMP` names a directory, it writes one text file per name: family, environment, toggle target, camera, and the scene from `extractFrameScene` and `extractLights` in creation order, floats as hexadecimal. Transparency names also dump the fields of their specification. Base and candidate dump on the same machine; `diff -r` is the verdict.

The names are the union of the family lists, plus one accepted and one refused example per `/` field. A literal count per family guards against a silent shrink.

Rejected: a committed table with tolerances. It is a second mechanism for the same parity, it needs an update at every intended change, and it cannot see a one-bit difference.

## Removable
The dump case itself, once its last user (75b or 90a) is merged. `rf.03.one_family` stays.

## Callers, dependencies, risks
- Users: 75, 75b, 90a. Option outcomes belong to 04, which already lists accepted and refused lines per rule.
- Risk: a defect of the base is reproduced, not detected. This is parity, not correctness.
- Risk: maths libraries differ between hosts, so dumps of two machines must not be compared.

## Metrics
- Initial: no cross-family comparison. Target: every listed name dumped; the test prints the number.

## Steps
### Step 1 — Prove that families do not overlap
- **Do:** collect the names and count how many of the nine `validScenario` functions accept each.
- **Red:** in a scratch copy where one family also accepts a name of another, the count is 2.
- **Green:** every name has exactly one family; every refused example has none.
- **Stop if:** a real name is accepted by two families. Factory order then matters and 75 must keep it explicitly.

### Step 2 — Add the dump
- **Do:** build each bench through `createTestBench` with the recording texture manager and write the file.
- **Red:** `rf.03.dump_sees_order` builds two scenes that differ only in creation order; with a stub that writes the counts alone, the two texts are equal.
- **Green:** the texts differ; two runs of the same binary give identical directories.
- **Stop if:** two runs differ: the scene is not deterministic and that must be explained first.

## Verification
- Regression: the two `rf.03` cases with their mutants in a scratch copy.
- Formal: disjointness is checked exhaustively on the finite list, not on the whole accepted language.
- CPU: full `phosphor_tests` on both hosts. Device: none. The dump says nothing about pixels.

## Done when
- `ctest --test-dir build -R phosphor_tests --output-on-failure` exits 0 on macOS and Linux.
- Two dumps of the base binary compare equal with `diff -r`.

## Rollback
Delete the test file and its line. 75, 75b and 90a then lose their precondition.

## Out of scope
- Option parity: 04. Scenario code: 75, 75b. Images: 07.

## Cold-read answer key
- Files touched: the two owned files.
- First red test: `rf.03.dump_sees_order` fails because the stub writes counts only.
- Command: `ctest --test-dir build -R phosphor_tests --output-on-failure`.
- Stops: overlapping families, non-deterministic scene.
