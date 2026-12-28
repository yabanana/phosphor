```json plan-ticket
{
 "id": "98",
 "title": "The unreached phase scripts are kept or deleted once, by owner decision",
 "epic": "R3",
 "kind": "runner",
 "roadmap": [],
 "blocked_by": [],
 "needs": ["owner"],
 "decisions": ["D24"],
 "lane": "tools",
 "owns": ["tests/CMakeLists.txt"],
 "shares": ["tests/CMakeLists.txt"],
 "anchors": [
  {"file":"tests/CMakeLists.txt","find":"foreach(name f15_corpus","why":"list of the standard-library Python tests; one that needs numpy goes to reference_tests"}
 ],
 "tests": [
  {"id":"rf.98.kept_test_runs","level":"L1","mutant":"count differing channels instead of pixels in f15_encoding_check.differing_pixels: the newly registered test fails"}
 ],
 "gates": [],
 "state": "draft"
}
```

## Classification

| Finding | Severity | Priority | Nature | Certainty |
|---|---|---|---|---|
| L12-10 | S3 | P3, not part of the core | deletion after an owner decision | static count; whether a person still uses a script is a hypothesis |

## Objective
The owner decides once which unreached tool files leave the tree.

## Evidence
- The phase scripts are decided. Of the 26 that L12-10 found, D24 kept five and `9aa24cf1` deleted 21; [prep/pulizia.md](../prep/pulizia.md) names both groups and `635f0134` holds them all.
- Eight more files (508 lines) fall outside the name pattern `f<phase>_*` of that search, so the answer does not cover them. No build file, test, other tool or runbook names them:
  - named nowhere: `restir_expiry_oracle.py`, `patches/f12-grid-counts-before-fit.patch`;
  - named only in documents: `exact_module_archive.py` (F15 and F16 briefs), `harvest_lighting_pipelines.sh` (`docs/implementation/F10-F12-DELIVERY.md`), `harvest_f13_f14_pipelines.sh` (`HANDOFF.md`), `stbn_consumer_check.py`, `patches/f12-exact-primitive-receiver.patch` and `patches/f12-reference-mitsuba391.patch` (one note each in `docs/research/`).
- `f15_layers_archive`, one of the five that stay, writes harvests that `exact_module_archive.py` adds to the archive.
- The two harvest scripts share 20 lines and differ in the mode table, the scene and the merge options. If both stay, one script with two tables saves about 20 lines.
- The search is by name: it can miss a composed name and can count a comment as a use.
- Counterexample to deleting by count: `tools/phase_plan.py` is reached by no build file, but 91 other files cite it.
- Three tests pass when run directly but are not registered: `test_f15_encoding_check.py`, `test_f15_chess_subsurface_reference.py` and `test_f15_subsurface_reference.py` (27 s). The last two need numpy or Mitsuba. A fourth, `test_temporal_metric.py`, needs Pillow.

## Contracts
- D24: without a decision everything stays.
- A deleted script remains recoverable: the document that cites it gets the last revision that contains it.

## Solution
One list, one decision, one commit. The coordinator asks the owner which of the eight files to retire. They are deleted with their tests. The tests of kept scripts are registered.

Rejected: a register file with a checker and three tests (the first version of this ticket). It adds a program and a table to maintain and changes no outcome while everything stays. Finding unreached scripts takes one search, which 99 can repeat.

## Removable
At most eight files and 508 lines. The real number depends on the owner.

## Callers, dependencies, risks
- Risk: a script is run by hand by a person. Only the owner can say.

## Metrics
- Initial: eight unreached files, three unregistered tests that pass. Target: the number the owner decides; 0 unregistered tests of kept scripts that can run in the test environment.

## Steps
### Step 1 — Register the tests of kept scripts
- **Do:** add the three passing tests to CTest.
- **Red:** `ctest -N` lists none; with the mutant of `rf.98.kept_test_runs` in a scratch copy the suite stays green.
- **Green:** all are listed and pass, and the mutant fails.
- **Stop if:** a test needs a package that the test environment lacks (`test_temporal_metric.py` needs Pillow).

### Step 2 — Delete what the owner retires
- **Do:** delete the accepted scripts and their tests; add the last revision to the citing document.
- **Red:** not applicable: there is no behaviour to test.
- **Green:** CTest passes and `rg` finds no caller of a deleted name.
- **Stop if:** a runbook, a brief or a battery rule names the script.

## Verification
- CPU only: full CTest. Formal proof and device: not applicable.

## Done when
- `ctest --test-dir build --output-on-failure` exits 0.
- The owner's answer about the eight files is recorded in D24; without it step 2 stays undone and is reported as such.

## Rollback
Revert the deletion commit.

## Out of scope
- Quality of the tools themselves, and splitting `f16_battery.py`: no ticket. Mandatory reference tests: 01. Battery patches broken by a ticket: that ticket.

## Cold-read answer key
- Files touched: `tests/CMakeLists.txt`; step 2 adds the deletions chosen by the owner.
- First red test: `rf.98.kept_test_runs`: the mutant is not detected because the test is not registered.
- Command: `ctest --test-dir build --output-on-failure`.
- Stops: missing package, script named by a runbook.
