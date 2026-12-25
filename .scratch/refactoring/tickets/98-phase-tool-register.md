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
  {"file":"tests/CMakeLists.txt","find":"add_test(NAME fetch_khronos_corpus_python","why":"block of standard-library Python tests where a kept test is registered"}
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
The owner decides once which unreached phase scripts leave the tree.

## Evidence
- Files with the f15 and f16 prefixes are 306 of 430 scripts and 132,431 of 158,931 lines in `tools/`, tests and subdirectories included.
- 181 non-test scripts named `f<phase>_*` sit directly in `tools/` (70,150 lines). Following names from the CMake files, tests, CI, `CLAUDE.md` and `tools/visual_check.sh` reaches all but 26 (3,947 lines):
  - f7, f10, f11: `f7_f8_bench`, `f10_f12_check`, `f10_quality`, `f11_energy_check`;
  - f12: `fixture_regions`, `gi_cost`, `grid_compare`, `oracle_compare`, `oracle_render`, `oracle_texture_check`, `oracle_validate`, `receiver_probe`, `recovery_compare`, `step_snapshot_check`, `thin_compare`, `thin_reference`;
  - f13: `ao_reference`, `sdk_channels_quality`;
  - f15: `coat_emitter_check`, `coat_only_check`, `encoding_check`, `layers_archive`, `layers_timing`, `lobe_guide_coplanar_check`, `module_ab`, `subsurface_emulation`.
- Six more files (418 lines) fall outside that name pattern, and no build file, test or runbook reaches them:
  - named nowhere: `restir_expiry_oracle.py`, `patches/f12-grid-counts-before-fit.patch`;
  - named only in documents: `exact_module_archive.py` (F15 and F16 briefs), `harvest_lighting_pipelines.sh` (`docs/implementation/F10-F12-DELIVERY.md`), `harvest_f13_f14_pipelines.sh` (`HANDOFF.md`, ticket 53b), `stbn_consumer_check.py` (`docs/research/2026-10-07-stbn-consumer-spectrum.md`).
- `layers_archive` in the list above has two users: `tools/f16_gpu_process_set.json` and `tools/test_gpu_lock_runners.py`. Deleting it changes both.
- The two harvest scripts share their body and differ in the mode table, the scene and the merge options. If both stay, one script with two tables saves about 20 lines.
- The search is by name: it can miss a composed name and can count a comment as a use.
- Counterexample to deleting by count: `tools/phase_plan.py` is reached by no build file, but 91 other files cite it.
- `test_f15_encoding_check.py` and `test_f15_chess_subsurface_reference.py` pass when run directly but are not registered.

## Contracts
- D24: without a decision everything stays.
- A deleted script remains recoverable: the document that cites it gets the last revision that contains it.

## Solution
One list, one decision, one commit. The coordinator recounts the list at the working revision, adds the documents that cite each script, and asks the owner which to retire. Retired scripts are deleted with their tests. The tests of kept scripts are registered.

Rejected: a register file with a checker and three tests (the first version of this ticket). It adds a program and a table to maintain and changes no outcome while everything stays. Finding unreached scripts takes one search, which 99 can repeat.

## Removable
At most 32 files and 4,365 lines. The real number depends on the owner.

## Callers, dependencies, risks
- 53b waits for "the register" of this ticket. It needs only the answer for the runner it names, and can carry it itself.
- 02a leaves three readers to this decision: `f10_quality`, `f11_energy_check`, `f15_coat_only_check`.
- Risk: a script is run by hand by a person. Only the owner can say.

## Metrics
- Initial: 32 unreached files, 2 unregistered tests that pass. Target: the number the owner decides; 0 unregistered tests of kept scripts that can run in the test environment.

## Steps
### Step 1 — Register the tests of kept scripts
- **Do:** add the two passing tests to CTest.
- **Red:** `ctest -N` lists neither; with the mutant of `rf.98.kept_test_runs` in a scratch copy the suite stays green.
- **Green:** both are listed and pass, and the mutant fails.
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
- The owner's answer is recorded in D24; without it step 2 stays undone and is reported as such.

## Rollback
Revert the deletion commit.

## Out of scope
- Quality of the tools themselves, and splitting `f16_battery.py`: no ticket. Mandatory reference tests: 01. Battery patches broken by a ticket: that ticket.

## Cold-read answer key
- Files touched: `tests/CMakeLists.txt`; step 2 adds the deletions chosen by the owner.
- First red test: `rf.98.kept_test_runs`: the mutant is not detected because the test is not registered.
- Command: `ctest --test-dir build --output-on-failure`.
- Stops: missing package, script named by a runbook.
