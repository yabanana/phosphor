```json plan-ticket
{
 "id": "93",
 "title": "One guide to extend Phosphor and diagnose a regression, checked against the code",
 "epic": "R5",
 "kind": "harness",
 "roadmap": [],
 "blocked_by": [],
 "needs": [],
 "decisions": [],
 "lane": "scene-api",
 "owns": ["docs/EXTENDING.md","docs/RENDERER.md","README.md","tools/docs_check.py","tools/test_docs_check.py","tests/CMakeLists.txt","tests/test_material_extension_pack.cpp"],
 "shares": ["tests/CMakeLists.txt","tests/test_material_extension_pack.cpp"],
 "anchors": [
  {"file":"README.md","find":"| Area | Current state |","why":"status table that stops at F14"},
  {"file":"docs/RENDERER.md","find":"tools/         apple-sdk-stubs for Linux syntax checks, bench_all.sh","why":"layout map: tools described by 2 of 405 entries"},
  {"file":"docs/RENDERER.md","find":"The owner direction of 2026-11-10 continues with F15 and then F16.","why":"presents integrated phases as future work"},
  {"file":"tests/CMakeLists.txt","find":"    add_test(NAME f15_corpus_python","why":"pattern for a standard-library Python test"},
  {"file":"tests/test_material_extension_pack.cpp","find":"TEST_CASE(\"extension records: feature flags are the feature mask shifted by 8\") {","why":"the feature completeness test goes next to it"},
  {"file":"src/renderer/material_class_manifest.h","find":"inline constexpr u32 kFeatureCount = 9; // MaterialFeature values 0..8 (renderer/material_description.h)","why":"a second feature count and name table, compared by the test; not edited"}],
 "tests": [
  {"id":"rf.93.unknown_option_is_refused","level":"L1","mutant":"return no problem for an option missing from the parser: the fixture page citing --no-such-option passes"},
  {"id":"rf.93.missing_module_is_refused","level":"L1","mutant":"skip the src directory comparison: a map without rendergraph passes"},
  {"id":"rf.93.real_documents_are_clean","level":"L1","mutant":"delete the diagnostics line from the layout map of docs/RENDERER.md: one problem is reported"},
  {"id":"rf.93.every_material_feature_is_complete","level":"L1","mutant":"rename kLobeNames[4] to iridescent: the name comparison fails for feature 4"}],
 "gates": [],
 "state": "draft"
}
```
## Classification
- L14-10 · S3 · P2 · documentation correction (nature: bugfix of false statements) · certainty: empirical (parser, tree and git history compared).
- L14-08 option A · S3 · P2 · behaviour-preserving: a guide and a completeness test · certainty: empirical (history of the iridescence feature).

## Objective
A developer who does not know the project can add a scene, a pass, a material feature or a pipeline, and locate a regression, from one page that a test keeps true.

## Evidence
- `README.md:39-46`: the status table stops at F14. The F15 materials and the F16 transparency, particles and decals are missing, although the F16 merge 9d7b1f53 is in the history.
- `docs/RENDERER.md:226` announces F15 and F16; line 29 of the same file says F15 is implemented and lines 109-112 document F16 options.
- `docs/RENDERER.md:195-213`: the map omits `src/rendergraph`, `src/pipeline` and `src/diagnostics`.
- No public page explains how to add a scene, a pass or a pipeline. `variant_check.sh`, `archive_check.sh`, `--dump-graph` and `perf_table.py` appear in none of README, RENDERER and CONTRIBUTING. The rule "compare only captures of the same mode" exists only in `CLAUDE.md`.
- Cost of one feature (iridescence): product commit 2984182c touches 14 files (+311/-47), of which 7 shaders, 3 host files and 4 tests; two archive updates (436021f4, 1c06a130); fixtures bad269fe; reference 85cd8072. The packer and the loader were ready, so this is a minimum.
- Attempted refutation: every engine option cited by the three pages exists in the parser. The check starts green on that point.

## Contracts
- English, short sentences, commands that run from the repository root. No history of tickets in the guide.
- `docs/ROADMAP.md` stays the only owner of task status; README and RENDERER summarise and link it. State facts of integration, not acceptance: F16 is integrated and its timing acceptance is open.
- `tools/docs_check.py` uses the Python standard library and reads files only.
- The guide describes the code as it is at delivery. Tickets that change a path described there (70, 75, 76, 91) update their paragraph.

## Solution
`docs/EXTENDING.md`, six sections:
1. **Scene:** `TestBench` subclass, enum value, name, factory case, `CMakeLists.txt`; rules: call `updateMatrix()` after a TRS change, `setVisible(true)`, meshes only in `setup`, mutable access marks a change.
2. **Pass:** module with `addToGraph`, declared accesses with exact stages, version in the graph key, a call in `Engine::buildFrameGraph`; check with `--dump-graph` and `--debug-graph-transients`.
3. **Material feature:** the ordered list of the iridescence case: enum and GPU bit, description and validation, packer, support table, class name, BSDF, transport (reflections, probes, DI), loader, fixture, independent reference, archive.
4. **Pipeline:** kernel, request by name, layout, archive. A changed kernel body needs no harvest; a new name, constant or state does, with the app on a GPU (`tools/harvest_pipelines.sh`).
5. **Which test for which change:** a table from changed area to CPU suite, syntax check and device check.
6. **Diagnose a regression**, in this order: reference from the good revision with the same build type, flags and validation setting; `tools/visual_check.sh`; the alternative path with the same image (`--gpu-driven off`, `--geometry-path`, `--pipeline-sync`); the self-check of the module; `--dump-graph`; capture of one pass. State the known noise: Debug and Release differ by 1 pixel (bench 1), runs with and without validation by 9 pixels (bench 6).

`tools/docs_check.py` reports: (a) an option in the pages that is neither in the string literals of `src/core/launch_options*` nor in a short explicit list of options of other programs; (b) a directory of `src/` missing from the map; (c) a cited `tools/...` path that does not exist.

Rejected:
- Generating the option reference from the parser: ticket 76 creates the table that makes this simple.
- Generating pipeline descriptors from the variant declarations (L14-08 option B): it would replace a list harvested from real state. It needs a comparison of the two sets first.

## Removable
The false status rows and the paragraph on future F15 and F16. No code.

## Callers, dependencies, risks
- No product code changes. `tests/CMakeLists.txt` is shared with every ticket that registers a test.
- Risk: the guide ages. The check catches names, not explanations: each path therefore cites the function to read, not a line.
- Risk: a text scan treats options of `ctest`, `cmake` or `git` as ours. Today these are `--build`, `--target`, `--test-dir`, `--update`, `--version`, `--short` and `--output-on-failure`.

## Metrics
- `src/` directories missing from the map: 3 of 10 → 0. Extension paths documented: 0 of 4 → 4. Engine options cited but unknown: 0 → 0, now enforced.
- Measure again with `python3 -I tools/docs_check.py`.

## Steps
### Step 1 — The checker
- **Do:** write `tools/docs_check.py` (function `problems(root)` returning a list, exit 1 if not empty) and its unit test with temporary trees; register the test and the check of the real tree in `tests/CMakeLists.txt` like `f15_corpus_python`.
- **Red:** with `problems` returning an empty list, the two fixture tests fail. Once it is implemented, `rf.93.real_documents_are_clean` fails with three missing directories: `diagnostics`, `pipeline`, `rendergraph`.
- **Green:** the fixture tests pass; the real tree is still red until Step 2.
- **Stop if:** an option cited in the pages is refused and is not in the list above.

### Step 2 — Correct README and RENDERER
- **Do:** complete the map, describe `tools/` by purpose, add status rows for F15 and F16 with links to `docs/F15_HANDOFF.md` and `docs/F16_HANDOFF.md`, remove the sentence on future phases.
- **Red:** the failing real-tree test of Step 1.
- **Green:** `python3 -I tools/docs_check.py` exits 0.
- **Stop if:** a status statement cannot be traced to the roadmap or a handoff.

### Step 3 — Feature completeness test
- **Do:** for every `MaterialFeature` value check: `featureName` is not `unknown` and equals `matclass::kLobeNames`; `kFeatureCount == MATERIAL_FEATURE_COUNT`; the entry of `currentSupportTable()` has a non-empty approximation when it is Approximated; a description with only that feature active sets exactly that bit in `featureMask`.
- **Red:** the test describes current code and is green at once; prove it with the mutant and record the failing output.
- **Green:** nine features pass.
- **Stop if:** a feature fails on unmodified code. Report it as a finding for ticket 29.

### Step 4 — The guide
- **Do:** write `docs/EXTENDING.md` and link it from README and CONTRIBUTING-facing text in RENDERER. Follow each path in the source while writing.
- **Red:** add the page to the checked list first: the check fails because the file is missing.
- **Green:** the check exits 0.
- **Stop if:** a path needs a step that you cannot find in the source.

## Verification
- CPU: the checker, its tests, the feature test. No formal proof and no device check.
- Reading test: a reader who has only the page lists the files to touch for a new scene; compare with `src/testbench/testbench.cpp`, `testbench.h` and `CMakeLists.txt`.

## Done when
1. `python3 -I tools/test_docs_check.py` and `python3 -I tools/docs_check.py` exit 0.
2. `ctest --test-dir build --output-on-failure` exits 0, with the two new tests listed by `ctest -N`.

## Rollback
Revert the commits; nothing depends on them. Keep Step 2 if only the checker is rejected.

## Out of scope
- **Follow-up of this ticket:** move `HANDOFF.md` and `HANDOFF-REVIEW-CORRECTIONS.md` from the root to `docs/implementation` and fix the citation in `F13-F14-TESTER-HANDOFF.md`.
- Phase tools in `tools/`: ticket 98. Graph key rule: ticket 70. Support report content: ticket 29.

## Cold-read answer key
- Files touched: three pages, the checker and its test, `tests/CMakeLists.txt`, one C++ test file.
- First red test: `rf.93.unknown_option_is_refused` fails because the stub finds no problem.
- Command that proves the ticket is written: `python3 -I tools/docs_check.py`.
- Stops: an unknown option in the current pages; a feature that is incomplete today.
