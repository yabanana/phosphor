```json plan-ticket
{
 "id": "75b",
 "title": "The transparency bench parses its scenario once and builds each family separately",
 "epic": "R4",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"75","why":"the catalogue becomes the only outside caller of the scenario lookup, and both tickets edit CMakeLists.txt"}
 ],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "testbench",
 "owns": ["src/testbench/transparency_validation.h","src/testbench/transparency_validation.cpp","src/testbench/material_class_fixtures.h","src/testbench/material_class_fixtures.cpp","src/renderer/material_class_export.h","src/renderer/material_class_export.cpp","tests/test_transparency_validation.cpp","tests/test_material_classes.cpp","tools/class_manifest/class_manifest.cpp","CMakeLists.txt","tests/CMakeLists.txt"],
 "shares": ["tests/test_transparency_validation.cpp","src/testbench/transparency_validation.h","src/testbench/transparency_validation.cpp","tests/test_material_classes.cpp","CMakeLists.txt","tests/CMakeLists.txt"],
 "size_waiver": "five of the eleven files only follow the move of four functions (include lines and source lists); class_manifest.cpp is a program that links the engine core and must change with the header it includes",
 "anchors": [
  {"file":"src/testbench/transparency_validation.cpp","find":"struct Parsed {","why":"intermediate structure to remove"},
  {"file":"src/testbench/transparency_validation.cpp","find":"Parsed parse(std::string_view scenario) {","why":"parser that will fill the specification directly"},
  {"file":"src/testbench/transparency_validation.cpp","find":"const TransparencyScenarioSpec s = spec(scenario_);","why":"repeated parsing at the head of setup"},
  {"file":"src/testbench/transparency_validation.cpp","find":"void TransparencyValidation::setup(ECS& ecs, GpuScene& scene, TextureManager& textures) {","why":"function to divide by family"},
  {"file":"src/testbench/transparency_validation.h","find":"    std::string scenario_, name_;","why":"member replaced by the stored specification"},
  {"file":"src/renderer/material_class_export.cpp","find":"SceneEntry exportFixtureScene(std::string_view family, std::string_view scenario) {","why":"function that builds benches inside src/renderer"}
 ],
 "tests": [
  {"id":"rf.75b.spec_table","level":"L1","mutant":"drop the assignment of mirror in the raster branch: the row of a raster name with /mirror=1 differs"},
  {"id":"rf.75b.refused_fields","level":"L1","mutant":"accept /late=1 together with /blend=1: a name that must be refused gets a specification"},
  {"id":"rf.75b.parsed_once","level":"L1","mutant":"store the specification of the base name without its fields: ras-volume-toggle/state=blend then reports a toggle target and accepts a toggle period"}
 ],
 "gates": [
  {"id":"RF75b-1","level":"L3","metric":"differing pixels, parent revision versus candidate, one capture per scene family of the bench","threshold":"0","control":"the same comparison between a rig and its /bg=1 form: more than 0 differing pixels"}
 ],
 "state": "draft"
}
```

## Classification

| Finding | Severity | Priority | Nature | Certainty |
|---|---|---|---|---|
| L12-04 (parsing, structure of the bench) | S3 | P2 | behaviour-preserving (steps 1–3) | deduced from the source |
| L12-06 (`renderer` depends on the benches) | S3 | P2 | behaviour-preserving (step 4) | deduced from the source |

## Objective
`TransparencyValidation` holds one parsed specification, and each scene family is one function.

## Evidence
- `src/testbench/transparency_validation.cpp:145-177`: `Parsed` holds the fields of a name. `parse` (:321-756) fills it and `spec` (:1287-1446) copies it field by field into `TransparencyScenarioSpec`. A new field must be added in three places.
- `spec(scenario_)` parses the string again in the constructor (:1204, :1208), `setup` (:1713), `update` (:2800-2909), `getDefaultCamera` (:3080-3099) and `scriptedCamera` (:3105). `update` and `scriptedCamera` run every frame.
- `setup` (:1696-2753, 1058 lines) is a chain of twelve family branches that return early, followed by the plane and quad scenes.
- `src/renderer/material_class_export.cpp:7-10` includes four benches and builds them (:51-71). The engine needs only `entryFromStore` from that file (`src/app/engine.cpp:1974`).

## Contracts
- The accepted names, the refused combinations and every value of the specification stay the same.
- Creation order of materials, meshes and entities stays the same: it fixes the slot order, which is the tie order of the transparent sort.
- The order of the family tests stays: `clip-blend-orbit` is also a `paneRoom` scene, `ras-dispersion` also a `rasterVolume` scene.
- An unknown name throws `std::invalid_argument` with the present text.
- `class_manifest` writes the same files.

## Solution
1. The parser returns the specification: `std::optional<TransparencyScenarioSpec> parseScenario(std::string_view)`. Each family branch reads its fields and sets its values in the same place. `validScenario` is `has_value()`; `spec` throws when empty.
2. The constructor stores `const TransparencyScenarioSpec spec_`, as `DecalValidation` already does. `spec_.name` replaces `scenario_`.
3. `setup` keeps the reset, the shared mesh and the ordered dispatch. Each branch becomes a private function, for example `setupRoute(RigScene&)`. `RigScene` holds the ECS, the GPU scene, the texture manager and the shared mesh, and offers the present `instance` lambda as a method.
4. The four fixture functions move to `src/testbench/material_class_fixtures.{h,cpp}`; `entryFromStore` stays in `src/renderer`.

Rejected: one class per family. The benches share update, teardown, listing and camera code, and callers would need a second factory.

Rejected: a table of field descriptors. Most fields have their own combination rules, so the table would need a function per row.

## Removable
`Parsed` (33 lines) and the copy code in `spec`; the member `scenario_`; four `testbench` includes in `src/renderer`. Total lines: not quantified before the work.

## Callers, dependencies, risks
- `TransparencyValidation::spec`, `validScenario` and the constants are used by about twenty test files; their signatures do not change.
- Last user of the dump of 03 together with 90a: whichever is merged second deletes the dump case.
- Risk: `Parsed.base` may view the caller's string. The stored specification must hold only views of constants, as `stableBase` ensures today.
- Risk: `ScopedTestEnvironment` changes the accepted names through a global. The stored value is fixed at construction.

## Metrics
- Initial: 2 structures for one name; `setup` 1058 lines; 4 `testbench` includes in `src/renderer`.
- Target: 1 structure; `setup` holds only reset, dispatch and shared objects; 0 includes. Record complexity with `./phosphor quality diff --base <sha>`.

## Steps
### Step 1 — Freeze the specification
- **Do:** in `tests/test_transparency_validation.cpp`, add the literal rows and refused combinations that the present cases miss. Extend the name list of the dump of 03 with every ordered pair of fields per base, and every triple on `route-toggle`.
- **Red:** `rf.75b.spec_table` fails while its new expected rows are empty.
- **Green:** the rows pass on the parent revision; two dumps of it are equal.
- **Stop if:** a specification depends on anything but the name and the test environment.

### Step 2 — Fill the specification in the parser
- **Do:** add `parseScenario` as a stub that returns no value, switch `spec` and `validScenario` to it, then move the families one by one; delete `Parsed`. Store `spec_` and replace every `spec(scenario_)`.
- **Red:** with the stub, `rf.75b.spec_table` reports the first valid name as refused.
- **Green:** rows and dump equal to the parent revision; `rf.75b.refused_fields` and `rf.75b.parsed_once` pass.
- **Stop if:** a stored view refers to the input string (run the test under ASan).

### Step 3 — Divide `setup` by family
- **Do:** move one branch per commit into its function, without changing statements.
- **Red:** swapping two creations in a scratch copy changes the scene dump of 03.
- **Green:** the scene dump is equal after every commit.
- **Stop if:** a branch reads a local variable of another branch.

### Step 4 — Move the bench-based export
- **Do:** move the four functions, update the two callers and the source list.
- **Red:** `rg "testbench/" src/renderer/material_class_export.cpp` finds four lines before the move.
- **Green:** it finds none; `class_manifest export` writes identical files in the parent revision and the candidate.
- **Stop if:** the engine turns out to use a moved function.

## Verification
- Regression: the three `rf.75b` cases, the dump of 03 against the parent revision, `test_material_classes.cpp`.
- Formal: the parsers of the parent revision and of the candidate are compared exhaustively on the finite set of step 1. Longer field sequences on other bases, and counts `/n=N` outside the samples, are not covered by that claim.
- CPU: full suite and `metal_syntax_check`. Device, by the coordinator: RF75b-1.

## Done when
- `ctest --test-dir build --output-on-failure` exits 0 and `cmake --build build --target metal_syntax_check` succeeds.
- `rg "struct Parsed|spec\(scenario_\)" src/testbench/transparency_validation.cpp` finds nothing.
- The coordinator records RF75b-1.

## Rollback
Step 4 reverts alone. Step 3 reverts commit by commit. Revert step 2 only after step 3.

## Out of scope
- Family list and environment lookup: 75. Bench hooks: not promoted.
- Removing `ScopedTestEnvironment`, and moving the parser to its own file: follow-up of this ticket.

## Cold-read answer key
- Files touched: the eleven owned files.
- First red test: `rf.75b.spec_table` fails because its expected rows are empty.
- Command that proves the ticket is written: `ctest --test-dir build --output-on-failure`.
- Stops: view of the input string, branch that shares locals, different dump.
