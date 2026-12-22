```json plan-ticket
{
 "id": "75",
 "title": "One catalogue answers what a validation scenario is",
 "epic": "R4",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"03","why":"its dump is the only cross-family check that names, cameras, environments and scenes stay identical"}
 ],
 "needs": [],
 "decisions": [],
 "lane": "testbench",
 "owns": ["src/testbench/scenario_catalogue.h","src/testbench/scenario_catalogue.cpp","src/testbench/testbench.cpp","src/testbench/material_validation.h","src/testbench/material_validation.cpp","src/testbench/terrain_fixture.cpp","src/testbench/stress_test.cpp","src/core/launch_options.cpp","src/core/launch_options_f16.h","src/core/launch_options_f16.cpp","src/app/engine.cpp","CMakeLists.txt","tests/test_scenario_contracts.cpp"],
 "shares": ["src/testbench/testbench.cpp","src/testbench/material_validation.h","src/testbench/material_validation.cpp","src/testbench/terrain_fixture.cpp","src/testbench/stress_test.cpp","src/core/launch_options.cpp","src/core/launch_options_f16.h","src/core/launch_options_f16.cpp","src/app/engine.cpp","CMakeLists.txt","tests/test_scenario_contracts.cpp"],
 "size_waiver": "the three copies of the family list must be replaced together; engine.cpp, CMakeLists.txt, terrain_fixture.cpp and stress_test.cpp change by a few lines each",
 "anchors": [
  {"file":"src/testbench/testbench.cpp","find":"if(TerrainFixture::validScenario(params.materialScenario))","why":"first copy of the family list"},
  {"file":"src/core/launch_options.cpp","find":"if(!MaterialValidation::validScenario(*v)&&!TransmissionValidation::validScenario(*v)","why":"second copy"},
  {"file":"src/testbench/material_validation.cpp","find":"float MaterialValidation::environmentRadiance(std::string_view scenario) {","why":"third copy"},
  {"file":"src/app/engine.cpp","find":"const float L=MaterialValidation::environmentRadiance(options.materialScene);","why":"engine caller of the third copy"}
 ],
 "tests": [
  {"id":"rf.75.catalogue_matches_factory","level":"L1","mutant":"swap the families of two names in the catalogue: the created bench has another type"},
  {"id":"rf.75.environment","level":"L1","mutant":"return the material default for a transmissive-shadow name instead of 0: the environment row differs"}
 ],
 "gates": [],
 "state": "draft"
}
```

## Classification

| Finding | Severity | Priority | Nature | Certainty |
|---|---|---|---|---|
| L12-06 (family list in three places) | S3 | P2 | behaviour-preserving (steps 1–2) | deduced from the source |
| L12-11 (unused code) | S4 | P3 | behaviour-preserving (step 3) | deduced from the source |

## Objective
The factory, the option parser and the engine ask one module what a scenario name means.

## Evidence
- Factory: `src/testbench/testbench.cpp:66-74`, a chain of `validScenario` calls with an order.
- Parser: `src/core/launch_options.cpp:717` repeats the chain; `:1479-1488` asks four concrete classes for toggle targets, specular grid and environment. The file includes ten `testbench` headers (`:5-14`), `launch_options_f16.cpp` three more (`:8-10`).
- Environment: `MaterialValidation::environmentRadiance` (`material_validation.cpp:878-888`) forwards to six sibling classes; `engine.cpp:110` calls it for every family.
- Unused: `layerUvScale` (`terrain_fixture.cpp:409`), an empty loop (`stress_test.cpp:31-35`).

## Contracts
- Every name, field and error text stays as it is. 03 dumps a finite list and 04 covers the parser.
- Families without a declared environment keep the value 0.
- An unknown name is refused before the window opens; constructing a bench with one still throws `std::invalid_argument`.

## Solution
`src/testbench/scenario_catalogue.h`:

```cpp
enum class ScenarioFamily : u8 { None, Terrain, Chess, Transmission, Transparency, Particle, Decal, TransmissiveShadow, GlassReceiver, Material };
struct ScenarioFacts { ScenarioFamily family; float environment; bool toggles; bool specularGrid; };
ScenarioFacts materialScenario(std::string_view name);   // family None when unknown
std::unique_ptr<TestBench> createMaterialScenario(const TestBenchParams& params);
```

The implementation is the only file with the family chain. The benches keep their own parsers.

Rejected: a registration table filled by each bench (static initialisation order, for nine families known at compile time); one common spec structure (the families share only the four facts).

## Removable
- Two of the three copies of the family list, and `MaterialValidation::environmentRadiance` as a hub.
- Thirteen `testbench` includes in `src/core`, replaced by one per file.
- `isTransparencyBenchScenario`, `isParticleBenchScenario`, `isDecalBenchScenario` where the facts replace them; `layerUvScale` and the empty loop. Lines: not quantified before the work.

## Callers, dependencies, risks
- Callers: factory, two parser files, `declaredEnvironment` in the engine, and tests that call `MaterialValidation::environmentRadiance` for names of other families (for example `test_chess_fixture.cpp:104`, `test_opaque_pyramid.cpp:719`). Those tests must move to the catalogue in the same commit.
- 77 moves the parser out of `src/core` and needs the single include. 91 builds on `testbench.h` and does not depend on the enum.
- Risk: `transparencyToggleAccepted` keeps its own list of toggle rigs (`launch_options_f16.cpp:311-320`). The catalogue must report the target, not replace that rule.

## Metrics
- Initial: 3 copies of the chain; 13 `testbench` includes in `src/core`.
- Target: 1 copy; 2 includes. Count with `rg`; compare complexity with `./phosphor quality diff --base <sha>`.

## Steps
### Step 1 — Add the catalogue beside the present code
- **Do:** create the two files with a stub that returns `None`; extend `tests/test_scenario_contracts.cpp` to compare the catalogue with the family, environment and toggle target the benches report.
- **Red:** `rf.75.catalogue_matches_factory` reports `None` for the first name.
- **Green:** all names match family, environment and toggle facts.
- **Stop if:** 03 found a name accepted by two families: keep the factory order and record it.

### Step 2 — Move the three callers
- **Do:** switch factory, parser and engine; delete the hub and the replaced helpers; move the affected tests.
- **Red:** `rf.75.environment` fails in a scratch copy with the wrong fallback.
- **Green:** the dump of 03 and the results of 04 equal those of the parent revision.
- **Stop if:** any error text or the order of two errors changes.

### Step 3 — Remove the unused code
- **Do:** delete the vector and the loop, after checking that the loop draws no random numbers.
- **Red:** not applicable; the scene dump of 03 is the characterisation.
- **Green:** dumps equal.
- **Stop if:** a dump differs.

## Verification
- Regression: the dump of 03 and the results of 04 against the parent revision, two `rf.75` cases.
- Formal: the finite list is checked exhaustively; no wider claim.
- CPU: full suite and `metal_syntax_check`. Device: none; an equal dump gives the renderer the same scene, camera and environment.

## Done when
- `ctest --test-dir build --output-on-failure` exits 0 and `cmake --build build --target metal_syntax_check` succeeds.
- `rg "GlassReceiverValidation::validScenario" src` finds the catalogue and the bench itself only.

## Rollback
Step 3 reverts alone. Step 2 must be reverted before step 1, and before it any part of 77 that relies on the single include.

## Out of scope
- Parsing and structure of `TransparencyValidation`, and the benches built by `material_class_export.cpp`: 75b. Bench hooks: not promoted. Parser location: 77.
- Lighting and reflection name checks in the option parser: follow-up of this ticket.

## Cold-read answer key
- Files touched: the owned list, plus the tests that call the removed hub.
- First red test: `rf.75.catalogue_matches_factory` fails because the stub returns `None`.
- Command that proves the ticket is written: `ctest --test-dir build --output-on-failure`.
- Stops: overlapping families, changed error text, different dump.
