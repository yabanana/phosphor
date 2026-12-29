```json plan-ticket
{
 "id": "74",
 "title": "Engine::frame as six named phases, with one declared environment and pure graph declaration",
 "epic": "R4",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"44","why":"the acquisition decides which phase comes first"},
  {"id":"70","why":"the key and the declaration are the boundary between two phases"},
  {"id":"85","why":"it replaces the setters called from the prepare phase; the phases must be cut on the final signatures"}
 ],
 "needs": ["owner","gpu-window"],
 "decisions": ["D01"],
 "lane": "engine-orchestration",
 "owns": ["src/app/engine.h","src/app/engine.cpp","src/testbench/declared_environment.h","src/platform/metal/gpu_capture.h","tests/test_declared_environment.cpp","tests/test_particle_light.cpp","tests/test_particle_fog.cpp","tests/CMakeLists.txt"],
 "shares": ["src/app/engine.h","src/app/engine.cpp","tests/test_particle_light.cpp","tests/test_particle_fog.cpp","tests/CMakeLists.txt"],
 "anchors": [
  {"file":"src/app/engine.cpp","find":"GiEnvironment declaredEnvironment(const AtmospherePasses* atmosphere,const LaunchOptions& options){","why":"the rule evaluated five times per frame"},
  {"file":"src/app/engine.cpp","find":"(atmosphere_||!options_.materialScene.empty()||options_.corpusRig)?declaredEnvironment(atmosphere_.get(),options_):GiEnvironment{};","why":"the evaluation that leaves out one scenario"},
  {"file":"src/app/engine.cpp","find":"bool Engine::frame(float dt) {","why":"the 747-line function"},
  {"file":"src/app/engine.cpp","find":"void Engine::declareFrameGraph(u32 width, u32 height) {","why":"the declaration that must not write per-frame data"},
  {"file":"src/platform/metal/gpu_capture.h","find":"[[nodiscard]] const std::string& lastPath() const { return lastPath_; }","why":"one of four accessors without a caller"}
 ],
 "tests": [
  {"id":"rf.74.environment","level":"L1","mutant":"exclude the specular-environment scenario in declaredSceneEnvironment(): its row expects (0.03, 0.035, 0.045) and gets black"} ],
 "gates": [
  {"id":"RF74-1","level":"L2","metric":"differences reported by refactor_identity.py compare against the parent revision, over the case list of ticket 07","threshold":"0","control":"swapping the shadow and the direct lighting preparation in a scratch build must differ or fail"},
  {"id":"RF74-2","level":"L2","metric":"sky radiance in the reference export of --reflection-scene specular-environment","threshold":"(0.03, 0.035, 0.045), the value declared by the scenario","control":"the binary of the parent revision writes black"}
 ],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | certainty |
|---|---|---|---|---|
| L01-11 | S3 | P2 | bugfix of the export (step 1) and behaviour-preserving | deduced from source |
| L01-13 | S4 | P3 | behaviour-preserving (step 2) | deduced from source |
| L01-08, remaining owners | S3 | P2 | behaviour-preserving (steps 3, 4) | lines and fields counted |

Splits the frame into phases with explicit inputs. The history types are 74a; no other owner class is planned.

## Objective
`Engine::frame` becomes a readable sequence of six phases, in which per-frame data is written only while preparing and the graph declaration only describes structure.

## Evidence
- `Engine::frame` is 747 lines (`src/app/engine.cpp:1593-2339`): cyclomatic 304, cognitive 368, fan-out 355, 91 collaborators, by the quality CLI.
- `declaredEnvironment` (106) is evaluated at 1959, 2043, 2071, 2075 and 2105. The last one excludes `specular-environment`: the renderer lights the scene with (0.03, 0.035, 0.045) (108) and the exported reference has a black sky.
- The declaration may write per-frame data: this is how the defect of ticket 10 arose. Nothing forbids the next one.
- The Hi-Z history is published (2296-2304) after several self checks although it depends only on the submission (2244).
- Without effect: `(void)st` (1009, 1015), the assignment at 863, and `captures`, `failures`, `lastPath`, `armed` in `src/platform/metal/gpu_capture.h:44-57`.

## Contracts
- Same order of module preparation, same graph, same images, same printed lines.
- Order that is a real dependency: decals and transparency before the key; ray tracing before shadows; shadows before direct lighting, then GI, then reflections; the environment after the scene sync, where the atmosphere computes it.
- Counters and times of a slot are consumed before the slot is reused.
- The history is published only for a submitted frame.
- The declared environment of a frame is the value after the sync, for every reader.

## Solution
- `declaredSceneEnvironment(options)`, portable, in `src/testbench/declared_environment.h`; the engine uses the atmosphere's value when it exists. The value is taken once after the sync and passed to background, particles, GI, epochs and snapshot.
- Phases, as private functions placed in `engine.cpp` in call order: `advanceScene(dt)`, `prepareFrame(inputs)`, `compileIfChanged()`, `encodeAndSubmit()`, `publishHistory()`, `observe()`. Values shared by two phases go in one `FrameInputs` (extents, matrices, constants, temporal parameters, environment, cut), filled in `prepareFrame` and const afterwards.
- `declareFrameGraph` receives `const FrameInputs&`. Rule, stated at its declaration: no `lighting::upload`, no write to a parameter block.
- Rejected: a common virtual interface of the passes. The preparations take different inputs; one signature would hide the dependencies listed above.
- Rejected: new owner classes for scene, window and renderer. Moving fields changes no outcome; the phases and their const inputs already say who writes what.

## Removable
Four of five evaluations, one exception to the rule, four accessors, three statements. The rest is moved.

## Callers, dependencies, risks
- `tests/test_particle_light.cpp:1166`, 1179 and `tests/test_particle_fog.cpp:1296` pin the call with `declaredEnvironment(...)` as text. The pin on the order of the two calls stays, with the new argument.
- Other text tests search `engine.cpp` for sequences across `frame()`. Keeping the phases in call order in the file preserves them.
- RF74-2 changes one export on purpose, outside the case list of ticket 07: the base is not recorded again. No tool found combines that scenario with `--export-reference`.
- Files owned by F17 tickets: starts after their integration (D01). Ticket 85 comes first: it fixes what the renderers receive. 92 needs the phases for `step()`.

## Metrics
- Initial: 1 function of 747 lines, cyclomatic 304. Target: no phase above 150 lines except `prepareFrame`, reported with its value; `frame()` itself below 60 lines.
- `./phosphor quality diff --base <sha>`. The total complexity is expected to stay about equal: the gain is explicit inputs, not fewer decisions.

## Steps
### Step 1 — One environment
- **Do:** create the header with the rule of line 2105, exclusion included. `TEST_CASE("RF 74: ...")` has one row each for no scenario, `specular-environment`, one material scenario and the corpus rig.
- **Red:** the `specular-environment` row expects the declared radiance and gets black.
- **Green:** `./build/linux/tests/phosphor_tests -tc="RF 74:*"` passes; the engine takes the value once.
- **Stop if:** `AtmospherePasses::environment()` can change between the sync and the snapshot preparation.
### Step 2 — Residue
- **Do:** delete the statements and accessors listed in Evidence.
- **Green:** `metal_syntax_check` exits 0.
- **Stop if:** an accessor has a caller outside `src` (`bench`, `tools`).
### Step 3 — Phases without a change of order
- **Do:** extract the six functions one per commit, moving text only; introduce `FrameInputs` with the second one.
- **Green:** suites pass after each commit; RF74-1 (coordinator) after the last.
- **Stop if:** a local variable is written in two phases.
### Step 4 — Pure declaration and early publication
- **Do:** publish the history right after the submit; make `declareFrameGraph` take const inputs; list in the commit message the writes found in each module's `addToGraph`.
- **Green:** RF74-1 is 0, self checks included.
- **Stop if:** a self check reads the previous history (the meshlet check prints it): keep that publication order and record why.

## Verification
- Regression: every suite; the order pins of particles, fog and lights.
- Formal: not applicable to moved text. The purity of the declaration is an assumption checked by the cached cases of ticket 07.
- Device (coordinator): RF74-1 and RF74-2; `tools/visual_check.sh` with `--debug-async-compute`, `--debug-graph-transients` and `--resize-every 10`.

## Done when
1. `ctest --test-dir build/linux -R phosphor_tests` passes and `metal_syntax_check` exits 0.
2. `grep -c "declaredEnvironment(" src/app/engine.cpp` prints 0.
3. The two gates are recorded.

## Rollback
One commit per phase, reverted in reverse order. Step 1 is independent.

## Out of scope
- Validity of history as portable types: 74a. Destruction order: 74e. Further owner classes: not promoted until a caller needs one.
- The camera argument of `AtmospherePasses::prepareLighting`, used only for a finiteness check: area of 57.
- Inputs of the renderers: 85. `Engine::step()` and configuration: 92. Module writes during the declaration that are found: the ticket that owns the module.

## Cold-read answer key
- Files touched: the eight files of `owns`.
- First red test: `rf.74.environment`, row `specular-environment`: the copied rule returns black.
- Command that proves the ticket is written: `./build/linux/tests/phosphor_tests -tc="RF 74:*"` and `metal_syntax_check`.
- Stops: an environment that changes inside the frame; a variable written in two phases; a check that needs the old history.
