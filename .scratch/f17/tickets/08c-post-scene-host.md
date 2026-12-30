```json plan-ticket
{
 "id": "08c",
 "title": "Scene host: --post-scene <name> on bench 2, the table of the ten named scenes and one stub header per scene",
 "epic": "F17.0",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "03a",
   "why": "LaunchOptions::postScene, the closed list f17::kPostScenes and the refusals of --post-scene (unknown name, not bench 2, together with a fixture)"
  },
  {
   "id": "07b",
   "why": "it owns src/app/engine.cpp and edits it first; this ticket adds one line to the same file after it"
  },
  {
   "id": "02",
   "why": "08c.cmake registers its test through the helper f17_add_doctest that ticket 02 adds"
  },
  {
   "id": "09b",
   "why": "tools/f17_smoke.py runs the gate CHN-S8 at the merge of this ticket"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [
  "D15",
  "D19"
 ],
 "lane": "foundation",
 "owns": [
  "src/testbench/post_scene.h",
  "src/testbench/post_validation.h",
  "src/testbench/post_scenes/dof-pane.h",
  "src/testbench/post_scenes/dof-occluders.h",
  "src/testbench/post_scenes/mb-object.h",
  "src/testbench/post_scenes/mb-camera.h",
  "src/testbench/post_scenes/mb-spin.h",
  "src/testbench/post_scenes/mb-disocclusion.h",
  "src/testbench/post_scenes/mb-cut.h",
  "src/testbench/post_scenes/mb-paused.h",
  "src/testbench/post_scenes/mb-transparent.h",
  "src/testbench/post_scenes/grade-rig.h",
  "src/testbench/testbench.h",
  "src/testbench/testbench.cpp",
  "src/app/engine.cpp",
  "tests/f17/test_post_scene_host.cpp",
  "tests/f17/08c.cmake"
 ],
 "shares": [
  "src/app/engine.cpp"
 ],
 "size_waiver": "rule R6: ten of the seventeen files are the scene stub headers, files of one mechanical kind (the same ten lines with one function name each); the other seven are the host (two headers), two existing bench files with one inserted line each, one line of the engine, the test and its registration",
 "anchors": [
  {
   "file": "src/testbench/testbench.h",
   "find": "std::string lightingScenario,reflectionScenario,materialScenario;",
   "why": "the scenario names of TestBenchParams: the scene name is added on the next line"
  },
  {
   "file": "src/testbench/testbench.h",
   "find": "virtual BenchEvents update(const BenchStep&",
   "why": "A bench consumes BenchStep and returns BenchEvents. The engine provides time and update count."
  },
  {
   "file": "src/testbench/testbench.cpp",
   "find": "#include \"testbench/scenario_catalogue.h\"",
   "why": "the includes of the bench factory: the host header is included after this line"
  },
  {
   "file": "src/testbench/testbench.cpp",
   "find": "if(!params.materialScenario.empty())return createMaterialScenario(params);",
   "why": "the first line under case TestBenchType::PBRGrid, where the F16 validation benches are selected by name: the scene hook goes directly before it"
  },
  {
   "file": "src/testbench/transparency_validation.h",
   "find": "class TransparencyValidation final : public TestBench {",
   "why": "the model named by rule R5: a validation bench selected by a name on bench 2"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "benchParams.materialOverridesPath = options_.materialOverridesPath;",
   "why": "where the engine copies launch options into TestBenchParams: the scene name is copied on the next line"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "events = activeBench_->update({.update",
   "why": "BenchStep supplies the current and previous time, dt and update count. A held step may still update the scene."
  },
  {
   "file": "src/main.cpp",
   "find": "LOG_ERROR(\"Fatal: %s\", e.what());",
   "why": "an exception of the bench factory ends the process with this line and EXIT 1: how a stub scene is refused at run time"
  },
  {
   "file": "tests/f17/test_post_chain_sites.cpp",
   "find": "std::string readSource(const std::string &relative) {",
   "why": "how a doctest reads a source file through PHOSPHOR_SOURCE_DIR"
  }
 ],
 "tests": [
  {
   "id": "F17 08c: the scene table is the closed list of ticket 03a in its order",
   "level": "L1",
   "mutant": "swap the first two rows of kPostSceneEntries: entry 0 is dof-occluders instead of dof-pane"
  },
  {
   "id": "F17 08c: a stub scene is refused with its name and scene not implemented",
   "level": "L1",
   "mutant": "return a PBR grid when a scene factory returns null: createPostScene(\"dof-pane\") returns a bench instead of throwing"
  },
  {
   "id": "F17 08c: the host returns the bench the scene makes and forwards the parameters",
   "level": "L1",
   "mutant": "ignore the name and call the first entry of the table: for the second test entry the bench named first is returned instead of second"
  },
  {
   "id": "F17 08c: bench 2 hands the scene name to the host",
   "level": "L1",
   "mutant": "drop the hook from createTestBench: with postScene dof-pane the factory returns the bench PBR Material Grid instead of throwing"
  },
  {
   "id": "F17 08c: the engine passes the scene name and every stub keeps the one declaration",
   "level": "L1",
   "mutant": "declare the stub of mb-spin as makeMbCamera: the count of 'makeMbSpin(const PostSceneParams &params)' in mb-spin.h is 0 instead of 1"
  },
  {
   "id": "F17 08c: Metal syntax check of the engine edit",
   "level": "L0",
   "mutant": "write benchParams.postScene = options_.postSceneName: the check stops with an error that names postSceneName"
  }
 ],
 "gates": [
  {
   "id": "CHN-S8",
   "level": "L2",
   "metric": "smoke run of bench 2 through the factory hook with no scene selected (the PBR grid, --post), judged by tools/f17_smoke.py: exit marker, API-validation log against the allowlist, pipeline failures",
   "threshold": "EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with --post-scene not-a-scene, a name outside the closed list of ticket 03a (rule R3): the launcher refuses it, the log names --post-scene and the name, and the process ends with status 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync"],
   "expect_exit": 0,
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-scene", "not-a-scene"],
   "control_expect_exit": 1,
   "control_expect_regex": "--post-scene.*not-a-scene",
   "timeout": 600
  }
 ],
 "state": "reviewed"
}
```

## Objective
`--bench 2 --post-scene <name>` runs one of ten named scenes instead of the PBR grid; each scene is one header that a
fixture ticket fills in, and until then the run ends with `scene not implemented` and a non-zero status.

## Contracts
Rule R5 of `.scratch/f17/conventions.md` (open items F2 and M1): the tier-B fixtures of decision D15 are scenes selected
with `--post-scene <name>`; the model is the F16 transparency validation bench (fifth anchor: one bench class of bench 2,
selected by a name through the factory). This ticket owns the host, the option wiring and one stub header per scene. The
closed list and the launcher's refusals are ticket 03a's. D19 (owner): one smoke at the merge.

**Who implements which scene** (each lists its header in `owns` and `shares`, is blocked by this ticket and touches no other
file of this ticket):

| scene | header | function | fixture ticket |
|---|---|---|---|
| `dof-pane` | `src/testbench/post_scenes/dof-pane.h` | `makeDofPane` | 26 |
| `dof-occluders` | `src/testbench/post_scenes/dof-occluders.h` | `makeDofOccluders` | 28 |
| `mb-object` | `src/testbench/post_scenes/mb-object.h` | `makeMbObject` | 35b |
| `mb-camera` | `src/testbench/post_scenes/mb-camera.h` | `makeMbCamera` | 35b |
| `mb-spin` | `src/testbench/post_scenes/mb-spin.h` | `makeMbSpin` | 35b |
| `mb-disocclusion` | `src/testbench/post_scenes/mb-disocclusion.h` | `makeMbDisocclusion` | 35b |
| `mb-cut` | `src/testbench/post_scenes/mb-cut.h` | `makeMbCut` | 35b |
| `mb-paused` | `src/testbench/post_scenes/mb-paused.h` | `makeMbPaused` | 35b |
| `mb-transparent` | `src/testbench/post_scenes/mb-transparent.h` | `makeMbTransparent` | 36 |
| `grade-rig` | `src/testbench/post_scenes/grade-rig.h` | `makeGradeRig` | 47 |

### A. `src/testbench/post_scene.h` (what a scene header sees; C++ only, header-only, no Metal header)
```
#pragma once
#include "core/types.h"
#include "testbench/testbench.h"
#include <memory>

namespace phosphor {
// F17 ticket 08c: what the host tells a scene. A fixture ticket that needs one more fact asks ticket 08c's owner for a
// member here; it never changes the declaration of its factory.
struct PostSceneParams {
    u32 runUpdates = 0;   // --warmup + --frames of a benchmark run (0 = interactive), as TestBenchParams::runUpdates
};
} // namespace phosphor
```

### B. The ten stub headers `src/testbench/post_scenes/<name>.h`
Every stub is exactly these lines, with the function name of its row of the table (here `dof-pane`):
```
// F17 ticket 08c: scene stub. The fixture ticket of this scene replaces the BODY of the function below and adds the
// headers it needs; the declaration stays as it is.
#pragma once

#include "testbench/post_scene.h"

namespace phosphor::post_scenes {

inline std::unique_ptr<TestBench> makeDofPane(const PostSceneParams &params) {
    (void)params;
    return nullptr; // not implemented
}

} // namespace phosphor::post_scenes
```
The text `not implemented` occurs once in a stub, inside the body, so that it disappears when the body is replaced (the
fixture tickets test for its absence). The text `#include` occurs once in a stub (the comment does not contain the word:
case 5 counts it).

**The contract of a scene (text agreed with the motion-blur and grading lanes; tickets 26, 28, 35b, 36 and 47 rely on
it).** Each scene has a stub header `src/testbench/post_scenes/<name>.h` with one declaration the fixture ticket keeps while
it replaces the body. Through it a scene supplies an object derived from `TestBench` (second anchor): `setup` with
`ECS &`, `GpuScene &`, `TextureManager &`, `getName` and `getDefaultCamera`. Dynamic benches override
`BenchEvents update(const BenchStep&, ECS&)`. For a scripted camera return `std::optional<CameraShot>` from
`scriptedCamera(double t, u32 update) const` and change the shot index once per cut. The host returns that object
to the engine unchanged and wraps nothing around it, so:
1. the engine calls its `update` once per frame, also when `dt == 0` (seventh anchor: the call is unconditional; the held
   frames of `--settled-reference` and the later sub-frames of a lens reference have `dt == 0`);
2. the host overrides neither the camera intrinsics nor the resolution: the vertical field of view, the lens and the size
   are those of the run (`--fov-y`, the `--lens-*` options, `--resolution`), and the camera placement is the scene's
   (`getDefaultCamera`, `scriptedCamera`);
3. the host adds no entity and no light, and sets no environment. What a frame shows where the scene draws nothing is
   decided by the argv of the run and the engine's defaults, exactly as for the F16 validation benches. Read in the
   source: the function `declaredEnvironment` of `src/app/engine.cpp` gives a radiance other than 0 only to the atmosphere,
   to the `specular-environment` reflection fixture, to a material scene and to the corpus rig, so a scene run that
   requests none of them has environment radiance 0. That the pixels outside the geometry are then exactly 0 in the chain
   input is not proved here: the fixture ticket that needs it checks it in its own smoke or reference comparison;
4. a replaced body returns a non-null bench for every call (`std::make_unique<…>(…)`) and contains no `not implemented`.
A scene "fixes its camera, lens, lights, resolution, motion script and seed" (rule R5) through its own code and through
the argv of the runner keys that use it; the fixture ticket states both, the host checks neither.

### C. `src/testbench/post_validation.h` (the host; C++ only, header-only, `inline`)
Includes `renderer/f17_names.h`, `testbench/post_scene.h`, the ten scene headers in the order of the table, `<array>`,
`<span>`, `<stdexcept>`, `<string>`, `<string_view>`. In `namespace phosphor`:
```
struct PostSceneEntry {
    std::string_view name;
    std::unique_ptr<TestBench> (*make)(const PostSceneParams &) = nullptr;
};
inline constexpr std::array<PostSceneEntry, 10> kPostSceneEntries = {{
    {"dof-pane", &post_scenes::makeDofPane},               {"dof-occluders", &post_scenes::makeDofOccluders},
    {"mb-object", &post_scenes::makeMbObject},             {"mb-camera", &post_scenes::makeMbCamera},
    {"mb-spin", &post_scenes::makeMbSpin},                 {"mb-disocclusion", &post_scenes::makeMbDisocclusion},
    {"mb-cut", &post_scenes::makeMbCut},                   {"mb-paused", &post_scenes::makeMbPaused},
    {"mb-transparent", &post_scenes::makeMbTransparent},   {"grade-rig", &post_scenes::makeGradeRig},
}};
std::unique_ptr<TestBench> createPostSceneFrom(std::span<const PostSceneEntry> table, std::string_view name,
                                               const PostSceneParams &params);
std::unique_ptr<TestBench> createPostScene(std::string_view name, const PostSceneParams &params);
```
- A `static_assert` ties the table to ticket 03a: `kPostSceneEntries[i].name == f17::kPostScenes[i]` for i = 0 … 9 (a
  `constexpr` loop in a helper function); a name added to one list and not to the other does not compile.
- `createPostSceneFrom`: the first entry whose `name` equals `name`; none →
  `throw std::invalid_argument("--post-scene: unknown scene " + std::string(name))`. Then `bench = entry.make(params)`; a
  null `make` or a null `bench` → `throw std::runtime_error("--post-scene " + std::string(name) + ": scene not implemented")`.
  Otherwise it returns `bench`. It creates no other object.
- `createPostScene(name, params)` = `createPostSceneFrom(kPostSceneEntries, name, params)`.

### D. Wiring (three inserted lines in existing files)
- `src/testbench/testbench.h`, on the line after the first anchor, in `TestBenchParams`:
  `std::string postScene; // F17 ticket 08c: --post-scene <name> (bench 2; empty = none)`.
- `src/testbench/testbench.cpp`: `#include "testbench/post_validation.h"` on the line after the third anchor; and, as the
  first statement under `case TestBenchType::PBRGrid:` (directly before the fourth anchor):
  `if(!params.postScene.empty())return createPostScene(params.postScene, PostSceneParams{params.runUpdates}); // F17 ticket 08c (rule R5)`.
  The file is already in the source list of the core library: no build file is edited (rule R6).
- `src/app/engine.cpp`, on the line after the sixth anchor:
  `benchParams.postScene = options_.postScene; // F17 ticket 08c (rule R5)`.
- Refusal at run time: with a stub the factory throws while the engine loads the bench; the exception reaches the `catch`
  of `src/main.cpp` (eighth anchor), the log holds `Fatal: --post-scene <name>: scene not implemented` and the process
  ends with `EXIT 1` (the source proof of that path is case 4 of the sites test of ticket 07b). No frame of the PBR grid is
  shown under a scene name.
- `--post-scene` implies nothing else (ticket 03a): a run names `--post` and its effects itself.

### E. Tests (`tests/f17/test_post_scene_host.cpp`)
`isStub(name)` = the text of `src/testbench/post_scenes/<name>.h`, read as the last anchor does (`REQUIRE` non-empty),
contains `not implemented`. A fixture ticket replaces a stub later and never edits this file, so the cases below are
written for both states of a header; at the merge of this ticket all ten are stubs. Case 2 counts the stub headers in `n`
and prints it after its checks with `MESSAGE("stub scenes: " << n);` — `MESSAGE`, not `INFO`: doctest shows an `INFO` text
only when an assertion of its scope fails (`DOCTEST_INFO` is a context scope), while `MESSAGE` is logged at once in a
passing run without `-s` (precedent: `MESSAGE("PAR-2: " << …)` in `tests/test_particle_resim.cpp`). The console prints it as
`<path>/tests/f17/test_post_scene_host.cpp:<line>: MESSAGE: stub scenes: <n>`; each fixture ticket that replaces a stub
(26, 28, 35b, 36, 47) sees `n` drop by the number of headers it replaced (35b: six).
1. table — `kPostSceneEntries.size() == 10`; for i = 0 … 9 `kPostSceneEntries[i].name == f17::kPostScenes[i]` and
   `kPostSceneEntries[i].make != nullptr`; entry 0 is `dof-pane`, entry 9 is `grade-rig` (typed in the test).
2. refusal — for each of the ten names typed in the test: when `isStub(name)`, `createPostScene(name, {})` throws
   `std::runtime_error` whose `what()` equals `--post-scene <name>: scene not implemented`; otherwise it returns a
   non-null pointer. `createPostScene("nope", {})` throws `std::invalid_argument` whose `what()` equals
   `--post-scene: unknown scene nope`.
3. hosting — the test defines `struct ProbeBench final : TestBench` (every pure function implemented with an empty body,
   `getName` returning the string given to its constructor, a public `u32 runUpdates`) and a table of three
   `PostSceneEntry`: `{"first", …}` and `{"second", …}` whose functions return `ProbeBench("first" | "second",
   params.runUpdates)`, and `{"empty", …}` whose function returns `nullptr`. `createPostSceneFrom(table, "second",
   PostSceneParams{7})` returns a pointer `p`; `REQUIRE(p != nullptr)` comes first (the stub of step 1 returns null: the
   case then fails by value instead of dereferencing it), then `dynamic_cast<ProbeBench *>(p.get()) != nullptr`,
   `std::string(p->getName()) == "second"` and `runUpdates == 7`; `"first"` returns the bench named `first`; `"empty"`
   throws `std::runtime_error` with `--post-scene empty: scene not implemented`; `"third"` throws `std::invalid_argument`.
   The pointer of `"first"` is checked with `REQUIRE(… != nullptr)` before its name is read, too.
4. factory — `TestBenchParams q; q.postScene = "dof-pane";`: when `isStub("dof-pane")`,
   `createTestBench(TestBenchType::PBRGrid, q)` throws `std::runtime_error`; otherwise it returns a bench (`REQUIRE` it is
   not null) whose `getName()` is not `PBR Material Grid`. With `q.postScene` empty the same call returns a bench whose `getName()` is
   `PBR Material Grid`. `createTestBench(TestBenchType::TorusDemo, q)` with the scene name set returns a non-null bench
   (other benches ignore the member; the launcher refuses that combination).
5. sites — in `src/app/engine.cpp`: `benchParams.postScene = options_.postScene;` 1. In `src/testbench/testbench.cpp`:
   `createPostScene(params.postScene, PostSceneParams{params.runUpdates})` 1, and its offset is smaller than that of
   `if(TerrainFixture::validScenario(params.materialScenario))`. For each of the ten headers with its function name `<F>`:
   `inline std::unique_ptr<TestBench> <F>(const PostSceneParams &params)` 1 and `namespace phosphor::post_scenes {` 1 (both
   also after a fixture ticket replaced the body); and, only when `isStub(name)`: `#include "` (with the quote) occurs
   1 time and `return nullptr; // not implemented` 1 time.

## Steps
### Step 1 — Stubs and tests (red)
- **Do:** Write `tests/f17/08c.cmake` (one line: `f17_add_doctest(08c test_post_scene_host.cpp)`, the helper of ticket 02;
  it registers the ctest `f17_08c_doctest`). Write `src/testbench/post_scene.h` (section A) and the ten scene headers
  (section B) in their final form. Add the member `std::string postScene;` to `TestBenchParams` in
  `src/testbench/testbench.h` (the first line of section D: data only, nothing reads it yet — case 4 of the test assigns
  it, so the test file does not compile without it). Write `src/testbench/post_validation.h` as a stub: the includes, `PostSceneEntry`,
  `inline constexpr std::array<PostSceneEntry, 10> kPostSceneEntries{};` (ten empty rows, no `static_assert` yet),
  `createPostSceneFrom` and `createPostScene` returning `nullptr`. Write the five cases of section E.
- **Red:** `{TESTS} -tc="F17 08c:*"` builds and reports `test cases: 5 | 0 passed | 5 failed` (red by value: the table rows
  are empty; no call throws; the `REQUIRE` on the probe bench finds a null pointer; the factory returns the PBR grid under
  a scene name; the two lines still missing are the hook in `testbench.cpp` and the line in `engine.cpp`).
- **Green:** the red run above, recorded before step 2.
- **Stop if:** `f17_names.h` has no `f17::kPostScenes` of ten names (ticket 03a differs from its contract); or a case
  passes against the stub.

### Step 2 — The host
- **Do:** Write the table, the `static_assert` and the two functions of section C.
- **Green:** cases 1, 2 and 3 pass (`{TESTS} -tc="F17 08c:*"` reports 3 passed and 2 failed); the output holds a line
  ending in `MESSAGE: stub scenes: 10` (printed by case 2 in a passing run).
- **Stop if:** the `static_assert` fails (the order or a name of the table differs from `f17::kPostScenes`: report both
  lists; ticket 03a's list wins, correct the table and the scene table of Contracts together).

### Step 3 — The three wiring lines
- **Do:** Apply the rest of section D: the include and the hook in `src/testbench/testbench.cpp` and the line in
  `src/app/engine.cpp` (the member of `testbench.h` exists since step 1).
- **Green:** `{TESTS} -tc="F17 08c:*"` reports `test cases: 5 | 5 passed` and still prints a line ending in
  `MESSAGE: stub scenes: 10`; `{TESTS} -tc="F17 07b:*"` still reports 4
  passed; the whole `{TESTS}` reports 0 failed; `{SYNTAX}` exits 0; the writer build links. `{ARGS}` accepts the `argv` of
  CHN-S8 without its first element, and the same list with `--post-scene dof-pane` appended (the launcher accepts a scene
  whose header is still a stub: the refusal is the factory's), and refuses the `control_argv` with a message that matches
  `control_expect_regex`.
- **Stop if:** an existing test of the benches fails (a `TestBenchParams` aggregate initialised positionally somewhere
  breaks on the new member: report the line; do not reorder members); or `{ARGS}` refuses `--bench 2 --post-scene dof-pane`
  (row 9 of ticket 03a differs: print the message).

### Step 4 — Smoke at merge (orchestrator)
- **Do:** Run the smoke tool of ticket 09b for this ticket (gate CHN-S8), then its `control_argv` under the GPU lock with
  the same environment.
- **Green:** the run ends with `EXIT 0`, no log line outside the allowlist, 0 pipeline failures; the control ends with
  process status 1 and a log line that matches `--post-scene.*not-a-scene`.
- **Stop if:** the smoke run logs `Switching to test bench:` with a name other than `PBR Material Grid` (the hook fires
  without a scene name: report the line).

## Done when
Writer: ctest `f17_08c_doctest` passes (`{TESTS} -tc="F17 08c:*"` → 5 passed), `{SYNTAX}` → exit 0, `{ARGS}` as in step 3.
Orchestrator: CHN-S8 green at the merge with its control ending with status 1. No scene runs on the device in this ticket:
all ten are stubs. The first device run of a hosted scene is the smoke of the first fixture ticket that replaces a stub
(26, 28, 35b, 36 or 47); each of them carries its own L2 smoke `{APP} … --bench 2 --post-scene <name> …`.

## Out of scope
The scenes themselves (tickets 26, 28, 35b, 36, 47). The option, the closed list and the refusals of the launcher (ticket
03a). The focus script (`--lens-focus-script`: parsed by ticket 03a, applied per frame by tickets 07b and 09e). The
references of a scene (ticket 09e and the runner tickets). A wrapper bench around a scene, a camera or resolution override,
lights or an environment added by the host: none exists, by the contract of section B.

## Cold-read answer key
- Files touched: the seventeen files of `owns`; `src/app/engine.cpp` is shared with ticket 07b, which edits it first, and
  `testbench.h` / `testbench.cpp` exist already (one inserted line each, plus one include).
- First red test: `F17 08c: the scene table is the closed list of ticket 03a in its order` (by value: the stub table holds
  empty names).
- What does a stub do: its function returns `nullptr`; the host turns that into
  `--post-scene <name>: scene not implemented` and the process ends with `EXIT 1`.
- What does a fixture ticket change: the body of one function in one header (and that header's includes); nothing else.
- Does the host wrap the scene: no; the engine receives the scene's own `TestBench`.
- Command that proves the ticket is written: ctest `f17_08c_doctest` (`{TESTS} -tc="F17 08c:*"` reporting 5 passed).
- Stops: `kPostScenes` missing or different; a case green on the stub; a positional `TestBenchParams` initialiser; a refused
  scene argv; the hook firing without a scene name.
