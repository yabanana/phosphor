```json plan-ticket
{
 "id": "92",
 "title": "One iteration of the main loop is a function of its own",
 "epic": "R5",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its case list and compare command are the identity check, run on the parent revision"}],
 "needs": ["owner","gpu-window"],
 "decisions": ["D19","D01"],
 "lane": "scene-api",
 "owns": ["src/app/engine.h","src/app/engine.cpp"],
 "shares": ["src/app/engine.h","src/app/engine.cpp"],
 "anchors": [
  {"file":"src/app/engine.cpp","find":"    while (running_) {","why":"the loop whose body becomes step()"},
  {"file":"src/app/engine.cpp","find":"        const bool presented = frame(simDt);","why":"inside the body; frame() itself is not touched"},
  {"file":"src/app/engine.h","find":"    bool frame(float dt);","why":"step() is declared next to it, private as well"}],
 "tests": [
  {"id":"rf.92.lost_drawable_is_not_the_end","level":"L2","mutant":"end step() with return running_ && presented: a run with --debug-drop-drawable 5 --frames 60 stops at the first lost drawable and reports fewer than 60 frames"}],
 "gates": [
  {"id":"RF92-1","level":"L3","metric":"files and counters that differ over the case list of ticket 07 between this revision and its parent, and exit status of each run, same build type and flags","threshold":"0 differences, every run ends with EXIT 0","control":"a build whose step() calls frame(2 * simDt): the animated cases must differ"}],
 "state": "draft"
}
```

## Classification
- L14-11 (first step) · S3 · P3 · behaviour-preserving · certainty: deduced from the source.
- D19 option B. **The owner must confirm it**: the default of D19 is no work for a host, and then this ticket is not done. Like every structural change of `engine.cpp` it waits for F17 (D01).

## Objective
`Engine::run()` reads as preparation, loop and final report, and one iteration has one name.

## Evidence
- `src/app/engine.cpp:623-808` (`Engine::run`): self-test modes, benchmark preparation, the loop, and the final reports are one function of 186 lines. The loop body is already a complete iteration.
- An application that owns its event loop needs exactly this iteration. The experimental branch `rea/host-embedding` extracted it first; today it conflicts with the current code in four places of `engine.cpp`.

## Contracts
- One iteration keeps this order: GPU failure check, event pump inside its own autorelease pool, test of `running_`, pending bench switch, memory pressure, timer, `frame()`, input reset, scripted actions, recording.
- Command line, printed lines, their order and the exit status do not change. A GPU failure still gives exit code 1 and the final reports still run.
- An iteration without a drawable is not the end of the run.
- Some tests compare the source text of `engine.cpp`. The statements keep their text and order.

## Solution
A private member `bool step()` holds the loop body and answers one question: is another iteration wanted?
- the two `break` statements become `return false`;
- the end of the body becomes `return running_`;
- the loop becomes `while (running_ && step()) {}`.

`step()` stays private: its only caller is `run()`. It becomes public, with a result that tells "presented" from "no drawable", when a second caller exists.

Rejected:
- Splitting `LaunchOptions` into a configuration and run options: no caller builds an engine without a command line. It belongs to the phase that adds one.
- A shared library with a C interface: a new feature of F39–F41, not a refactoring.
- Merging the experimental branch (D19 option A): its engine changes are written against code 2,396 commits older.

## Removable
Nothing. The lines move.

## Callers, dependencies, risks
- No caller outside `Engine`. The variables declared in the loop body (`start`, `measuredDt`, `simDt`, `presented`) are not read after the loop.
- Ticket 44 changes how the end of the body treats a lost drawable, and 71 moves the recording. The later one rebases; neither order is needed. Ticket 74 splits `frame()`, which this ticket only calls.

## Metrics
- `Engine::run`: 186 lines. Report the size and complexity of both functions with `./phosphor quality diff`. The total stays about equal; the gain is one name for one iteration.

## Steps
### Step 1 — Extract the body
- **Do:** declare `step()` after `frame()` in `engine.h`, move the body, replace the loop.
- **Red:** not applicable: `src/app` is not linked into the tests. RF92-1 is the characterisation.
- **Green:** `metal_syntax_check` builds and the CPU suite passes, including the tests that read `engine.cpp` as text.
- **Stop if:** a variable of the body is read after the loop, or a source-text test needs a new expected text.

## Verification
- CPU: the suite and the syntax check.
- Formal: `while (r) { B }` and `while (r && step())`, with `B` inside `step()` and `return r` at its end, run the same sequence of `B`. A `break` leaves the loop in both.
- Device, by the coordinator: RF92-1, and `rf.92.lost_drawable_is_not_the_end`: a run with `--debug-drop-drawable 5 --frames 60 --report FILE` ends with `EXIT 0` and 60 measured frames. No timing gate: one more call per frame.

## Done when
1. `ctest --test-dir build -R phosphor_tests --output-on-failure` and `cmake --build build --target metal_syntax_check` exit 0 (writer).
2. RF92-1 and `rf.92.lost_drawable_is_not_the_end` pass; the control and the mutant fail (coordinator).

## Rollback
Revert the commit.

## Out of scope
- Typed configuration, surface and resource directory as parameters, C interface: phases F39–F41.
- Phases inside `frame()`: ticket 74. Option table: ticket 76. Scene creation: ticket 91.

## Cold-read answer key
- Files touched: `engine.h` and `engine.cpp`.
- First red test: none on the CPU; the change is a moved body, checked on the device by RF92-1 and by the run with lost drawables.
- Command that proves the ticket is written: `cmake --build build --target metal_syntax_check` and the CPU suite.
- Stops: the owner chose no host work; a variable crosses the end of the loop.
