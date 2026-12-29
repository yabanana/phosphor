```json plan-ticket
{
 "id": "72",
 "title": "Self checks and captures leave Engine; capture signals get one table",
 "epic": "R4",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"42","why":"the verdict rule and its tallies are what the new owner carries"},
  {"id":"71","why":"samples and frame flags must already have their own owner"},
  {"id":"33","why":"it fixes the PNG that is lost on resize in the code this ticket moves"},
  {"id":"02","why":"its shared source reader replaces the local helper of the one pin this move touches"}
 ],
 "needs": ["owner","gpu-window"],
 "decisions": ["D01"],
 "lane": "engine-orchestration",
 "owns": ["src/app/self_checks.h","src/app/self_checks.cpp","src/app/capture_set.h","src/app/capture_set.cpp","src/app/engine.h","src/app/engine.cpp","src/core/capture_signals.h","cmake/App.cmake","tests/test_capture_signals.cpp","tests/test_overflow_skip.cpp","tests/CMakeLists.txt"],
 "shares": ["src/app/engine.h","src/app/engine.cpp","src/core/capture_signals.h","cmake/App.cmake","tests/test_overflow_skip.cpp","tests/CMakeLists.txt"],
 "size_waiver": "eleven files: two pairs of new files take code out of engine.cpp, the rest are one-line registrations and one test pin; the two owners read the same frame observation, and splitting them would define it twice",
 "anchors": [
  {"file":"src/app/engine.cpp","find":"if (checkScene && !checkGpuScene(frame.slot)) exitCode_ = 1;","why":"start of the block of self checks after the submit"},
  {"file":"src/app/engine.cpp","find":"const u64 captureFrame = presentedFrames_ / options_.settledReference;","why":"start of the PNG sequence written inside frame()"},
  {"file":"src/app/engine.cpp","find":"if(linearCapture_&&options_.captureLinearSignal>=6)pipelines_->waitAllFinal();","why":"one of the decisions on a literal signal number"},
  {"file":"src/core/capture_signals.h","find":"[[nodiscard]] constexpr bool captureSignalIsScalarF16(u32 id) {","why":"half of the scalar rule; the other half is in the engine"},
  {"file":"tests/test_overflow_skip.cpp","find":"constMeshletCheckResultr=checkF16OverflowSkip(meshletChecker_->check(","why":"the text pin on a moved call"}
 ],
 "tests": [
  {"id":"rf.72.signals","level":"L1","mutant":"mark signal 7 (ao) as not scalar in the table: the row that expects a scalar plane fails"},
  {"id":"rf.72.unknown","level":"L1","mutant":"return the HDR entry for an unknown id: an id above the last F17 signal no longer gives an empty result"}
 ],
 "gates": [
  {"id":"RF72-1","level":"L2","metric":"differences in stdout check lines and exit status against the parent revision, over every self check with its passing and its corrupted command","threshold":"0","control":"each --debug-*-corrupt command must still exit 1"},
  {"id":"RF72-2","level":"L2","metric":"files that differ from the parent revision for a PNG, a PNG sequence, one linear capture per signal id and a reference export","threshold":"0","control":"the captures of two consecutive frames of a moving bench must differ"}
 ],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | certainty |
|---|---|---|---|---|
| L01-08, self checks and captures | S3 | P2 | behaviour-preserving | fields and lines counted |
| L01-09, for the tests this move touches | S3 | P2 | tests only | names counted, two cases read |

## Objective
`Engine::frame` hands a completed submission to two observers, `SelfChecks` and `CaptureSet`, and no longer contains their state or their rules.

## Evidence
- 44 of the 190 fields of `Engine` serve self checks and 9 serve captures (count in `../review/L01.md`).
- In `Engine::frame` the checks are at `src/app/engine.cpp:2272-2295` and 2305, the PNG sequence at 2306-2324. The verdicts at the end of the run are at 747-807.
- The properties of a linear signal are decided from literals in four places: scalar plane (439), pyramid level (440), checkpoint metadata (445), final pipelines for ids of 6 or more (2045). The producer is a chain of nested conditionals on the same numbers (2752-2758), continued by `Engine::f16CaptureSource` (`src/app/engine_f16_glass.cpp:76-101`), whose last line returns the HDR colour for any unknown id.
- 31 files in `tests/` name a source of `src/app` as a string. Of these only `tests/test_overflow_skip.cpp:1217` names a statement that this ticket moves. The other pins belong to 73, 74 or stay.

## Contracts
- Every line printed by a check, its order with respect to the other lines, and the exit status stay equal. `tools/visual_check.sh` and the batteries parse them.
- Order of today, preserved here: scene, particle, depth, decal, lobe guide, RT and visibility checks, then the publication of the Hi-Z history, then the meshlet check, which prints that history, then the captures.
- Checks and captures may wait for the GPU. They never change what the next frame draws, except through the waits.
- A slot's counters are read before the slot is reused (`onSceneCounters`, 2496).
- The negative controls keep their options. They stay in the product (L10-09, not promoted).

## Solution
- `struct FrameObservation` (not `FrameRecord`: that name is taken by `src/diagnostics/frame_trace.h:49`): slot, frame index, presented frame, view, cut, history valid, jitter, input extent. Read-only.
- `SelfChecks` receives the modules at construction and has three entry points: `slotCompleted(slot)`, `submitted(observation)` and `finish()`, the last built on the tallies of ticket 42. It returns a failure; only the engine sets the exit status.
- `CaptureSet` owns the PNG, linear, reference and GPU-trace captures and the decision "capture this frame".
- `capture_signals.h` gets names for ids 0-12 and `captureSignalTraits(id)`, which returns scalar, level source and "needs final pipelines", or nothing for an unknown id. The engine keeps the only switch from id to texture and throws when an id has no producer.
- Rejected: one generic one-shot readback class for the four captures. They differ in format, slot rule and moment of writing; the common part is a buffer and a flag.
- Rejected: a list of polymorphic observers. There are two, known at compile time, with different inputs.

## Removable
Four decisions on literals, one fallback to a wrong image, 53 fields of `Engine` (moved, not deleted). Lines removed: not quantified.

## Callers, dependencies, risks
- `checkHotReloadCapture` (835) reads the PNG pixels: it moves with `CaptureSet`.
- `drainFrameReadbacks` (914) calls both `onFrameTimes` and `onSceneCounters` and stays in the engine as the one caller of `slotCompleted`.
- Ticket 43 adds the total rule "this id has a producer" and refuses unknown signals at start-up: the traits extend that table, they are not a second one; the empty result here is the second line of defence. F17 07b adds the ids 21-28.
- Risk: destruction order. Checkers hold references to modules and are destroyed first, as today (568-616).

## Metrics
- Initial: `Engine::frame` 747 lines, cyclomatic 304. Target: no `check*` body and no file writing in it; at least 45 fields fewer in `Engine`.
- `./phosphor quality diff --base <sha>`; `grep -c "captureLinearSignal *[=>]=" src/app/engine.cpp` from 11 lines to 0.

## Steps
### Step 1 — Table of the signals
- **Do:** add the names and a stub `captureSignalTraits` that returns the HDR entry for every id. `TEST_CASE("RF 72: ...")` holds one row per id from 0 to 28, taken from the four expressions of today, and two unknown ids.
- **Red:** rows 3, 7, 9, 12 and 15 (scalar), 14 (level) and the unknown ids fail.
- **Green:** `./build/linux/tests/phosphor_tests -tc="RF 72:*"` passes and the four expressions use the table.
- **Stop if:** two of the four expressions disagree on an id: report it, do not choose.
### Step 2 — CaptureSet
- **Do:** move the 9 fields and the capture code; `frame()` calls it once before the graph key and once after the submit.
- **Green:** `metal_syntax_check` exits 0; RF72-2 (coordinator) is 0.
- **Stop if:** a capture changes the graph key at a different frame than on the base.
### Step 3 — SelfChecks
- **Do:** move the 44 fields and the check functions, keeping the order in Contracts. Point the pin of `test_overflow_skip.cpp` to the new file, through the reader of ticket 02.
- **Green:** all suites pass; RF72-1 (coordinator) is 0.
- **Stop if:** a check writes a field read by the rendering of the next frame.

## Verification
- Regression: the two tests, every existing suite, the CPU tests of the runners.
- Formal: the signal table is a finite function, enumerated in full.
- Device (coordinator): RF72-1 and RF72-2 under API validation; `refactor_identity.py compare` against the parent with 0 differences.

## Done when
1. `ctest --test-dir build/linux -R phosphor_tests` passes and `metal_syntax_check` exits 0.
2. `grep -c "writePng" src/app/engine.cpp` prints 0.
3. The two gates are recorded.

## Rollback
Steps revert independently in reverse order. No later ticket needs step 3.

## Out of scope
- Options and corruption paths in the product: 64. The verdict rule: 42. The PNG lost on resize and failed writes: 33.
- Text pins on the transparency lane: 73. Pins on call order between modules: 74. The shared reader: 02.
- Publishing the Hi-Z history before every check: 74.

## Cold-read answer key
- Files touched: the eleven files of `owns`.
- First red test: `rf.72.signals` fails because the stub calls no signal scalar.
- Command that proves the ticket is written: `./build/linux/tests/phosphor_tests -tc="RF 72:*"` and `metal_syntax_check`.
- Stops: disagreeing signal rules; a moved recompile; a check that writes rendering state.
