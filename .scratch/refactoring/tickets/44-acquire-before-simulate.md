```json plan-ticket
{
 "id": "44",
 "title": "Acquire the frame before any mutation: an iteration without a drawable loses neither input nor time",
 "epic": "R2",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"runs that never lose a drawable must keep identical images"},
  {"id":"32","why":"the default until this decision is taken is the persistent camera cut, and 32 rewrites the same cut code"}
 ],
 "needs": ["owner","gpu-window","quiet-window"],
 "decisions": ["D06"],
 "lane": "engine-orchestration",
 "owns": ["src/app/engine.cpp","src/app/engine.h","src/app/engine_f16_oit.cpp","src/core/input.h","src/core/input.cpp","src/core/timer.h","tests/test_blend_gate.cpp","tests/test_lost_frame.cpp","tests/CMakeLists.txt"],
 "shares": ["src/app/engine.cpp","src/app/engine.h","src/app/engine_f16_oit.cpp","tests/test_blend_gate.cpp","tests/CMakeLists.txt"],
 "size_waiver": "nine files: the input and time rules need one portable test file and its registration; without them the reorder would drop input at every lost drawable",
 "anchors": [
  {"file":"src/app/engine.cpp","find":"const bool acquired = !debugDropDrawable() && context_->beginFrame(frame);","why":"the acquisition that moves before the camera"},
  {"file":"src/app/engine.cpp","find":"sceneTime_ += dt;","why":"time advances today before the frame is known to exist"},
  {"file":"src/app/engine.cpp","find":"input_->resetFrameState();","why":"runs after every iteration, presented or not"},
  {"file":"src/app/engine.cpp","find":"if (store_->stats().hasGpuWork()) store_->requestFullUpload();","why":"the recovery that becomes unnecessary"},
  {"file":"src/app/engine_f16_oit.cpp","find":"void Engine::noteF16UnacquiredSync() {","why":"the second recovery, removed"},
  {"file":"tests/test_blend_gate.cpp","find":"bool unacquiredHolds(const std::string& engine, const std::string& lane, const std::string& header) {","why":"the pin of the recovery branch, rewritten"}
 ],
 "tests": [
  {"id":"rf.44.order","level":"L1","mutant":"move sceneTime_ += dt back above the acquisition in Engine::frame: the order check fails"},
  {"id":"rf.44.input","level":"L1","mutant":"clear the mouse motion in consumeKeyPresses(): motion 3, lost iteration, motion 4 gives 4 instead of 7"},
  {"id":"rf.44.time","level":"L1","mutant":"return 0 from carriedInterval() for a lost iteration: the next presented step misses the lost interval"}
 ],
 "gates": [
  {"id":"RF44-1","level":"L2","metric":"pixels that differ at the same presented frame between --debug-drop-drawable 5 and no drops, on a moving bench with --fixed-timestep","threshold":"0","control":"the binary of the parent revision must differ, because its scene time advances on the dropped iterations"},
  {"id":"RF44-2","level":"L3","metric":"p95 frame time, windowed with vsync, against the parent revision","threshold":"open:the noise of paired runs of the parent on the same day","control":"--debug-frame-delay-ms 2 on the new binary must be detected"}
 ],
 "state": "draft"
}
```

> **Declined by the owner on 2026-12-22 (D06).** Kept as analysis; do not implement.

## Classification
| finding | severity | priority | nature | certainty |
|---|---|---|---|---|
| L01-04 | S2 | P1 | **contract change** (step 2), then behaviour-preserving removal (step 3) | deduced from source |

Implements option B of D06, still the owner's decision. If the answer is no, 44 and 44a are closed as declined: 32 already keeps the camera cut, and 74 is cut with the acquisition where it is now.

## Objective
Slot and drawable are acquired before the camera, the bench, the time or the scene change. An iteration without a drawable changes nothing on screen or in the scene, and what the user did in it reaches the next presented frame.

## Evidence
- `Engine::frame` (`src/app/engine.cpp`) moves the camera (1613-1685), updates the bench (1692), advances `sceneTime_` (1715) and syncs the scene (1726) before `beginFrame` (1784).
- Counterexample: fixed step, one drawable lost before presented frame N. `presentedFrames_` did not advance, `sceneTime_` did: frame N shows a later state than in a run without losses.
- The scene deltas of the lost sync are recovered by `SceneStore::requestFullUpload` (1791), the particle step by `ParticlePasses::dropUnsubmittedSync` (`src/app/engine_f16_oit.cpp:503`), the proxy check by `noteUnacquired` (1796), the gate counters by `noteF16UnacquiredSync` (1797).
- `run()` clears mouse motion and wheel after every iteration (710) and passes only the interval of the current one (703-708). Today the camera has already used both. With the acquisition first and nothing else, each lost drawable would drop them.

## Contracts
- **Changes:** with a hidden or occluded window the simulation stops; today it goes on. The state at presented frame N is a function of the presented frames, their input and their steps.
- Mouse motion and wheel accumulate until a presented frame has used them. A key press is seen once, in its own iteration: `handleShortcuts` runs before `frame()`, and a repeated press would arm a GPU capture again.
- The real interval of lost iterations is added to the next presented step, up to a limit. With `--fixed-timestep` nothing is added. Without losses the step is unchanged, however long the frame.
- No scene delta is ever lost; a slot is reused only after its frame has completed (`src/platform/metal/metal_context.cpp:283-292`); events and resizing are handled before `frame()`.
- `setDisplaySyncEnabled` and `configureDisplayOutput` (1773-1779) must stay before the acquisition: they move with it. `pollShaderReload` and `PipelineCache::beginFrame` (1604-1610) stay first.
- `--debug-drop-drawable` remains, as the way to test the property.

## Solution
- Order in `frame()`: pipelines, display settings, `beginFrame`; if it fails release the pool and return false; then camera, bench, time, sync and the rest as today. `frameWait_` keeps measuring only the acquisition.
- `Input::resetFrameState` splits in two: `consumeKeyPresses()` at the end of `processEvents`, `consumeMotion()` only after a presented frame.
- `carriedInterval(carried, measured, presented)` in `core/timer.h`: 0 after a presented frame, else `min(carried + measured, limit)`. `run()` keeps the one value and adds it to the measured step. The limit is 1 s, the time after which `nextDrawable` gives up according to Apple's documentation: one failed acquisition loses nothing, a long absence does not become one long step. The writer checks that number in the documentation.
- Rejected: option A, keep the order and complete each recovery. It has already needed four mechanisms, and each new module with per-frame state needs one more.
- Rejected: split `beginFrame` into slot wait and `nextDrawable`. A second failure point after the simulation brings the recovery back.

## Removable
The body of the branch without a drawable (four recoveries), `noteF16UnacquiredSync`, `reacquireFulls_`, `kReacquireFullLogs` and the forced-full log (1804-1811). The mechanisms behind them go with 44a.

## Callers, dependencies, risks
- The RT proxy reload (1754-1765) now runs with the frame's command buffer open. `waitIdle` waits for submitted frames only, and `flushUploads` uses its own command buffer (`metal_context.cpp:491-512`). The writer re-reads `AccelerationStructures::loadScene` for a wait on the frame being recorded.
- The drawable is held during simulation and sync. With few drawables this can lower throughput: RF44-2 decides.
- **Two tickets, one integration.** With this ticket alone twelve steps of `tools/f16_battery/46c.json` turn red (OIT5-h to -q, -v, -w), because they require the repair. 44 and 44a are separate commits and reviews, merged together; the device gates of both run on the merged revision.
- Tickets 70 to 74 edit the same function: this one goes first.

## Metrics
- Initial: 4 recovery calls, 1 branch with 3 decisions. Target: 0 calls, 0 decisions, 1 carried value.
- `./phosphor quality diff --base <sha>` on `Engine::frame` (cyclomatic 304 at the base).

## Steps
### Step 1 — Input and time of a lost iteration
- **Do:** split the input reset, still clearing both parts on every iteration, and add `carriedInterval` as a stub that returns 0. `TEST_CASE("RF 44: ...")` feeds a real `Input` and the function with: motion, lost, motion, presented; a key press followed by two lost iterations; lost intervals below and above the limit.
- **Red:** the carried interval is 0.
- **Green:** `./build/linux/tests/phosphor_tests -tc="RF 44:*"` passes; the engine behaves as before. The camera still runs before the acquisition here, so keeping the motion of a lost iteration would apply it twice.
- **Stop if:** `isKeyPressed` has a reader outside `handleShortcuts`.
### Step 2 — Acquire first
- **Do:** rewrite `unacquiredHolds` so that it expects `pool->release();returnfalse;` as the whole branch and the acquisition before `activeBench_->update(` and `sceneTime_+=dt;`. Then move the block, use the carried interval and, in the same commit, call `consumeMotion()` only after a presented frame.
- **Red:** the rewritten check fails on the current source: the time advances first.
- **Green:** `-tc="F16 22c*"` passes and `metal_syntax_check` exits 0.
- **Stop if:** a mutation is still possible before the new acquisition (list every write between the start of `frame()` and `beginFrame`).
### Step 3 — Remove the engine side of the recovery
- **Do:** delete `noteF16UnacquiredSync`, `reacquireFulls_`, `kReacquireFullLogs` and their logs. Keep `sceneSamples_.unacquiredFrames` at 0 until 44a removes the report field.
- **Green:** the suite passes; a search for `requestFullUpload`, `dropUnsubmittedSync` and `noteUnacquired` in `src/app` finds nothing.
- **Stop if:** any of them has a caller that is not the lost drawable.

## Verification
- Regression: the lost-iteration replays in `tests/test_scene_store.cpp` and `tests/test_particle_step.cpp` stay green until 44a removes them.
- Formal: two events, acquired and lost. A lost event changes only the pending motion and the carried interval; the assumption is that `beginFrame` returning false affects only its counter and completed slots.
- Device (coordinator): RF44-1 on bench 8 with `--churn 64` and on a particle scene; `refactor_identity.py compare` against the parent without drops: 0 differences; a window hidden and shown again by hand; RF44-2.

## Done when
1. `ctest --test-dir build/linux -R phosphor_tests` passes and `metal_syntax_check` exits 0.
2. The owner has accepted the contract change of D06.
3. RF44-1 is 0 and RF44-2 is inside the noise.
4. The coordinator has added to `CLAUDE.md` the rule "no mutation before the acquisition".

## Rollback
Revert 44a first, then the commits of this ticket. Reverting only this ticket loses scene deltas.

## Out of scope
- The repair functions, their flags, report keys, tests and battery steps: 44a. The scripted cut: 32. Phases of `frame()`: 74.

## Cold-read answer key
- Files touched: the nine files of `owns`.
- First red test: `rf.44.time`, because the stub returns 0.
- Command that proves the ticket is written: `./build/linux/tests/phosphor_tests -tc="RF 44:*,F16 22c*"`.
- Stops: a mutation before the acquisition; a second reader of key presses; the owner has not decided D06.
