```json plan-ticket
{
 "id": "32",
 "title": "A scripted camera cut resets every view that has not shown it",
 "epic": "R1",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "07",
   "why": "case list and comparison against the parent revision"
  }
 ],
 "needs": [
  "gpu-window"
 ],
 "decisions": [],
 "lane": "engine",
 "owns": [
  "src/renderer/pending_views.h",
  "src/app/engine.h",
  "src/app/engine.cpp",
  "tests/test_pending_views.cpp",
  "tests/CMakeLists.txt"
 ],
 "shares": [
  "src/app/engine.h",
  "src/app/engine.cpp",
  "tests/CMakeLists.txt"
 ],
 "anchors": [
  {
   "file": "src/app/engine.cpp",
   "find": "scripted = activeBench_->scriptedCamera(sceneTime_ + dt, pos, target, scriptedCut);",
   "why": "only product caller that receives the cut"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "currentView_ = post_ ? static_cast<u32>(presentedFrames_ % options_.temporalViews) : 0;",
   "why": "the shown view is known only here"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "const bool viewCameraCut=scriptedCut || (hizHistory().valid &&",
   "why": "first use of the cut"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "context_->submitFrame(frame);",
   "why": "the frame is delivered: the view has shown the cut"
  }
 ],
 "tests": [
  {
   "id": "rf.32.dropped_iteration",
   "level": "L1",
   "mutant": "clear the bit when it is read instead of when the frame is delivered: the first acquired frame after a dropped cut reports none"
  },
  {
   "id": "rf.32.second_view",
   "level": "L1",
   "mutant": "clear the whole mask at the first delivery: the second view reports no cut"
  }
 ],
 "gates": [
  {
   "id": "RF32-1",
   "level": "L2",
   "metric": "camera_cut in the capture metadata, first frame of each view after every phase change of --temporal-script with --temporal-views 2",
   "threshold": "true for every view and every change",
   "control": "parent revision: the second view reports false at the 2 s change"
  },
  {
   "id": "RF32-2",
   "level": "L3",
   "metric": "differing pixels against the parent revision, one-view cases of the list of ticket 07, no dropped drawable",
   "threshold": "0",
   "control": "the two-view --temporal-script capture after the 2 s change: more than 0 differing pixels"
  }
 ],
 "state": "draft"
}
```

## Classification

| Finding | Severity | Priority | Nature | Certainty |
|---|---|---|---|---|
| L12-01 | S2, close to S3 | P1 | bugfix | deduced from the source; the visible effect is a hypothesis |

## Objective
The first frame a view shows after a scripted cut resets that view's history.

## Evidence
- `src/app/engine.cpp:1616-1645`: `scriptedCut` is a local of one iteration.
- **Several views, nothing dropped.** `:1814` renders one view per frame, and history is per view (`engine.h:489-495`). Counterexample: cut at frame N on view 0; frame N+1 shows view 1 with `scriptedCut == false`.
- **Dropped drawable.** `:1784-1800` returns before the cut is used; the next iteration computes `false`.
- The fallback at `:1842-1844` needs more than 4 m or a front cosine below 0.9063. The `--temporal-script` jumps at 2 s and 6 s on bench 4 (2.25 m and 3.72 m, cosine above 0.98) stay below it. Clouds use only the declared cut (`atmosphere_passes.cpp:296`).
- Limit of the effect: these are test options, and the previous matrices are correct per view, so reprojection stays valid.

## Contracts
- `TestBench::scriptedCamera` documents that a cut resets the temporal history.
- One view and no dropped drawable: same decisions and same images as today.
- A cut resets each view once. A second cut before a view is shown still gives one reset for it.
- D06: this ticket keeps the current order. If 44 is adopted, the dropped case disappears and the view case still needs this ticket.

## Solution
The missing fact is one bit per view: "this view has not shown the last cut".

```cpp
struct PendingViews {
    u32 bits = 0;
    constexpr void raise(u32 views) { bits = (1u << views) - 1u; }        // views: 1..4
    constexpr bool pending(u32 view) const { return (bits >> view & 1u) != 0u; }
    constexpr void delivered(u32 view) { bits &= ~(1u << view); }
};
```

`Engine` raises it when the script reports a cut, reads it once `currentView_` is known (`viewCameraCut` and `explicitCut`), and clears the view's bit after `submitFrame`. A bench switch resets it to 0, because the scene epoch already resets every history. The header exists because the engine is not linked to the CPU tests.

Rejected: a camera segment reported by the benches and stored per view (the first version of this ticket). It touches fourteen files, a virtual method, a sentinel and a field in `HiZHistory` for the same result.

Rejected here: removing the three `mutable` fields (`culling_viz.h:64`, `lighting_validation.h:67`, `reflection_validation.h:49`). `scriptedCamera` has one product caller, `engine.cpp:1645`, which now stores the answer at once, so the fields no longer change any outcome. A pure answer would need a new signature in every bench that scripts a camera.

## Removable
Nothing. One 32-bit member is added.

## Callers, dependencies, risks
- Readers of the cut: `viewCameraCut` (Hi-Z, temporal, denoiser, shadows, metadata) and `explicitCut` (shadows, clouds). No other use of `scriptedCut` exists.
- 25 handles the clock reset that reaches one view only; it uses its own per-view record.
- 44 edits the same block and comes after.

## Metrics
- Initial: 1 of 2 views reset at a cut below the fallback threshold. Target: every view, once.

## Steps
### Step 1 — Encode the two counterexamples
- **Do:** write `tests/test_pending_views.cpp`: sequences of iterations with a view index and an acquired flag, and a `delivered` stub that clears every bit.
- **Red:** `rf.32.second_view` reports no cut on view 1.
- **Green:** all sequences of six iterations, for 1 to 4 views, with every combination of cut and dropped iterations, reset each view exactly once per cut, or once for several cuts it has not shown.
- **Stop if:** a sequence resets a view twice for one cut.

### Step 2 — Use it in the engine
- **Do:** make the four edits named in Solution.
- **Red:** on the parent revision RF32-1 shows `false` for the second view.
- **Green:** the full suite and `metal_syntax_check` pass; RF32-1 is true.
- **Stop if:** a path submits a frame without reaching the clear.

## Verification
- CPU: the exhaustive sequences of step 1, both mutants, the full suite, the syntax check.
- Formal: the sequences are the finite model; assumption: only a submitted frame counts as shown.
- Device, by the coordinator: RF32-1, RF32-2, and a run with `--debug-drop-drawable` placed on a cut frame.

## Done when
- `ctest --test-dir build --output-on-failure` exits 0 and `cmake --build build --target metal_syntax_check` succeeds.
- RF32-1 and RF32-2 are recorded.
- The multi-view captures change on purpose: a new base is recorded with the parent sha and the list of changed captures.

## Rollback
Revert step 2, then step 1, and restore the previous base of the listed captures.

## Out of scope
- Acquiring before simulating: 44. When motion should reset history: 45. Clock reset per view: 25.

## Cold-read answer key
- Files touched: the five owned files.
- First red test: `rf.32.second_view` fails because the stub clears every bit at the first delivery.
- Command: `ctest --test-dir build --output-on-failure`.
- Stops: double reset, submission that skips the clear.
