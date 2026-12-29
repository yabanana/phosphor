```json plan-ticket
{
 "id": "58",
 "title": "Remove the unused history timeline and the redundant slot flag of the linear ring",
 "epic": "R3",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its case list is used to capture the parent revision"}],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "temporal state",
 "owns": ["src/core/memory/linear_ring.h","src/core/memory/linear_ring.cpp","src/renderer/history_registry.h","src/renderer/history_registry.cpp","src/app/engine.cpp","src/platform/metal/post_processor.cpp","src/platform/metal/metalfx_denoise.cpp","src/platform/metal/gi_passes.cpp","src/platform/metal/shadow_passes.cpp","src/platform/metal/direct_lighting_passes.cpp","src/platform/metal/denoise_passes.cpp","src/platform/metal/atmosphere_passes.cpp","tests/test_temporal.cpp","tests/test_emissive_domain.cpp","tests/test_atmosphere.cpp"],
 "shares": ["src/app/engine.cpp","src/platform/metal/post_processor.cpp","src/platform/metal/metalfx_denoise.cpp","src/platform/metal/gi_passes.cpp","src/platform/metal/shadow_passes.cpp","src/platform/metal/direct_lighting_passes.cpp","src/platform/metal/denoise_passes.cpp","src/platform/metal/atmosphere_passes.cpp","tests/test_temporal.cpp","tests/test_atmosphere.cpp","tests/test_emissive_domain.cpp"],
 "size_waiver": "One signature loses one argument: eight callers and three test files change by one or two calls each and must change in the same commit to compile.",
 "anchors": [
  {"file":"src/renderer/history_registry.h","find":"u64 scene = 0, generation = 0, lastReader = 0, lastWriter = 0;","why":"the two fields to remove"},
  {"file":"src/renderer/history_registry.cpp","find":"void HistoryRegistry::read(u32 view, u64 submission) {","why":"the function to remove"},
  {"file":"src/core/memory/linear_ring.cpp","find":"if (slotUsed_[slot]) tail_ = std::max(tail_, frameEnds_[slot]);","why":"the test that never matters"},
  {"file":"src/app/engine.cpp","find":"hizRegistry_.read(currentView_,frame.index+1);","why":"caller pattern read then write"},
  {"file":"src/platform/metal/post_processor.cpp","find":"histories_.read(view_, frame_ + 1);","why":"caller pattern read then write"},
  {"file":"tests/test_temporal.cpp","find":"CHECK(registry.begin(0, extent, 1).requiredCompletion == 3);","why":"the only reader of requiredCompletion"}],
 "tests": [
  {"id":"rf.58.history.resets","level":"L1","mutant":"leave valid = true in invalidate(): the begin after a changed extent no longer reports reset"}],
 "gates": [
  {"id":"RF58-1","level":"L2","metric":"differing pixels between the parent revision and this commit, both captured with the case list of ticket 07 plus its first cached case with --resize-every 4, API validation on","threshold":"0 pixels, exit code 0, no validation message","control":"a build whose write() does not set valid: every frame resets and the images must differ"}],
 "state": "draft"
}
```

## Classification
- L13-04, `slotUsed_` of `LinearRing` · S4 · P3 · behaviour-preserving · proven by argument · step 1.
- L13-02, timeline of `HistoryRegistry` · S3 · P2 · behaviour-preserving · proven on the model for the calls of the product; readers searched in the source · step 2.

## Objective
`HistoryRegistry` and `LinearRing` keep only state that can change an observable result.

## Evidence
- `src/core/memory/linear_ring.cpp:27`: the flag of a slot is false only while its end is still 0 (constructor and `reset`), and `max(tail_, 0)` is `tail_`. The flag decides nothing.
- `src/renderer/history_registry.h:19,27` and `history_registry.cpp:34,38,44`: `lastReader` and `lastWriter` feed only `requiredCompletion` and two exceptions.
- `requiredCompletion` of this class is read only at `tests/test_temporal.cpp:20`.
- Nine sites call `read` and then `write` with frame index + 1: `src/app/engine.cpp:2299-2300`; in `src/platform/metal/`: `post_processor.cpp:389-390`, `metalfx_denoise.cpp:604`, `gi_passes.cpp:164`, `shadow_passes.cpp:680`, `direct_lighting_passes.cpp:416`, `denoise_passes.cpp:217`, `atmosphere_passes.cpp:404,427`. One site only writes: `gi_passes.cpp:146`.
- With an increasing frame index, `lastReader <= lastWriter` always holds, neither exception can be thrown and `requiredCompletion` equals `lastWriter` (`../proofs/L13-history-timeline.py`; the write-only site was checked with the invariant weakened from equality to `<=`).
- The comment at `history_registry.h:8-9` says that the backend waits for `requiredCompletion`. No code does.

## Contracts
- `begin()` returns the same `reset`, `generation` and `reason` for every sequence of begin, write and invalidate. The reason priority stays: explicit reset, camera cut, scene, resolution, in this order from strongest to weakest.
- A history is not valid until it has been written; `invalidate` clears `valid` and `sample` and increments `generation`.
- `generation` stays a public value: shaders receive it as the history epoch.
- GPU ordering of histories comes from the render graph barriers, not from this class. This ticket does not change it.
- `LinearRing` returns the same offsets, refusals and statistics for every sequence of calls.
- `lastReader` of `src/renderer/rt_scene.h` and `requiredCompletion` of `src/renderer/shadow_settings.h` are other types and stay.

## Solution
- Ring: delete `slotUsed_` and make line 27 unconditional.
- Registry: delete `lastReader`, `lastWriter`, `Decision::requiredCompletion` and `read()`. `write` becomes `write(u32 view, const float* viewProjection)`. The header comment says: "One temporal state per view. The render graph orders the GPU accesses."

Rejected: keep the exceptions as assertions against misuse. No caller can trigger them, and the graph would not honour the order they describe. If a view ever has more than one timeline, the ordering belongs to the graph.

## Removable
- State: 1 vector of flags in the ring; 2 `u64` per view in the registry; 1 field of `Decision`.
- Code: 1 function, 2 exceptions, 9 `read` calls, 1 argument in 10 `write` calls. Lines: not quantified, because several call sites share a line with other code.

## Callers, dependencies, risks
- Many tickets change the same pass files (18, 24, 25, 45, 46, 53). The edits here are single calls: merge this ticket early or rebase it last, never in the middle of one of those lanes.
- Ticket 40 changes the barriers. The two are independent.
- Risk: a `write` call is lost while editing a long line. Then the history never becomes valid and every frame resets. RF58-1 and the count of `write` calls (10 before, 10 after) detect it.
- `post_processor.cpp` still needs `frame_` for the debug worker crash (line 429).

## Metrics
| Count | Now | After |
|---|---|---|
| `grep -c slotUsed_` in `linear_ring.h` + `linear_ring.cpp` | 5 | 0 |
| Fields of `HistoryRegistry::View` | 9 | 7 |
| Product calls of `HistoryRegistry::read` | 9 | 0 |
| Product calls of `HistoryRegistry::write` | 10 | 10 |

Compare with `./phosphor quality diff --base` between the parent and the result: no new diagnostic. No time saving is claimed.

## Steps
### Step 1 — Ring flag
- **Do:** delete `slotUsed_` and make line 27 unconditional.
- **Red:** none by value: no outcome changes. The six existing cases of `tests/test_linear_ring.cpp`, one of them randomised against live ranges, are the characterisation.
- **Green:** they pass unchanged before and after.
- **Stop if:** one of them needs an edit.

### Step 2 — Timeline of the registry
- **Do:** first rewrite the existing case "history has per-view ownership, explicit resets and GPU timeline requirements" of `tests/test_temporal.cpp` as `rf.58.history.resets`: keep its reset checks, drop lines 19-22 (they test only the removed fields), add an `invalidate` followed by a begin with the same key. Then change the class, the callers and the tests in one commit.
- **Red:** none by value; show that the case can fail with the mutant of the test table.
- **Green:** the same expected resets, generations and samples before and after. Only the arguments of `write` and the `read` calls change.
- **Stop if:** a caller uses `requiredCompletion` or relies on an exception of `write`.

## Verification
- Argument: the removed fields appear in no expression of `reset`, `generation`, `reason`, `sample` or `valid`. The exceptions cannot be thrown with an increasing frame index (`../proofs/L13-history-timeline.py`, invariant `lastReader <= lastWriter`). Assumption: one ordered queue per registry.
- CPU: `phosphor_tests`, `metal_syntax_check` for the backend files.
- Device, coordinator: RF58-1.

## Done when
1. `phosphor_tests` passes, including `rf.58.*`.
2. `cmake --build build/linux --target metal_syntax_check` exits 0.
3. `grep -rnE "slotUsed_|([hH]istor(y|ies)_?|[rR]egistr(y_|ies\[sig\]))\.read\(" src` prints nothing; `grep -rn "lastReader" src` prints only `rt_scene` files; the calls of `HistoryRegistry::write` are still 10.
4. RF58-1 is recorded by the coordinator.

## Rollback
Two independent commits: ring, registry. The registry commit is reverted as a whole, because the signature and its callers change together. No stored data or shader layout is involved.

## Out of scope
- When a history must reset: tickets 45 and 46. Identity stored per pixel: ticket 63. Shadow cache state and its `requiredCompletion`: ticket 56. Pipeline registry flags: ticket 17.

## Cold-read answer key
- Files touched: two classes, eight callers, three test files.
- First red test: none by value; `rf.58.history.resets` is green before and after and fails with its mutant.
- Command that proves the ticket is written: `phosphor_tests` and the two searches.
- Stops: a ring test that needs an edit, a different reset decision, a caller of the removed field.
