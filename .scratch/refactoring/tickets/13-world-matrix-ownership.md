```json plan-ticket
{
 "id": "13",
 "title": "The CPU matrix is sent when a slot stops being computed on the GPU",
 "epic": "R1",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [{"id":"07","why":"its tool and case list capture the parent revision and compare two folders"}],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "scene-store",
 "owns": ["src/renderer/scene_store.cpp","src/renderer/scene_store.h","tests/test_scene_store.cpp"],
 "shares": ["src/renderer/scene_store.cpp","src/renderer/scene_store.h","tests/test_scene_store.cpp"],
 "anchors": [
  {"file":"src/renderer/scene_store.cpp","find":"if (sameBytes(cur, gi)) return;","why":"the early exit that loses the change of owner"},
  {"file":"src/renderer/scene_store.cpp","find":"if (en.d.depth == 0 && !en.d.motion) std::memcpy(gi.modelMatrix","why":"where the identity placeholder is written"},
  {"file":"src/renderer/scene_store.cpp","find":"} else if (od.depth != nd.depth) {","why":"reconcile knows the old and the new decision here"},
  {"file":"tests/test_scene_store.cpp","find":"TransformComponent randomXf() {","why":"generator that never produces the exact identity"},
  {"file":"tests/test_scene_store.cpp","find":"TEST_CASE(\"scene store: simulated GPU world matrices follow the hierarchy through changes\")","why":"existing test with the simulated GPU"}],
 "tests": [
  {"id":"rf.13.motion_to_root","level":"L1","mutant":"remove the ownership mark: no instance record is sent and the simulated GPU keeps the last orbit position"},
  {"id":"rf.13.child_to_root","level":"L1","mutant":"mark only slots that had motion: the detached child keeps the parent's translation (3, 4, 5)"},
  {"id":"rf.13.subtree","level":"L1","mutant":"mark the slot but not its children: the grandchild keeps the old world matrix"},
  {"id":"rf.13.static_is_free","level":"L1","mutant":"mark every root at every reconcile: a touched but unchanged root sends one record instead of none"}],
 "gates": [
  {"id":"RF13-1","level":"L2","metric":"--debug-gpu-scene result and different pixels against the parent revision over the case list of ticket 07 (bench 8 is in it)","threshold":"check passes and 0 different pixels","control":"--debug-gpu-scene-corrupt delta must fail the check"}],
 "state": "draft"
}
```

## Classification
- Findings: L03-01 · severity S2 · priority P1 · nature bugfix · certainty empirical (probe with the simulated GPU of the tests) and proved on a finite model.
- Latent, reachable only through the ECS API: in `src` no code removes a HierarchyComponent or a MotionComponent from a live entity; only tests do. No scene of today shows the error.

## Objective
After every sync the GPU world matrix of a root without motion equals its `TransformComponent::worldMatrix`, also when the slot was computed on the GPU in the previous frame.

## Evidence
All in `src/renderer/scene_store.cpp`.
- `writeRecords` (1455-1456) stores the identity as a placeholder for slots the GPU computes: children and roots with motion.
- `setInstance` (1392) returns when the new record equals the mirror. If the entity becomes a plain root and its matrix is the identity, record and placeholder are equal: no delta is sent and the GPU keeps the last computed matrix. The identity is the default of `TransformComponent` (`src/scene/components.h:15`).
- `reconcile` (1597-1653) sees both decisions but marks only the bucket, the depth counters and the CSR.
- Probe `../proofs/L03-probe-matrix.cpp`: motion removed gives a GPU translation of (4.51, 2.5, 4.92) instead of 0; parent removed keeps (3, 4, 5). The error is still there two frames later and `verifyAgainstEcs` answers "ok", because it compares the mirror. Control: a translated matrix sends one record and is right.
- Model `../proofs/L03-matrix-ownership.py`: one slot, matrices {identity, other}. The current rule violates the invariant on the transition computed to root; the corrected rule holds on every reachable state.

## Contracts
- An unchanged entity costs no record and no bytes ("a static scene produces no records" in the same test file).
- The matrix of a computed slot in the mirror stays the identity: `transforms.metal` and the whole-copy path rely on it.
- A whole copy with `wholeUploadRoots` stays correct and needs no change.
- Slots do not move; draw order and buckets are unchanged.

## Solution
In `reconcile`, after the records are written: if the entity keeps the same slot, was computed (`od.depth > 0 || od.motion`) and is now a plain root, mark the instance record dirty, and mark it as a dirty parent when it has live children. The transition is the only event in which equal bytes do not mean equal GPU content.

The opposite transition is already safe: becoming a child changes the node record, which marks the parent; a root with motion is recomputed every frame.

Rejected: an explicit ownership field compared with the record. It removes the convention "identity means not mine", but the field must be kept beside every record and read by verify, build and the whole-copy path, for one transition that `reconcile` already sees.

## Removable
Nothing. The fix adds about three lines and no state.

## Callers, dependencies, risks
- Consumers of the matrix: instance cull, vertex and mesh shaders, acceleration structures, shadow casters. All read the same buffer; none needs a change.
- Risk: a double mark. `markInst` and `markDirtyParent` already ignore repeated marks; the test of the static scene checks the cost.
- Ticket 90 changes who owns the matrix in the component and is built on this rule. Ticket 79 moves code of the same file and follows this one.

## Metrics
- Records sent at the transition with an identity matrix: 0 today, 1 required (`stats().instanceRecords`).
- Records in a static frame: 0 before and after.
- Wrong world matrices in the probe: 6 today, 0 required.

## Steps
### Step 1 — Encode the counterexample
- **Do:** add the four tests with the `World` and `Sim` helpers, each with a non-identity control.
- **Red:** `rf.13.motion_to_root`: expected translation (0,0,0), today the last orbit position; `rf.13.child_to_root`: expected (0,0,0), today (3,4,5).
- **Green:** the controls and `rf.13.static_is_free` already pass.
- **Stop if:** the identity case passes before the fix: the counterexample is not reproduced.

### Step 2 — Mark the change of owner
- **Do:** add the rule of "Solution" to `reconcile`; state the invariant once in the header where the placeholder is described (72-76).
- **Red:** the two tests of step 1 and `rf.13.subtree`.
- **Green:** all four pass; the byte comparison of the churn tests stays green.
- **Stop if:** an existing test counts one more record in a frame without this transition.

### Step 3 — Let the churn reach the case
- **Do:** make `randomXf` return the exact identity in a small share of the draws.
- **Red:** with the rule of step 2 removed, the churn test must fail on a world matrix. Record that run as the negative control.
- **Green:** the churn tests pass with the rule in place.
- **Stop if:** the changed random sequence breaks an unrelated expectation: it hides a second defect, report it.

## Verification
- Formal: the model covers one slot and the four transitions between computed and root. It assumes that a dirty record reaches the GPU and that the kernel writes only computed slots; the second assumption is checked by the simulated GPU of the tests, not by the model.
- Regression: churn and hold fuzz (`tests/test_scene_store_hold_fuzz.cpp`) with their default seeds.
- Device checks for the coordinator: RF13-1.

## Done when
1. `cmake --build build/f16-writer-asan --target phosphor_tests`: exit 0.
2. `build/f16-writer-asan/tests/phosphor_tests -tc="rf.13.*"`: exit 0, no sanitizer report.
3. `ctest --test-dir build/f16-writer --output-on-failure`: exit 0.
4. `python3 -I .scratch/refactoring/proofs/L03-matrix-ownership.py`: the corrected rule holds, the original one is reported as violated.
5. The coordinator records RF13-1.

## Rollback
Revert step 2 together with steps 1 and 3; the tests fail without it. No data or interface depends on the change.

## Out of scope
- `worldMatrix` meaning local for children, and lights under a parent: ticket 90.
- Parent identity after a recycled id: ticket 30.

## Cold-read answer key
- Files touched: `src/renderer/scene_store.cpp`, `src/renderer/scene_store.h` (comment), `tests/test_scene_store.cpp`.
- First red test: `rf.13.motion_to_root`, because the record equals the placeholder and is not sent.
- Command that proves the ticket is written: command 2 of "Done when".
- Stops: the counterexample does not reproduce, or a static frame sends a record.
