```json plan-ticket
{
 "id": "44a",
 "title": "Remove the repair of lost iterations: no whole-mirror request, no step rewind, no proxy redo",
 "epic": "R3",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"44","why":"after it no iteration mutates state and then fails to acquire, so nothing calls the repair; both merge together"}
 ],
 "needs": ["owner","gpu-window"],
 "decisions": ["D06"],
 "lane": "engine-orchestration",
 "owns": ["src/renderer/scene_store.h","src/renderer/scene_store.cpp","src/renderer/scene_upload_route.h","src/renderer/emitter_table.h","src/renderer/emitter_table.cpp","src/renderer/particle_step_control.h","src/renderer/particle_step_control.cpp","src/renderer/rt_proxy_transition.h","src/renderer/rt_proxy_transition.cpp","src/platform/metal/gpu_scene_buffers.h","src/platform/metal/gpu_scene_buffers.cpp","src/platform/metal/particle_passes.h","src/platform/metal/particle_passes.cpp","src/diagnostics/bench_report.h","src/diagnostics/bench_report.cpp","src/diagnostics/frame_trace.h","src/app/engine.h","src/app/engine.cpp","tests/test_scene_store.cpp","tests/test_particle_step.cpp","tests/test_rt_proxy_transition.cpp","tests/test_f16_report.cpp","tests/test_blend_gate.cpp","tests/test_transparent_order_icb.cpp","tools/f9_check.py","tools/f16_battery/46c.json","tools/f16_battery/patches/OIT5.drop-drawable-nofull.patch","tools/f16_battery/patches/OIT5.transition-noscatter.patch"],
 "shares": ["src/renderer/scene_store.h","src/renderer/scene_store.cpp","src/renderer/scene_upload_route.h","src/renderer/emitter_table.h","src/renderer/emitter_table.cpp","src/renderer/particle_step_control.h","src/renderer/particle_step_control.cpp","src/renderer/rt_proxy_transition.h","src/renderer/rt_proxy_transition.cpp","src/platform/metal/gpu_scene_buffers.h","src/platform/metal/gpu_scene_buffers.cpp","src/platform/metal/particle_passes.h","src/platform/metal/particle_passes.cpp","src/diagnostics/bench_report.h","src/diagnostics/bench_report.cpp","src/diagnostics/frame_trace.h","src/app/engine.h","src/app/engine.cpp","tests/test_scene_store.cpp","tests/test_particle_step.cpp","tests/test_rt_proxy_transition.cpp","tests/test_f16_report.cpp","tests/test_blend_gate.cpp","tests/test_transparent_order_icb.cpp","tools/f9_check.py","tools/f16_battery/46c.json","tools/f16_battery/patches/OIT5.drop-drawable-nofull.patch","tools/f16_battery/patches/OIT5.transition-noscatter.patch"],
 "size_waiver": "28 files: one mechanism crosses store, particles, proxy check, report and two runners; the runners parse the symbols that the engine stops printing, so engine and expectations change in the same merge",
 "anchors": [
  {"file":"src/renderer/scene_store.cpp","find":"void SceneStore::requestFullUpload() { impl_->fullRequested_ = true; }","why":"the request without a caller after 44"},
  {"file":"src/renderer/particle_step_control.cpp","find":"void ParticleStepControl::dropUnsubmittedSync() {","why":"the particle repair"},
  {"file":"src/renderer/rt_proxy_transition.cpp","find":"void RtProxyTransitionCheck::noteUnacquired() {","why":"the repair of the self check"},
  {"file":"src/app/engine.cpp","find":"if (st.ownStructure) ++ss.structureChanges;","why":"the flag that becomes equal to structure"},
  {"file":"tests/test_f16_report.cpp","find":"\"unacquired_frames\", \"forced_full_uploads\", \"full_upload_frames\"};","why":"the exact key set of the scene object"},
  {"file":"tools/f9_check.py","find":"dropped = Case(\"transition-drop\", [], transition=\"mask\", drop=True, require_zero_allocations=False)","why":"the fixture of the drop cases"}
 ],
 "tests": [
  {"id":"rf.44a.report-keys","level":"L1","mutant":"leave forced_full_uploads in the report writer: the exact key set of the scene object differs"},
  {"id":"rf.44a.own-change","level":"L1","mutant":"drop fullMaterials from instancesOrMaterialsChanged(): a sync that sends whole material buffers reports no change"} ],
 "gates": [
  {"id":"RF44a-1","level":"L2","metric":"GPU-SCENE check failures and whole-mirror uploads in the converted steps OIT5-h, -j, -k, -l and -p of 46c (runs with --debug-drop-drawable)","threshold":"0 failures; full_upload_frames empty, except the one realloc entry of OIT5-p","control":"a scratch build that updates the bench and syncs the store in the branch without a drawable must fail the GPU-SCENE check"},
  {"id":"RF44a-2","level":"L2","metric":"failures of the plain proxy-transition cases of tools/f9_check.py, native and Apple9","threshold":"0","control":"a scratch build whose instancesOrMaterialsChanged() ignores the two full flags must fail the full-upload case"}
 ],
 "state": "draft"
}
```

> **Declined by the owner on 2026-12-22 (D06).** Kept as analysis; do not implement.

## Classification
| finding | severity | priority | nature | certainty |
|---|---|---|---|---|
| L01-04, second half | S3 | P2 | behaviour-preserving removal; two report keys and two line fields go away on purpose | callers listed by search; equivalence of the flags deduced from source |

## Objective
The code that repairs a lost iteration disappears with the possibility of losing one, together with the flags that exist only to describe the repair.

## Evidence
- After 44 the calls at `src/app/engine.cpp:1791`, 1796 and 1797 are gone. A search finds no other product caller of `requestFullUpload`, `dropUnsubmittedSync` or `noteUnacquired`.
- Store: `fullRequested_` (`scene_store.cpp:324`), consumed at 2239-2243, forces `fullAll_`. `forcedFull`, `ownStructure`, `hasGpuWork()` and the stored `instancesOrMaterialsChanged` (`scene_store.h:111-128`) only separate a sync's own changes from the forced ones.
- Particles: `rewindStep` (`emitter_table.cpp:170`) needs two "before" fields per slot; `heldLast_` serves `dropUnsubmittedSync` alone.
- Proxy check: undo, redo, two alternating value sets, a second prepared material and two counters (`rt_proxy_transition.cpp:28-30`, 77, 89-104, 107, 129-139, 151) exist to repeat an edit that was lost.
- **Not separable from 44.** The CPU suites are green with the repair present and unused. The device runners are not: with 44 alone these steps of `tools/f16_battery/46c.json` turn red: h, i, j, k, l, n, p, q (they require the whole-mirror line), o (it requires 4 unacquired frames), m and w (patches of removed text), v (the f9 drop cases require `forced_full >= 1`). So 44 and 44a are separate commits in one merge.

## Contracts
- A first build, a reallocation, a bench switch and a spike over the staging threshold still upload the whole mirror, with the same reason names.
- `scene.structure_changes` counts the same events: without forced uploads `ownStructure` equals `structure`. Proof: `finish` sets them to `structure_ || ownFull` and `structure_ || fullAll_`, and `ownFull` is `fullAll_` before the override that is removed.
- The RT proxy rescan runs on the same syncs: without a forced upload the stored flag equals "full instances, full materials or their records" (`scene_store.h:112-114`; test at `tests/test_scene_store.cpp:900`).
- `--debug-drop-drawable` and its log line stay: they test the property of 44.
- The "lost step" error of `syncF16Particles` stays: it is the check that fails if a mutation ever returns before the acquisition.
- **Changes:** the report loses `scene.unacquired_frames` and `scene.forced_full_uploads`; the `RT-PROXY-TRANSITION` line loses `forced_full` and `unacquired_redo`. Readers found: `46c.json`, `f9_check.py` and the tests listed in `owns`.

## Solution
Delete, one mechanism per commit, from the consumer to the source. `instancesOrMaterialsChanged` becomes a const function of the counters. `WholeUploadGate::route` loses its `forced` argument and `WholeUploadForced` disappears.
- Rejected: keeping `requestFullUpload` for future use. It has no caller, and it keeps three flags whose only meaning is its exception.
- Rejected: keeping the two report keys at 0. A key that cannot change informs nobody.

## Removable
- Functions: `requestFullUpload`, `fullUploadRequested`, `hasGpuWork`, `dropUnsubmittedSync` (two classes), `rewindStep`, `noteUnacquired`.
- State: `fullRequested_`, `forcedFull`, `ownStructure`, one stored flag; `heldLast_`, two fields per emitter slot; `undo_`, `promotedThisSync_`, `redoMaterial_`, `originalMaterialIndex_`, `checkFrame_`, two proxy counters; two report counters and their samples.
- Tests of the removed code: `test_scene_store.cpp` 748, 770, 807, 828, 861, 919, 987, 1006; `test_particle_step.cpp:406`; `test_rt_proxy_transition.cpp` 107, 141, 198, 247.
- Runner: the 8 drop cases (4 transitions, 2 families) and steps m, n, v, w of 46c with their two patches.

## Callers, dependencies, risks
- `beforeSync` no longer needs the store: its call and the pin in `tests/test_blend_gate.cpp` C3 change. Pins on `route(` in `tests/test_transparent_order_icb.cpp:399` and on the forced log in `test_blend_gate.cpp:1819` change too.
- A `reject` of the whole-mirror line would be vacuous once the line is gone. The converted steps check `full_upload_frames` and the GPU-SCENE result instead.
- In OIT5-q the log order becomes drop, burst, reallocation: the bench now updates after the acquisition.
- Tickets 27, 48 and 79 own some of the same files: rebase, no semantic conflict found.

## Metrics
- Initial: 7 functions, 5 store and particle flags, 14 steps of 46c that name the repair. Target: 0, 0 and 0.
- `grep -rn "requestFullUpload\|forcedFull\|ownStructure\|rewindStep\|noteUnacquired\|unacquiredRedos" src` from 41 lines at the base to 0. `./phosphor quality diff --base <sha>`.

## Steps
### Step 1 — Report and runners
- **Do:** remove the two keys and the two line fields with their counters. Convert steps h, i, j, k, l, o, p, q; edit the key reads in t and y; delete m, n, v, w and the f9 drop cases with their fixtures.
- **Red:** `rf.44a.report-keys` lists the 17 remaining keys and fails while the writer still prints 19.
- **Green:** `./build/linux/tests/phosphor_tests -tc="F16 closure OIT5*"`, `python3 -I tools/f9_check.py --self-test` and the `tools/test_f16_battery*.py` suites pass.
- **Stop if:** another reader of the two keys exists outside `owns`. Known and left as recorded data: the `RT-PROXY-TRANSITION` sample in `tools/test_f16_battery.py:2501`.
### Step 2 — Proxy check and particles
- **Do:** delete undo, redo and alternation; delete `dropUnsubmittedSync`, `heldLast_`, `rewindStep` and the "before" fields.
- **Green:** the remaining cases of both test files pass unchanged; `metal_syntax_check` exits 0.
- **Stop if:** a remaining case needs one of the deleted values.
### Step 3 — Store and upload route
- **Do:** make `instancesOrMaterialsChanged()` a stub that returns false, then the expression of the counters; delete the request, the three flags and the `forced` reason; the engine counts `stats().structure`.
- **Red:** `rf.44a.own-change` runs the random churn of the existing test against the old expression and fails on the stub.
- **Green:** the whole suite passes and the search in Metrics prints nothing.
- **Stop if:** on one sync `structure` differs from the old `ownStructure`: a whole upload has another source.

## Verification
- Regression: the churn, reallocation, threshold and rebuild tests of the store; the four transitions without drops.
- Formal: the two flag equalities are propositional, over `structure_`, `fullAll_` and the override. They assume that `fullRequested_` is the only override, which the search shows.
- Device (coordinator), on the merge of 44 and 44a: RF44a-1, RF44a-2, RF44-1, and `refactor_identity.py compare` against the parent of 44 with 0 differences; the two keys are not in its counters.

## Done when
1. `ctest --test-dir build/linux -R phosphor_tests`, the f9 self-test and the battery manifest tests pass; `metal_syntax_check` exits 0.
2. The search in Metrics prints nothing.
3. The gates of 44 and 44a are recorded on the same revision.
4. The report schema number follows the one rule of the plan: it stays 14 until F17 has closed, then rises once.

## Rollback
Revert 44a, then 44. Reverting 44 alone loses scene deltas without any repair.

## Out of scope
- The order of the frame: 44. The lost-step error and the staging threshold: kept.
- Idle particle cost: not promoted (L11-03).

## Cold-read answer key
- Files touched: the 28 of `owns`, two of them deleted.
- First red test: `rf.44a.report-keys`, because the writer still prints two extra keys.
- Command that proves the ticket is written: `./build/linux/tests/phosphor_tests` and `python3 -I tools/f9_check.py --self-test`.
- Stops: another reader of the keys; a second source of whole uploads; 44 not in the same merge.
