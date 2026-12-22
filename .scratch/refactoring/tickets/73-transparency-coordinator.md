```json plan-ticket
{
 "id": "73",
 "title": "One list of readiness conditions for the two BLEND gates",
 "epic": "R3",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its tool compares images and counters with the parent revision"}
 ],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "engine-orchestration",
 "owns": ["src/app/engine_f16_oit.cpp","tests/test_blend_gate.cpp","tests/test_visibility_feature_union.cpp","tests/test_union_owner_readiness.cpp"],
 "shares": ["src/app/engine_f16_oit.cpp","tests/test_blend_gate.cpp","tests/test_visibility_feature_union.cpp","tests/test_union_owner_readiness.cpp"],
 "anchors": [
  {"file":"src/app/engine_f16_oit.cpp","find":"bool Engine::f16BlendGateOpen() const {","why":"first list of readiness conditions"},
  {"file":"src/app/engine_f16_oit.cpp","find":"Engine::F16RoutedGate Engine::f16RoutedBlendGate() const {","why":"second list, already composed by a portable function"},
  {"file":"src/renderer/blend_gate.h","find":"[[nodiscard]] RoutedGateComposition composeRoutedGate(const RoutedGateInputs& in, Ready&& ready) {","why":"the composition that serves both"},
  {"file":"src/app/engine_f16_oit.cpp","find":"void Engine::beginF16BlendSync() {","why":"the only point that sets both gates"}
 ],
 "tests": [
  {"id":"rf.73.same-gate","level":"L1","mutant":"drop the TRANSPARENCY_BLEND term of the receivers in the composition: some of the enumerated combinations open the gate that the reference keeps closed"}
 ],
 "gates": [
  {"id":"RF73-1","level":"L2","metric":"differences in the TRANSPARENCY-GATE, UNION-GATE and BLEND-GATE-LAG lines, in the pipeline request counts and in the images, against the parent revision, over the activation cases of the F16 battery","threshold":"0","control":"--debug-transparency-corrupt blend-gate-off must change the gate line in both"}
 ],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | certainty |
|---|---|---|---|---|
| L01-10 | S3 | P2 | behaviour-preserving | deduced from source; equality of the two compositions enumerated on a model of both expressions (65,536 combinations, 0 differences), to be repeated on the real code in step 1 |

## Objective
The readiness of the pipelines behind a held BLEND edit is composed in one portable function, so a new owner is added once.

## Evidence
- `Engine::f16BlendGateOpen` (`src/app/engine_f16_oit.cpp:328-363`) and `Engine::f16RoutedBlendGate` (410-461) ask the same owners the same questions: lit pair, kernels, three overflow owners, two coverage passes, each for the list bits and, if a BLEND frame is reachable, for `TRANSPARENCY_BLEND`.
- The second already uses `composeRoutedGate` (`src/renderer/blend_gate.h:81`), tested by behaviour. The first is hand-written, so a new owner must be added twice.
- Equality: with target union equal to current union, `composeRoutedGate` gives `lit = lit(bits) && (!blendForms || lit(BLEND))` whatever `unionCover` is. The overflow terms are `control || (ready(bits) && (!blendForms || exempt || ready(BLEND)))`, the same as the hand-written ones. `blendGateOpenForUnion` then applies the union term as today.

## Contracts
- No frame draws a held BLEND edit with a pipeline that is not final. A failed compile does not hold forever.
- `f16BlendGateOpen` takes `blendForms` from `transparentGateNeedsBlendForms(facts)`, the routed gate from `transparentBlendFrameReachable(facts)` or the drawn-held control. The two inputs stay different.
- Without the module or the mesh renderer every readiness member is false and the gate is closed, except under the gate-off control.
- Each owner's request starts on the frame that asks: `f16UnionOwnersReady` asks all of them, without short circuit.
- Printed lines stay equal, `UNION-GATE frame ...` included (391).

## Solution
- `f16BlendGateOpen` calls `composeRoutedGate` with `currentUnion = targetUnion` and uses the readiness it returns. No new type, no change in `blend_gate.h`.
- One private function answers `ready(term, union, bits)` from the modules and serves both gates.
- Rejected: a class that owns the gate fields. It would move twelve fields of `Engine` and remove no rule.
- Rejected: one gate instead of two. The routed half covers the current union while the target compiles; merging them would hold rebuilds that are drawable now.

## Removable
One of two lists of conditions (about 25 lines).

Left to the module pass: `RoutedGateInputs`, `RoutedGateTerm`, `RoutedGateComposition` and `composeRoutedGate` serve both gates; their names still say routed.

## Callers, dependencies, risks
- Text pins that check the condition list in the three test files are replaced by the enumeration; those on `beginF16BlendSync` (`tests/test_blend_gate.cpp:1348-1355`) do not change.
- Ticket 61 changes how an owner answers "ready"; ticket 79 changes who holds the delta. This ticket changes neither. 44 edits other functions of the same file: no order needed.
- Risk: request side effects. The shared function must ask in the same frame and for the same unions as today; the request counts of RF73-1 show it.

## Metrics
- Initial: 2 condition lists. Target: 1.
- `./phosphor quality diff --base <sha>`; `grep -c "coverageSunPrewarmed" src/app/engine_f16_oit.cpp` from 2 to 1.

## Steps
### Step 1 — Prove the composition
- **Do:** in `test_blend_gate.cpp` write the condition list of today as the reference and compare it with `composeRoutedGate` called as above, over the owner answers, the 3 shared members, `blendForms` and the 2 controls. At the analysed revision that is 10 answers and 65,536 combinations; if 60b is already merged the three overflow owners are gone, so derive the count from the terms present.
- **Red:** run it once with `blendForms` forced to false in the call: the combinations with a BLEND form that is not ready differ.
- **Green:** with the real call, 0 differences.
- **Stop if:** one combination differs: the hand-written gate has a rule that this ticket missed. Report it before any change.
### Step 2 — One list
- **Do:** use the composition in `f16BlendGateOpen` with the shared function; remove the old list; replace the pins that named it.
- **Green:** `./build/linux/tests/phosphor_tests -tc="F16 22 G*"` and the whole suite pass; `metal_syntax_check` exits 0.
- **Stop if:** an owner is asked for a union or bits it was not asked for before.

## Verification
- Regression: the lag, split and union fuzz tests (`tests/test_scene_store_hold_fuzz.cpp`) unchanged.
- Formal: the enumeration is complete over the booleans of the composition. It assumes that an owner's answer depends only on term, union and bits within one sync.
- Device (coordinator): RF73-1; `refactor_identity.py compare` against the parent with 0 differences.

## Done when
1. `ctest --test-dir build/linux -R phosphor_tests` passes and `metal_syntax_check` exits 0.
2. The count of `coverageSunPrewarmed` is 1.
3. RF73-1 is recorded.

## Rollback
Revert step 2; the test of step 1 can stay.

## Out of scope
- Owners for the fields of the lane: not promoted, it only moves fields. Selection of the lit pipelines: 73a. Owner readiness: 61. Hold policy in the store: 79.

## Cold-read answer key
- Files touched: the four files of `owns`; `blend_gate.h` is used as it is.
- First red test: `rf.73.same-gate`, run with `blendForms` forced to false.
- Command that proves the ticket is written: `./build/linux/tests/phosphor_tests` and `metal_syntax_check`.
- Stops: a differing combination; a new request.
