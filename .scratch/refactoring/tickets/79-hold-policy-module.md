```json plan-ticket
{
 "id": "79",
 "title": "The F16 hold decisions become pure functions outside the scene mirror",
 "epic": "R4",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "13",
   "why": "changes reconcile in the same file; its tests must be green before code moves"
  },
  {
   "id": "78",
   "why": "the decisions read the material flags that 78 composes in one place"
  },
  {
   "id": "30",
   "why": "30 changes the same parent and reconcile functions of the store"
  },
  {
   "id": "07",
   "why": "its tool compares the captures of the parent and of the candidate"
  }
 ],
 "needs": [
  "owner",
  "gpu-window"
 ],
 "decisions": [
  "D01",
  "D25"
 ],
 "lane": "scene-store",
 "owns": [
  "src/renderer/material_hold_rules.h",
  "src/renderer/scene_store.cpp",
  "src/renderer/scene_store.h",
  "tests/test_material_hold_rules.cpp",
  "tests/CMakeLists.txt"
 ],
 "shares": [
  "src/renderer/scene_store.cpp",
  "src/renderer/scene_store.h",
  "tests/CMakeLists.txt"
 ],
 "anchors": [
  {
   "file": "src/renderer/scene_store.cpp",
   "find": "[[nodiscard]] MaterialHold materialHold(u32 idx, const GPUMaterial& desired) const {",
   "why": "first decision: a material edit"
  },
  {
   "file": "src/renderer/scene_store.cpp",
   "find": "void applyRouteHold(u32 e, Decision& nd, u32 prevMat) {",
   "why": "second decision: a placement"
  },
  {
   "file": "src/renderer/scene_store.cpp",
   "find": "void releaseHeld() {",
   "why": "third decision: the whole held set"
  },
  {
   "file": "src/renderer/scene_store.cpp",
   "find": "void recountRouting() {",
   "why": "recomputes the counters that addUse and removeUse maintain by hand"
  },
  {
   "file": "src/renderer/scene_store.cpp",
   "find": "u32 SceneStore::heldBlendInstanceCount() const {",
   "why": "scans every material although nothing is held"
  },
  {
   "file": "tests/test_scene_store_hold_fuzz.cpp",
   "find": "TEST_CASE(\"F16 R7 final review 2: randomized hold invariants of SceneStore",
   "why": "randomised invariants that run unchanged; source of the parent and candidate traces"
  }
 ],
 "tests": [
  {
   "id": "rf.79.material_rule",
   "level": "L1",
   "mutant": "drop the 'used' condition of the routed hold: the row 'unused material, routed form added' answers hold instead of apply"
  },
  {
   "id": "rf.79.release_rule",
   "level": "L1",
   "mutant": "ignore the depth copy in the release rule: the row 'volume held, depth copy closed' answers release"
  }
 ],
 "gates": [
  {
   "id": "RF79-1",
   "level": "L2",
   "metric": "different pixels and hold counters of the run-time toggle rigs of the transparency bench against the parent revision, captured by this ticket on both with the tool of ticket 07",
   "threshold": "0 pixels and equal counters",
   "control": "--debug-transparency-corrupt drawn-held must change the counters"
  },
  {
   "id": "RF79-2",
   "level": "L1",
   "metric": "different lines between the hold traces of the parent and of the candidate, default fuzz seeds",
   "threshold": "0",
   "control": "let blendCovered ignore the union: a held record is applied one sync earlier and the traces differ"
  }
 ],
 "state": "draft"
}
```

## Classification
- L03-06 option A: S3 · P2 · behaviour-preserving (step 3) · deduced from the source; the reduction obtainable is a hypothesis.
- L03-08: S3 · P2 · behaviour-preserving (step 1). L03-12, store part: S4 · P3 · behaviour-preserving (step 2).
- The early exit of `heldBlendInstanceCount` skips a scan whose result is known; no time gain is claimed (step 1).

## Objective
What to hold and when to release it is decided by pure functions that can be tested without a scene; `SceneStore` only stores and applies the answer.

## Evidence
All in `src/renderer/scene_store.cpp` (3017 lines).
- Hold functions at 535-796, 996-1043, 1402-1422, 1490-1595, 1849-1909, 2059-2127: about 560 lines. More branches in `setMaterial`, `build`, `sync` (2161-2237), `reconcile` and `verify`.
- State: nine fields of `Ent` (119-130), vectors and maps (208-295), five mode flags (`releasing_`, `building_`, `freshOwn_`, `buildEntity_`, `keepOwnSlot_`).
- `verify` reads the held state from the mirror it checks (2422-2423, 2431, 2519, 2545) and accepts both outcomes of the union rule (2353-2358): there it is not an independent oracle.
- Six use counters and the visibility feature counts are updated by hand in `addUse`, `removeUse` and `setMaterial`, and recomputed by `recountRouting` (506-525).
- Repeated blocks: removal from `motionParents_` (1146-1154 and 1344-1352), `restoreKept` (1404-1422) against `restoreDrawn` (1020-1043), owner of the own slots (2077-2079 and 2191-2193).
- `heldBlendInstanceCount` (2836-2843) scans every material when nothing is held; it has several callers in the frame path.

## Contracts
- Safety: no blended or routed instance is drawn, and the feature union does not move, until the pipelines of the exact union are final. What was drawn stays drawn.
- Liveness: every hold ends once both gates cover the union; a superseding edit, a revert or a destroyed entity ends it too.
- Decision D25, option A: a delta already covered is applied alone, before the held set. The release timing does not change.
- The public counters keep their values and their O(1) cost per read.
- The debug controls (`drawn-held`, `held-unroute`, `rebuild-unroute`) still make their checks fail.

## Solution
`src/renderer/material_hold_rules.h`, header only like `transparency_pass_rules.h`. Inputs are three values: the gates (open flags, covered unions, depth copy, blend never), the drawn state (feature counts, blended materials, routed and routed-volume instances) and, while building, the state drawn before the rebuild. Three functions: material edit, placement, release of the set. Each returns what to do; none reads or writes the store.

Counters: one `countUse(record, uses, sign)` replaces the hand-written updates. `rtInstances_` and `rvInstances_` must stay exact in the middle of a sync, because the decisions read them (686, 696, 791, 1888); so all counters stay incremental, with a single writer.

Rejected: recomputing the counters at the end of the sync, as the review proposed first. It breaks the two counters read mid-sync and costs O(materials) in every sync with a change. Rejected for now: one all-or-nothing release (D25, option B). It would remove the single re-apply, but some deltas would wait longer; it needs a prototype and the owner's decision.

## Removable
About eighteen private predicates leave the store. Three of four duplicated blocks and three hand-written counter updates go. The lines eliminated are not quantified; moved lines are not a saving.

## Callers, dependencies, risks
- Engine side, unchanged: `engine_f16_oit.cpp` opens and closes the gates and prewarms the union owners.
- The order inside `sync` is part of the behaviour: own changes first, then the single re-apply, then the held placements, then the release. The seeds recorded in the comments (1041277, 109135) protect it.
- Decision D01 keeps this group stopped until the F17 tickets on the same files are integrated.

## Metrics
- Reads of store fields inside a hold decision: not zero today, target 0 (the header includes no store header).
- Complexity from the review tool: `materialHold` 36, `applyRouteHold` 66, `releaseHeld` 42, `setMaterial` 41, `verify` 331. Target: every function of the new header below the largest of them, and none of the store functions higher.
- Counter update sites: 3 functions today, target 1. Compare with `./phosphor quality diff --base`.

## Steps
### Step 1 — One writer for the counters
- **Do:** record the parent trace first (see "Verification"). Add `countUse`; return early from `heldBlendInstanceCount` when no edit or placement is held.
- **Green:** RF79-2 is 0; the existing recount inside `verify` finds no difference in the churn and in the fuzz.
- **Stop if:** a counter is read between the two halves of an update, or two runs of the parent give different traces.

### Step 2 — Merge the repeated blocks
- **Do:** one function each for the motion-parent removal, the restored record and the slot owner.
- **Green:** RF79-2 is 0 and the churn passes.
- **Stop if:** the two copies of a block differ in more than names.

### Step 3 — Extract the three decisions
- **Do:** create the header with the inputs above; move one decision per commit; the store calls it.
- **Red:** `rf.79.material_rule` and `rf.79.release_rule`, tables written from the contract and not from the code, fail against stubs that always answer "apply".
- **Green:** the tables pass and RF79-2 is 0 after each commit.
- **Stop if:** a decision needs a callback into the store or a fourth input: the boundary is wrong, report it.

## Verification
- Trace: `PHOSPHOR_HOLD_FUZZ_TRACE=1` already collects flags, holds and routing after every sync, but prints them only for a failure. A local patch, not committed, prints them for every seed together with the public counters; run it on the parent and on each step, in the same build type, and compare the text. No digest is stored: it would break at every new field.
- Invariant L03-I8 (a held set is applied only under a covered union): tested by the fuzz. With pure rules, an exhaustive enumeration of small states (two features, gates, up to two materials) becomes possible; state its bounds in the test.
- Regression: `tests/test_scene_store_blend.cpp`, `tests/test_visibility_feature_union.cpp`, churn, and one soak with `PHOSPHOR_HOLD_FUZZ_SEQUENCES` raised.
- Device checks for the coordinator: RF79-1.

## Done when
1. `cmake --build build/f16-writer-asan --target phosphor_tests`: exit 0.
2. `build/f16-writer-asan/tests/phosphor_tests -tc="rf.79.*"`: exit 0, no sanitizer report.
3. `ctest --test-dir build/f16-writer --output-on-failure`: exit 0.
4. The writer records RF79-2 with its control; the coordinator records RF79-1.

## Rollback
One commit per step and per decision; any suffix can be reverted.

## Out of scope
- Making `verify` an independent check where it accepts both outcomes: it would have to save the inputs of each decision, which is new state. Follow-up only if a defect passes the tables.
- Option B of D25: follow-up of this ticket, a prototype that counts the added waiting syncs.
- The repeated ICB descriptor in `gpu_scene_buffers.cpp` (131-147, 164-177): follow-up of this ticket, because it needs device checks.
- Debug controls stay where they are. Pipeline owners and gates: ticket 61.

## Cold-read answer key
- Files touched: the five files of `owns`.
- First red test: `rf.79.material_rule`, against the stub that always applies.
- Command that proves the ticket is written: command 2 of "Done when".
- Stops: the parent trace is not repeatable, or a decision needs the store.
