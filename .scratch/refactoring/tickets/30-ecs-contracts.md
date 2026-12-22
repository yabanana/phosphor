```json plan-ticket
{
 "id": "30",
 "title": "ECS misuse fails in every build and a parent is an entity, not a recycled number",
 "epic": "R1",
 "kind": "contract",
 "roadmap": [],
 "blocked_by": [{"id":"07","why":"its tool and case list capture the parent revision and compare two folders"}],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "ecs",
 "owns": ["src/scene/ecs.h","src/scene/ecs.cpp","src/scene/components.h","src/renderer/scene_store.cpp","src/testbench/million_instances.cpp","src/testbench/decal_validation.cpp","tests/test_ecs_changes.cpp","tests/test_scene_store.cpp","tests/test_scene_check.cpp","tests/test_visibility_feature_union.cpp"],
 "shares": ["src/scene/ecs.h","src/scene/ecs.cpp","src/scene/components.h","src/renderer/scene_store.cpp","src/testbench/million_instances.cpp","src/testbench/decal_validation.cpp","tests/test_scene_store.cpp","tests/test_scene_check.cpp","tests/test_visibility_feature_union.cpp"],
 "size_waiver": "ten files: the contract lives in four; the two benches and three of the tests change one or two lines each, where a parent is written, and must change in the same commit",
 "anchors": [
  {"file":"src/scene/ecs.h","find":"assert(!has(entity) && \"Entity already has this component\");","why":"check that disappears in Release"},
  {"file":"src/scene/ecs.h","find":"return getArray<T>().add(entity, std::move(component));","why":"insertion that ignores a dead id"},
  {"file":"src/scene/components.h","find":"struct HierarchyComponent {","why":"parent stored as a bare id"},
  {"file":"src/renderer/scene_store.cpp","find":"u32 wp = h ? h->parent : NONE;","why":"the store links a parent by id only"},
  {"file":"src/renderer/scene_store.cpp","find":"const bool kidsAffected = od.want != nd.want","why":"does not see a parent replaced within one sync"},
  {"file":"src/testbench/million_instances.cpp","find":"h.parent = parent;","why":"writer of the component"}],
 "tests": [
  {"id":"rf.30.double_add","level":"L1","mutant":"restore the assert: in the Release build the second add is accepted and the dense size is 3 for 2 entities"},
  {"id":"rf.30.dead_id","level":"L1","mutant":"drop the alive test in ECS::addComponent: the recycled entity owns a component it never received"},
  {"id":"rf.30.not_copyable","level":"L0","mutant":"default the copy constructor: the static_assert on std::is_copy_constructible_v<ECS> stops the build"},
  {"id":"rf.30.recycled_parent","level":"L1","mutant":"compare only the id in syncLink: the child is drawn attached to the unrelated entity"},
  {"id":"rf.30.recycled_parent_same_sync","level":"L1","mutant":"leave the fresh parent out of kidsAffected: the child keeps its slot and its link"}],
 "gates": [
  {"id":"RF30-1","level":"L2","metric":"different pixels against the parent revision: the case list of ticket 07 (bench 8 is in it) plus the decal bench with attached children, captured by this ticket on both","threshold":"0 pixels","control":"write parentIncarnation = 0 in the bench: the children disappear and the images differ"}],
 "state": "draft"
}
```

## Classification
- Findings: L03-07 · severity S2 · priority P1 · nature contract change · certainty empirical (probe built with NDEBUG); the replacement of a parent within one sync is deduced from the source.
- Latent: no caller in the repository triggers it today.

## Objective
Adding a component twice or to a dead entity fails the same way in every build, and a child follows its parent only while that parent is the same entity.

## Evidence
- `src/scene/ecs.h:59`: `ComponentArray::add` rejects a second insertion with `assert` only. In Release the probe finds 3 dense entries for 2 entities, and an orphan after the entity is destroyed.
- `src/scene/ecs.h:242`: `addComponent` accepts a destroyed id. The entity that recycles the id inherits the component.
- `src/scene/ecs.h:216-222`: the removal functions capture `this`, and `ECS` is copyable. A copy would modify the original. The engine holds one `unique_ptr`.
- `src/scene/components.h:28-30`: `HierarchyComponent::parent` is a bare id; `src/scene/ecs.cpp:12-14` reuses ids in LIFO order. Probe: the parent is destroyed and the child disappears; the next unrelated entity takes the id and the child is drawn again, attached to it. `verifyAgainstEcs` answers "ok".
- `src/renderer/scene_store.cpp`, `reconcile`: `fresh` detects a recycled id, but `kidsAffected` (1647) does not include it, so children are not looked at again if slot, depth and sign happen to match.
- `DecalComponent::attachedIncarnation` (`components.h:148`) with `attachDecal` already solves the same problem for decals.
- Counterexamples: `../proofs/L03-probe-ecs.cpp`.

## Contracts
- Ids stay recycled: tables indexed by id do not grow under churn.
- Change lists keep their net semantics (add then remove cancels, remove then add reports both).
- `ECS::incarnation` returns 0 for a dead id and throws for an id never created. Live incarnations start at 1.
- A child whose parent is gone is not drawn, as today.
- `destroyEntity` on a dead id stays a no-op.

## Solution
- `ComponentArray::add` throws `std::runtime_error` on a duplicate, as `get` already does on a missing entity. `ECS::addComponent` throws on a dead or unknown id.
- `ECS` is neither copyable nor movable.
- `HierarchyComponent` gains `parentIncarnation` (0 = never attached). `childOf(ecs, parent)` builds the component and sets both, the pattern of `attachDecal`. The store accepts the link only when the incarnation matches; the same rule replaces the id test in `syncLink`, `decide` and the oracle in `verify`. A fresh parent counts as a change for its children.

Rejected: a generation packed in `EntityID`. It removes the whole class of errors, but every table indexed by id must split the value, on both sides of the store. Rejected too: letting the store remember the incarnation at link time; a full rebuild would lose it and attach the child to the new entity.

## Removable
One `assert`. No state is removed; four bytes per child are added on the CPU side only.

## Callers, dependencies, risks
- Writers of the component: `million_instances.cpp:103`, `decal_validation.cpp:782`, and the tests in `owns`. Tests of the emitter table and of decals only check that the component exists and need no change.
- A writer that forgets the helper gets incarnation 0: the child is not drawn and the store warns. It fails visibly instead of attaching to the wrong entity.
- Exceptions cross no thread boundary: the ECS is used on the main thread.
- Tickets 13 and 90 touch the same store functions. Land 13 first if both are ready; 90 must keep this contract.

## Metrics
- Probe failures: 3 of 3 today, target 0.
- Bench 8 children drawn (`SCENE` line of the report): unchanged.
- CPU cost: one comparison per reconciled child; no per-frame cost for unchanged entities.

## Steps
### Step 1 — Fail on misuse in every build
- **Do:** replace the `assert` with the exception; check the id in `ECS::addComponent`; delete copy and move.
- **Red:** `rf.30.double_add` in a build with NDEBUG: expected an exception and size 2, today size 3. `rf.30.dead_id`: expected an exception, today the recycled entity has the component.
- **Green:** both pass in Release and in the sanitizer build; the reference-model test of the change lists is unchanged.
- **Stop if:** a bench or a test relied on either behaviour: list it before changing it.

### Step 2 — Give the parent an identity
- **Do:** add the field and `childOf`; convert the writers; the store still compares only the id. Behaviour-preserving step.
- **Green:** the converted writers give the same instances as before: the existing hierarchy, churn and bench tests pass without a new expected value.
- **Stop if:** the component is written anywhere outside the list above.

### Step 3 — Check it in the store
- **Do:** apply the rule in `syncLink`, `decide` and `verify`; add the fresh parent to `kidsAffected`.
- **Red:** `rf.30.recycled_parent`: expected no drawn instance for the child, today it is drawn at the new entity. `rf.30.recycled_parent_same_sync`: the same when the parent is destroyed and its id reused between two syncs.
- **Green:** both pass, also after a full rebuild; churn and hold fuzz pass with their default seeds.
- **Stop if:** the churn test needs children to survive the destruction of their parent.

## Verification
- Invariant L03-I9 (the parent names the same entity for the whole life of the child) moves from violable to checked.
- Extend the churn: an operation that destroys a parent and creates an entity in the same frame.
- Device checks for the coordinator: RF30-1.

## Done when
1. `cmake --build build/f16-writer-asan --target phosphor_tests`: exit 0.
2. `build/f16-writer-asan/tests/phosphor_tests -tc="rf.30.*"`: exit 0, no sanitizer report.
3. `ctest --test-dir build/f16-writer --output-on-failure`: exit 0.
4. The coordinator records RF30-1.

## Rollback
Step 1 is independent. Steps 2 and 3 go back together.

## Out of scope
- Lights and emitters under a parent, local and world matrices: ticket 90.
- The dense map of `ComponentArray` (performance hypothesis of the review): no ticket; it needs a measured workload.

## Cold-read answer key
- Files touched: the ten files of `owns`.
- First red test: `rf.30.double_add`, because the check is compiled out in Release.
- Command that proves the ticket is written: commands 2 and 3 of "Done when".
- Stops: an unlisted writer of the component, or a caller that relies on a double insertion.
