```json plan-ticket
{
 "id": "90a",
 "title": "Benches and tests build matrices from Trs instead of the transform fields",
 "epic": "R5",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"90","why":"it provides Trs and makes the matrix the only transform the engine reads"},
  {"id":"03","why":"its exact scene dump proves that no bench changes"},
  {"id":"07","why":"its case list and compare command are the identity check, run on the parent revision"}],
 "needs": ["owner","gpu-window"],
 "decisions": ["D18","D01"],
 "lane": "scene-api",
 "owns": ["src/testbench/chess_fixture.cpp","src/testbench/cornell_box.cpp","src/testbench/culling_viz.cpp","src/testbench/decal_validation.cpp","src/testbench/glass_receiver_validation.cpp","src/testbench/lighting_validation.cpp","src/testbench/many_lights.cpp","src/testbench/material_validation.cpp","src/testbench/million_instances.cpp","src/testbench/particle_validation.cpp","src/testbench/pbr_grid.cpp","src/testbench/reflection_validation.cpp","src/testbench/scene_viewer.cpp","src/testbench/stress_test.cpp","src/testbench/terrain_fixture.cpp","src/testbench/torus_demo.cpp","src/testbench/transmission_validation.cpp","src/testbench/transmissive_shadow_validation.cpp","src/testbench/transparency_validation.cpp","src/testbench/post_motion_fixtures.h","tests/test_blend_clip.cpp","tests/test_blend_gate.cpp","tests/test_decal_attach.cpp","tests/test_decal_mask.cpp","tests/test_decal_probe.cpp","tests/test_decal_scene.cpp","tests/test_ecs_changes.cpp","tests/test_emitter_table.cpp","tests/test_f16_cost_rigs.cpp","tests/test_glass_clip.cpp","tests/test_lighting_validation.cpp","tests/test_material_validation.cpp","tests/test_opaque_pyramid.cpp","tests/test_partial_render.cpp","tests/test_particle_check.cpp","tests/test_particle_raster.cpp","tests/test_particle_resim.cpp","tests/test_particle_step.cpp","tests/test_raster_transport_foreground.cpp","tests/test_raster_transport_liquid.cpp","tests/test_reactive_mask.cpp","tests/test_reflection_validation.cpp","tests/test_rt_blend.cpp","tests/test_scene_check.cpp","tests/test_scene_extract.cpp","tests/test_scene_store.cpp","tests/test_scene_store_blend.cpp","tests/test_scene_store_hold_fuzz.cpp","tests/test_testbenches.cpp","tests/test_texture_transform.cpp","tests/test_transmission_route.cpp","tests/test_transmission_validation.cpp","tests/test_transmissive_shadow_validation.cpp","tests/test_transparency_validation.cpp","tests/test_transparent_order_bound.cpp","tests/test_visibility_feature_union.cpp","tools/f16_battery/patches/34.c.patch","tools/f16_battery/patches/34.c-fixture.patch","tools/f16_battery/46c.json"],
 "shares": ["src/testbench/chess_fixture.cpp","src/testbench/cornell_box.cpp","src/testbench/culling_viz.cpp","src/testbench/decal_validation.cpp","src/testbench/glass_receiver_validation.cpp","src/testbench/lighting_validation.cpp","src/testbench/many_lights.cpp","src/testbench/material_validation.cpp","src/testbench/million_instances.cpp","src/testbench/particle_validation.cpp","src/testbench/pbr_grid.cpp","src/testbench/reflection_validation.cpp","src/testbench/scene_viewer.cpp","src/testbench/stress_test.cpp","src/testbench/terrain_fixture.cpp","src/testbench/torus_demo.cpp","src/testbench/transmission_validation.cpp","src/testbench/transmissive_shadow_validation.cpp","src/testbench/transparency_validation.cpp","src/testbench/post_motion_fixtures.h","tests/test_blend_clip.cpp","tests/test_blend_gate.cpp","tests/test_decal_attach.cpp","tests/test_decal_mask.cpp","tests/test_decal_probe.cpp","tests/test_decal_scene.cpp","tests/test_ecs_changes.cpp","tests/test_emitter_table.cpp","tests/test_f16_cost_rigs.cpp","tests/test_glass_clip.cpp","tests/test_lighting_validation.cpp","tests/test_material_validation.cpp","tests/test_opaque_pyramid.cpp","tests/test_partial_render.cpp","tests/test_particle_check.cpp","tests/test_particle_raster.cpp","tests/test_particle_resim.cpp","tests/test_particle_step.cpp","tests/test_raster_transport_foreground.cpp","tests/test_raster_transport_liquid.cpp","tests/test_reactive_mask.cpp","tests/test_reflection_validation.cpp","tests/test_rt_blend.cpp","tests/test_scene_check.cpp","tests/test_scene_extract.cpp","tests/test_scene_store.cpp","tests/test_scene_store_blend.cpp","tests/test_scene_store_hold_fuzz.cpp","tests/test_testbenches.cpp","tests/test_texture_transform.cpp","tests/test_transmission_route.cpp","tests/test_transmission_validation.cpp","tests/test_transmissive_shadow_validation.cpp","tests/test_transparency_validation.cpp","tests/test_transparent_order_bound.cpp","tests/test_visibility_feature_union.cpp","tools/f16_battery/patches/34.c.patch","tools/f16_battery/patches/34.c-fixture.patch","tools/f16_battery/46c.json"],
 "size_waiver": "one mechanical change of a caller pattern: a bench and the tests that read its fields must change together, one commit per bench family; the two battery patches insert the same pattern in a bench and break if they are updated in another ticket",
 "anchors": [
  {"file":"src/testbench/million_instances.cpp","find":"            xf.rotation = glm::normalize(spin * xf.rotation);","why":"state accumulated in the component: needs a Trs kept by the bench"},
  {"file":"src/testbench/reflection_validation.cpp","find":"    if(old.position==p&&old.rotation==q)return;","why":"the bench reads its own fields back to skip an unchanged write"},
  {"file":"src/testbench/transmission_validation.cpp","find":"    if (std::as_const(ecs).getComponent<TransformComponent>(movingPanel_).position == p) return;","why":"same pattern, translation only"},
  {"file":"src/testbench/many_lights.cpp","find":"        xform.position.x = anim.center.x + anim.orbitRadius * std::cos(angle);","why":"partial write: y stays in the component today"},
  {"file":"tests/test_ecs_changes.cpp","find":"    ecs.getComponent<TransformComponent>(e).position.x = 3.0f;","why":"a test that uses the field only as something to write"},
  {"file":"tools/f16_battery/patches/34.c-fixture.patch","find":"+        floorTransform.updateMatrix();","why":"the patch writes the TRS fields: after the migration it would reset the rotation and scale of the floor"}],
 "tests": [
  {"id":"rf.90a.updated_matrices","level":"L1","mutant":"drop the normalisation of the accumulated spin in MillionInstances: the dump after three updates differs"},
  {"id":"rf.90a.unchanged_pose_is_not_marked","level":"L1","mutant":"always write the matrix in ReflectionValidation::move: the change list is not empty after an update with the same pose"}],
 "gates": [
  {"id":"RF90A-1","level":"L3","metric":"files and counters that differ over the case list of ticket 07 between this revision and its parent, same build type and flags","threshold":"0","control":"a build where the torus is translated by 0.01 m: bench 1 must differ"}],
 "state": "draft"
}
```

## Classification
- L14-02 · S3 · P3 · behaviour-preserving · certainty: empirical (compiler probe, see Evidence).
- D18 option B, first half. **Not scheduled.** After ticket 90 the engine already reads only the matrix, so nothing observable changes here. Start only when the owner decides to redesign the scene API; under the default of D18 it is not done.

## Objective
No file outside `src/scene/components.h` names `position`, `rotation`, `scale` or `updateMatrix()` of `TransformComponent`.

## Evidence
- Probe: a copy of the snapshot in which `TransformComponent` holds only the matrix, every translation unit of `src` and `tests` that names the component compiled with `-fsyntax-only`. All errors concern the removed members: 320 places in 20 files of `src/testbench` and 308 in 36 files of `tests`. In the engine only `scene_extract.cpp` (1) and `gltf_loader.cpp` (2), which ticket 90 already changes. The files of `owns` are exactly this list.
- `bench/` was not in the probe; there a text search finds only two comments (ticket 90b).
- The common pattern is five statements to build one matrix, for example `src/testbench/torus_demo.cpp:28-31`.
- A few benches use the component as their own memory: `million_instances.cpp:325`, `reflection_validation.cpp:199`, `transmission_validation.cpp:489`, `many_lights.cpp:157`.

## Contracts
- **Bit identity:** `Trs::matrix()` is the expression of `updateMatrix()`. With the same inputs in the same order every matrix keeps its bits. Never recover position, rotation or scale from a matrix.
- Order of random draws, entity creation and component insertion does not change.
- A write through mutable access marks a change. A bench that skips an unchanged pose must keep skipping it: this decides the number of delta records and the history of the pixel.
- Tolerances of the tests are not loosened. A comparison that was exact stays exact.
- No engine file, shader or tool program is edited. The battery changes in two patches and their two hashes.
- The controls 46c.CTRL-34-c-fixture (green) and 46c.CTRL-34-c (red) keep their verdicts.

## Solution
Three rules cover all places:
1. **Build:** `ecs.addComponent(e, TransformComponent{.worldMatrix = Trs{position, rotation, scale}.matrix()});` (it compiles before and after ticket 90b).
2. **Animate:** `ecs.getComponent<TransformComponent>(e).worldMatrix = pose.matrix();`. If the next pose depends on the previous one, or part of it stays constant, the bench keeps a `Trs` next to its entity id. To skip an unchanged pose, compare that `Trs` before taking mutable access.
3. **Test:** compare the matrix with `Trs{...}.matrix()` of the expected pose, or its fourth column when only the position matters.

The two battery patches move the floor with one line instead of three: `ecs.getComponent<TransformComponent>(geometry_.front()).worldMatrix[3].y = (step_ & 1u) != 0u ? -4.0e-4f : 0.0f;`. The fourth column is the translation, so the floor keeps its rotation and scale. The hunk header becomes `@@ -639,6 +639,11 @@`, and `patch_sha256` of both entries of `46c.json` is recomputed. Tried on a copy of the snapshot: both patches apply and the patched file passes `-fsyntax-only`.

Rejected:
- Accessors `position()` and `scale()` on the component: they would decompose a matrix and be wrong for shear and reflection.
- Moving the benches to `spawn` in the same change: more than one reason for a difference in the dump.

## Removable
110 lines that call `updateMatrix()` in `src/testbench` and 35 in `tests`. Net lines: not claimed.

## Callers, dependencies, risks
- Many tickets edit these files, among them 03, 48, 75, 79 and 91. Start when none of them is in progress on the same family. If 91 landed, `torus_demo` is already done.
- F17 owns fixtures here, for example `post_motion_fixtures.h`: D01 applies.
- `MillionInstances` keeps a `Trs` (40 bytes) per record. Until 90b removes the same 40 bytes from the component, a run with 1M instances uses about 40 MB more CPU memory.
- `34.c.patch` and `34.c-fixture.patch` insert code that writes `position.y` and calls `updateMatrix()`. After the migration the fields hold their defaults: the patch would still compile and would silently turn the floor. A new hash also invalidates the cached patch trees, which the battery rebuilds.

## Metrics
- Uses of the four members outside the component: 628 places in 56 files → 0. Recount with the probe of 90b (the fields deleted).

## Steps
### Step 1 — Record the reference
- **Do:** write the exact dump of ticket 03 from the parent revision. Add `rf.90a.updated_matrices` to `tests/test_testbenches.cpp`: with `PHOSPHOR_SCENARIO_DUMP` set, it writes the matrices of the eight benches after 1, 2 and 3 updates of 1/60 s, floats as hexadecimal.
- **Red:** apply the mutant in a scratch copy: the two dumps differ.
- **Green:** two runs of the same binary give identical files.
- **Stop if:** two runs differ: a bench depends on something outside its inputs.

### Step 2 — Static construction, one commit per bench family
- **Do:** apply rule 1 to a bench and rule 3 to the tests that then fail, in the same commit.
- **Red:** none; the dump is the characterisation.
- **Green:** suite green and dump identical after each commit.
- **Stop if:** one matrix differs in one bit. Look for a changed order of operations; do not accept it.

### Step 3 — Animated poses
- **Do:** apply rule 2 to every `getComponent<TransformComponent>` of `src/testbench`.
- **Red:** `rf.90a.unchanged_pose_is_not_marked` in `tests/test_reflection_validation.cpp`: after an update that repeats the pose, the transform change list is empty. Prove it with the mutant.
- **Green:** suite green, updated matrices identical.
- **Stop if:** a bench reads a pose that another object wrote.

### Step 4 — Remaining tests
- **Do:** apply the rules to tests that build their own worlds (store, decals, particles, blend).
- **Red:** `grep -rn "updateMatrix()" src/testbench tests` still lists them.
- **Green:** the command prints nothing.
- **Stop if:** a test needs a decomposed scale or rotation of an engine result.

### Step 5 — Battery patches
- **Do:** change the two patches and the two hashes as described, in the commit that migrates `particle_validation.cpp`.
- **Red:** `python3 tools/f16_battery.py check-manifest` reports that a patch differs from `patch_sha256` before the hashes are updated.
- **Green:** it no longer reports it, and `git apply --check` accepts both patches on the new revision.
- **Stop if:** the entries of `46c.json` have another consumer of the hash.

## Verification
- CPU: the suite, the dump of ticket 03 and the updated matrices, compared byte by byte on one machine.
- Formal: not needed; the same expression is evaluated on the same inputs.
- Device, by the coordinator: RF90A-1 and the battery steps 46c.CTRL-34-c-fixture and 46c.CTRL-34-c.

## Done when
1. `ctest --test-dir build -R phosphor_tests --output-on-failure` exits 0 (writer).
2. The two dump directories are identical (writer); RF90A-1 passes (coordinator).
3. `git apply --check` accepts both patches (writer); the two battery steps give green and red as before (coordinator).

## Rollback
Any commit can be reverted alone, because the component still has its fields. After 90b, revert 90b first.

## Out of scope
- Deleting the fields: ticket 90b. Benches that move to `spawn`: ticket 91 explains why not.

## Cold-read answer key
- Files touched: the 20 bench files, 36 test files and 3 battery files of `owns`.
- First red test: `rf.90a.updated_matrices`, against the mutant; the refactoring itself has no red.
- Command that proves the ticket is written: the comparison of the two dump directories.
- Stops: a matrix differs in one bit; a result would need decomposition.
