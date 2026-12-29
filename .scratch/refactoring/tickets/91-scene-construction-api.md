```json plan-ticket
{
 "id": "91",
 "title": "Create a scene object in one call and clear a scene in one place",
 "epic": "R5",
 "kind": "contract",
 "roadmap": [],
 "blocked_by": [
  {"id":"31","why":"addMesh relies on the rule that geometry is immutable after the load"},
  {"id":"48","why":"mistakes made through the raw ECS are reported there; spawn only validates its own arguments"},
  {"id":"90","why":"spawn takes one local matrix and Trs builds it"},
  {"id":"07","why":"its case list and compare command are the identity check, run on the parent revision"}],
 "needs": ["owner","gpu-window"],
 "decisions": ["D18"],
 "lane": "scene-api",
 "owns": ["src/scene/scene_builder.h","src/scene/ecs.h","src/scene/ecs.cpp","src/scene/gltf_loader.h","src/scene/gltf_loader.cpp","src/testbench/","src/renderer/material_class_export.cpp","src/app/engine.cpp","tests/test_testbenches.cpp"],
 "shares": ["src/scene/ecs.h","src/scene/ecs.cpp","src/testbench/testbench.h","src/app/engine.cpp","tests/test_testbenches.cpp","src/testbench/torus_demo.cpp"],
 "anchors": [
  {"file":"src/testbench/torus_demo.cpp","find":"    torusInst.setVisible(true);","why":"forgetting this line leaves an invisible object and no message"},
  {"file":"src/testbench/testbench.h","find":"    virtual void teardown(ECS& ecs, GpuScene& gpuScene) = 0;","why":"deleted once the engine clears the ECS"},
  {"file":"src/scene/ecs.cpp","find":"void ECS::endFrame() {","why":"ECS::clear() is defined before it"},
  {"file":"src/app/engine.cpp","find":"    // Textures belong to a bench; a fresh manager drops the previous set.","why":"scene switch: the ECS is cleared just above, next to gpuScene_->clear()"}],
 "tests": [
  {"id":"rf.91.torus_demo_store_is_unchanged","level":"L1","mutant":"give the ground plane castsShadows = true: the flags of its GPUInstance differ from the explicit scene"},
  {"id":"rf.91.spawn_is_visible_by_default","level":"L1","mutant":"omit setVisible(true): the stored instance is not visible"},
  {"id":"rf.91.failed_spawn_creates_nothing","level":"L1","mutant":"create the entity before the validation: entityCount() is not 0 after the refused calls"},
  {"id":"rf.91.clear_restarts_ids_not_incarnations","level":"L1","mutant":"reset nextIncarnation_ in clear(): the new entity 0 has the incarnation of the old one; or drop the change lists: 0 removed entries instead of 2"}],
 "gates": [
  {"id":"RF91-1","level":"L3","metric":"files and counters that differ over the case list of ticket 07 between this revision and its parent, same build type and flags","threshold":"0","control":"a build where the torus is spawned with roughness 0.31: the image must differ"},
  {"id":"RF91-2","level":"L2","metric":"exit status of a run that switches through all eight benches under API validation","threshold":"0, last line EXIT 0","control":"RF31-1's control build (seal before setup) exits 1 with the same command","argv":["{APP}","--frames","300","--warmup","0","--switch-every","20","--no-ui"],"expect_exit":0,"expect_regex":"^EXIT 0$"},
  {"id":"RF91-3","level":"L2","metric":"instances in the SCENE line of a run that loads bench 1 and switches once, to bench 2","threshold":"100, the value of a direct --bench 2 run","control":"a build without ecs_->clear() in Engine::switchTestBench prints 101: the torus outlives its scene","argv":["{APP}","--bench","1","--frames","30","--warmup","0","--switch-every","20","--no-ui"],"expect_exit":0,"expect_regex":"^SCENE gpu-driven on \\| instances 100 "}],
 "state": "draft"
}
```
## Classification
- **Scheduled by the owner for every bench** (`12-standard.md`): one object, one checked call; no `teardown`.
- L14-06 · S3 · P3 · behaviour-preserving for the benches and the glTF loader (Steps 1, 3), new public functions · certainty: empirical (line count, source reading).
- L14-03 option B · S3 · P2 · contract change limited to new code: `spawn` validates its handles · certainty: empirical.
- Step 2 is a contract change: entity ids after a bench switch restart from 0.

## Objective
A drawable object is created by one validated call, and a scene is removed by the engine without bench-side entity lists.

## Evidence
- `src/testbench/torus_demo.cpp:12-99` (`TorusDemo::setup`): 86 lines for two objects and one light. Each object repeats entity, list, transform, `updateMatrix`, instance, `setVisible`, material, and five mesh arrays passed one by one.
- `MeshInstanceComponent::flags = 0` (`src/scene/components.h`) means invisible: an object without `setVisible(true)` is not drawn and nothing reports it, by design (ticket 48).
- `TestBench::teardown` is pure virtual (`src/testbench/testbench.h`). Each bench keeps entity lists only to destroy them there. The engine calls it and then drops the bench (`src/app/engine.cpp:1376-1379`), so an entity missing from the list survives into the next scene.
- `ECS::destroyEntity` (`src/scene/ecs.cpp`) recycles ids last-in first-out: the ids of a scene depend on the scene loaded before it. Ids break ties in the decal order (sortOrder, entity id).

## Contracts
- The ECS stays public: bulk scenes and tests may keep composing components. `spawn` is a function over it, not a second scene.
- Change lists: every destroyed entity goes through `destroyEntity`, so consumers see the same `removed` entries as today.
- Incarnations stay unique for the whole life of the ECS. They distinguish a recycled id (`scene_store.cpp`, `emitter_table.cpp`, decals) and never restart.
- Geometry is uploaded in `setup` only (ticket 31). The matrix is local (ticket 90).
- A bench owns nothing outside the ECS and the GPU scene: the engine drops it, clears both and builds the next one. A bench object is set up once.
- Default textures: `TorusDemo` keeps its explicit default texture indices. The default normal texel is 128/255, not 0.5, so omitting it could change forward pixels.

## Solution
`src/scene/scene_builder.h`, inline functions without state:

```cpp
struct LibraryMaterial { u32 index; };
struct MeshObject {
    MeshHandle mesh = INVALID_MESH_HANDLE;
    glm::mat4  local{1.0f};
    std::variant<MaterialComponent, LibraryMaterial> material;
    bool castsShadows = true, isStatic = false;
};
MeshHandle addMesh(GpuScene& scene, const MeshData& mesh);
MaterialComponent withDefaultTextures(const TextureManager& textures, MaterialComponent material); // the 1x1 default textures
EntityID   spawn(ECS& ecs, const GpuScene& scene, MeshObject object);   // throws std::invalid_argument
template <typename T> EntityID spawn(ECS& ecs, const glm::mat4& local, T component); // light, decal or particle emitter
void       setLocal(ECS& ecs, EntityID entity, const glm::mat4& local);
```

`spawn` checks `mesh < scene.getMeshCount()` and, for a library material, `index < scene.materials().size()` before it creates the entity. An own material leaves `materialIndex = ~0u`. `void ECS::clear()` destroys every live entity, then orders `freeIds_` so that the next id is 0; `nextIncarnation_` is not touched. The engine calls it next to `gpuScene_->clear()`. `TestBench::teardown` is deleted.

Rejected:
- A `Scene` class that owns the ECS: a second way to do everything the ECS does, with every consumer to convert.
- Distinct C++ types for mesh and material handles: `MeshHandle` is `u32` across renderer, loader and tests; the variant and the checks catch the same mistakes at the call.
- Changing the default of `MeshInstanceComponent::flags`: tests and tools rely on 0.

## Removable
In every bench: `teardown`, the entity lists it alone used, the "already set up" guards, the member resets for a second `setup`, and the hand-written entity, transform and instance blocks. In the loader: the same blocks and `createdEntities()`, which only the benches read.

## Callers, dependencies, risks
- `ecs.h` is also edited by ticket 30 and `testbench.h` by 75. Rebase on them.
- Risk: something keeps an `EntityID` across a switch. Today all bench entities die at the switch, so such a reference is already stale; RF91-2 exercises it.
- Risk: a scene reached by a switch may draw differently where the id breaks a tie. A scene loaded first keeps its ids.

## Metrics
- `TorusDemo::setup`: 86 lines. Target: one `spawn` per object and no `updateMatrix`, `setVisible` or entity list; report the resulting count, no number is promised.

## Steps
### Step 1 — addMesh, spawn, setLocal
- **Do:** write `scene_builder.h` and two tests in `tests/test_testbenches.cpp`.
- **Red:** with `spawn` as a stub returning `INVALID_ENTITY`, `rf.91.spawn_is_visible_by_default` fails: after a store sync there are 0 instances instead of 1.
- **Green:** both `spawn` tests pass.
- **Stop if:** `scene_builder.h` needs an include from `src/platform` or `src/testbench`.

### Step 2 — ECS::clear and the engine call
- **Do:** implement `clear()`, call it in `switchTestBench`, delete `teardown`.
- **Red:** with an empty `clear()`, `rf.91.clear_restarts_ids_not_incarnations` still sees 3 entities.
- **Green:** after `clear()` the count is 0, the next entity is 0 and its incarnation is greater than every earlier one.
- **Stop if:** an existing ECS test needs another expected value.

### Step 3 — Migrate the benches (behaviour-preserving)
- **Do:** first write `rf.91.torus_demo_store_is_unchanged`: build the current scene with explicit components in the test, sync it and the bench into two stores, compare `instances()`, `materials()` and `nodes()` byte by byte, at load and after one `update`. Then rewrite the bench with `spawn` and `setLocal`, and delete its list and `teardown`. For the other benches and the glTF loader, dump the store, the components and the change lists of every accepted scenario after the load and after each update, before and after the rewrite.
- **Red:** characterisation test: green before and after; its mutant shows that it can fail.
- **Green:** the comparison passes after the rewrite and no dump file differs.
- **Stop if:** the bytes differ. Do not edit the expected scene.

## Verification
- CPU: the four tests and the bench suite.
- Formal: ids and incarnations after `clear()` follow from two facts, both tested: every id is free, and `nextIncarnation_` only grows.
- Device, by the coordinator: RF91-1, RF91-2 and RF91-3.

## Done when
1. `ctest --test-dir build -R phosphor_tests --output-on-failure` and `cmake --build build --target metal_syntax_check` exit 0 (writer).
2. RF91-1, RF91-2 and RF91-3 pass and their controls fail (coordinator).

## Rollback
Revert Step 3, then 2, then 1. Step 2 cannot be reverted alone: no bench destroys its entities.

## Out of scope
- Removing default textures: it needs its own image comparison.
- Bench registry: ticket 75. Late geometry: D02 option B, no ticket.

## Cold-read answer key
- Files touched: `scene_builder.h`, `sun.h` (the aim shared by the benches with a sun), the ECS pair, the loader pair, `src/testbench/`, `material_class_export.cpp`, `engine.cpp` and the tests that called `teardown`.
- First red test: `rf.91.spawn_is_visible_by_default` fails because the stub creates nothing.
- Command that proves the ticket is written: `ctest --test-dir build -R phosphor_tests`.
- Stops: store bytes of the migrated bench differ; an ECS test changes value.
