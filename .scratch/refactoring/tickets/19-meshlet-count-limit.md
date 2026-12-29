```json plan-ticket
{
 "id": "19",
 "title": "On the meshlet path a mesh above 65,536 meshlets is refused at load instead of losing geometry",
 "epic": "R1",
 "kind": "contract",
 "roadmap": [],
 "blocked_by": [],
 "needs": [],
 "decisions": [],
 "lane": "geometry",
 "owns": ["src/renderer/gpu_scene.h","src/renderer/gpu_scene.cpp","src/scene/gltf_loader.cpp","src/app/engine.cpp","tests/test_gpu_scene.cpp","tests/test_gltf_loader.cpp"],
 "shares": ["src/scene/gltf_loader.cpp","tests/test_gltf_loader.cpp","src/renderer/gpu_scene.h","src/renderer/gpu_scene.cpp","src/app/engine.cpp"],
 "anchors": [
  {"file":"src/renderer/gpu_scene.cpp","find":"MeshletBuildResult meshletData = MeshletBuilder::build(","why":"the build that must move before the first append"},
  {"file":"src/renderer/gpu_scene.cpp","find":"info.meshletCount  = static_cast<u32>(meshletData.meshlets.size());","why":"the unguarded count that reaches the GPU"},
  {"file":"src/renderer/meshlet_layout.h","find":"PHOSPHOR_GPU_CONSTANT u32 MESHLET_MAX_PER_MESH = 65536;","why":"the limit, shared by the kernels and this guard"},
  {"file":"shaders/meshlet.metal","find":"return min(meshes[in.meshIndex].meshletCount, MESHLET_MAX_PER_MESH);","why":"the silent clamp that drops the tail of the mesh"},
  {"file":"src/app/engine.cpp","find":"gpuScene_->setMeshletOptions(cook);","why":"the only place that knows the geometry path and configures the cook"},
  {"file":"src/scene/gltf_loader.cpp","find":"MeshHandle handle = gpuScene_.uploadMesh(","why":"the only loader call that must turn the refusal into a load error"}
 ],
 "tests": [
  {"id":"rf.19.limit-accepted","level":"L1","mutant":"refuse with >= instead of >: the 65,536-meshlet mesh gets INVALID_MESH_HANDLE"},
  {"id":"rf.19.indexed-accepts","level":"L1","mutant":"apply the limit even when none was set: the 65,537-meshlet mesh, drawn whole by the indexed path, gets INVALID_MESH_HANDLE"},
  {"id":"rf.19.limit-refused-unchanged","level":"L1","mutant":"check after the vertices are appended: vertices().size() grows by 196,611 on the refused upload"},
  {"id":"rf.19.gltf-refuses-file","level":"L1","mutant":"keep the silent skip of INVALID_MESH_HANDLE in processNode: loadFromFile returns true"}
 ],
 "gates": [],
 "state": "draft"
}
```

## Classification
- Finding L06-03 · severity S2 · priority P1 · certainty: demonstrated from the source, count reproduced on the CPU.
- Nature: bugfix (step 1 and 2). The observable contract change: on the meshlet path an asset that was drawn with holes is refused. On the indexed path nothing changes.

## Objective
When meshlets are drawn (mesh or visibility path), a mesh whose cook produces more than `MESHLET_MAX_PER_MESH` meshlets is refused before it changes the scene, and a glTF file that contains one fails to load with a message. The indexed path keeps accepting and drawing it.

## Evidence
- `shaders/meshlet.metal:64` (`slotWeight`) and `shaders/meshlet_transparent.metal:56` clamp the weight of an instance to 65,536 meshlets; `src/renderer/transparent_order_math.h:114` does the same for the order. The meshlets after the limit are never candidates.
- `src/renderer/gpu_scene.cpp:97` (`GpuScene::uploadMesh`) stores the count without a guard. The only checks are the two asserts at lines 18-19.
- The CPU reference (`src/renderer/meshlet_cull_reference.cpp:94`) and the shadow dispatch (`shadow_dispatch.h:47-55`) do not clamp: the shadow is whole, the primary image has holes.
- Counterexample: 65,537 separate triangles cooked with `maxTriangles = 1` (a legal option) give 65,537 meshlets. Reproduced with `MeshletBuilder::build`: 65,536 triangles give 65,536 meshlets, 65,537 give 65,537, both in under 0.1 s of CPU time. One triangle is lost on the GPU.
- The indexed path, the product default (`launch_options.h:521`), draws with `indexCount` (`shaders/gpu_scene.metal:203`) and shows the mesh whole. `uploadMesh` cooks meshlets on every path (`gpu_scene.cpp:65`), so an unconditional refusal would reject a file that is drawn correctly today.
- With the default 124 triangles per meshlet the limit is reached at most at about 8.1 million triangles in one primitive.

## Contracts
- Every mesh accepted by `uploadMesh` is drawn whole by the path of the run. Without a limit no mesh is refused for its size. Handles, offsets and cook output of accepted meshes do not change.
- A refused upload returns `INVALID_MESH_HANDLE` (`gpu_scene.h:19`, the existing convention), logs one `LOG_ERROR` with the count and the limit, and leaves every array and `geometryVersion()` unchanged.
- The kernel clamps stay: they are the hard loop bound required by the GPU safety rule. After this ticket they are never active on a path that runs them.

## Solution
`setMeshletOptions(options, limit)` gains a second argument that defaults to no limit; the engine passes `MESHLET_MAX_PER_MESH` when the geometry path is `Mesh`, which visibility also sets (`launch_options.cpp:1421`). `uploadMesh` builds the meshlets first, compares their number with the limit, and only then appends. In the loader, `processPrimitive` sets `lastError_` when a non-empty primitive gets an invalid handle; `processNode` stops when `lastError_` is set; `loadFromFile` destroys the entities it created and returns `false`. `SceneViewer` and `ChessFixture` already turn that into an exception for a required scene (`scene_viewer.cpp:50`, `chess_fixture.cpp:192`).

Rejected: refusing on every path, which breaks the default one. Rejected: a field of `MeshletBuildOptions`; the limit belongs to the draw path and does not change the cook. Rejected: splitting the mesh at import. It changes the instance count, material binding and motion slots of one primitive to serve a size no asset of the project has. Rejected: raising the constant. It only moves the silent limit and lengthens the bounded loop.

## Removable
Nothing. One stored number, one comparison and one error path are added; the build call moves by about 40 lines.

## Callers, dependencies, risks
- `uploadMesh` has one loader caller (`gltf_loader.cpp:471`), the test benches and `bench/f9_spike`. Procedural meshes are far below the limit; they need no change.
- An empty primitive still returns `INVALID_MESH_HANDLE` without an error (`gltf_loader.cpp:466-469`): that skip must stay distinct from the refusal.
- Tickets 11, 12 and 48 also edit `gltf_loader.cpp`: rebase on whichever lands first; the change is local to three functions.
- Vertices already uploaded by accepted primitives of a refused file stay in `GpuScene` without instances until `clear()`. They are not drawn.

## Metrics
- Initial: 0 guards on the count, 3 GPU or shared clamps that hide it. Target: 1 guard, clamps unchanged.
- `./phosphor quality diff --base` on `gpu_scene.cpp` and `gltf_loader.cpp`: cognitive complexity of `uploadMesh` must rise by at most one branch.

## Steps
### Step 1 — Refuse in uploadMesh before the first append
**Do:** store the limit, pass it from the engine, move the `MeshletBuilder::build` call to the top of `uploadMesh`, compare, log and return `INVALID_MESH_HANDLE`. Document the refusal in `gpu_scene.h`.
**Red:** `rf.19.limit-refused-unchanged` in `tests/test_gpu_scene.cpp`: with `maxTriangles = 1` and the limit set, upload a cube, then 65,537 separate triangles. Today the handle is 1 instead of `INVALID_MESH_HANDLE` and the arrays grow.
**Green:** both `rf.19.limit-*` tests and `rf.19.indexed-accepts` pass and every existing case of the file is unchanged.
**Stop if:** an existing test or bench uploads a mesh above the limit.

### Step 2 — The glTF loader reports the refusal
**Do:** set `lastError_` in `processPrimitive`, stop the traversal, destroy `createdEntities_` and return `false` from `loadFromFile`.
**Red:** `rf.19.gltf-refuses-file` in `tests/test_gltf_loader.cpp`: a generated file with 65,537 separate triangles, `maxTriangles = 1` and the limit set loads today (`true`).
**Green:** `loadFromFile` is `false`, `lastError()` names the count and the limit, the ECS has no entity left.
**Stop if:** ticket 48 has already defined another way to report refusals: use that one.

## Verification
- Regression: the two boundary values 65,536 and 65,537 are the counterexample and its neighbour.
- Formal: none needed. The guard gives `meshletCount <= MESHLET_MAX_PER_MESH`, so `min` in `slotWeight` is the identity.
- CPU: `cmake --build build --target phosphor_tests && ctest --test-dir build -R "^phosphor_tests$" --output-on-failure`.
- Device, later, by the coordinator: none required; no shader or accepted scene changes.

## Done when
- `cmake --build build --target phosphor_tests && ctest --test-dir build -R "^phosphor_tests$" --output-on-failure` passes with the four new tests.
- `rg "MESHLET_MAX_PER_MESH" src/app/engine.cpp` finds the one place that sets the limit, under the mesh geometry path.
- Reverting only the comparison makes `rf.19.limit-refused-unchanged` fail.

## Rollback
Revert the commit. No data format, option or cooked file changes.

## Out of scope
- Accessor and texture validation of glTF: tickets 11 and 12.
- The general policy for refusals of the scene API: ticket 48. Run-time geometry changes: ticket 31.

## Cold-read answer key
- Files touched: `gpu_scene.h`, `gpu_scene.cpp`, `gltf_loader.cpp`, one call in `engine.cpp`, two test files.
- First red test: `rf.19.limit-refused-unchanged`.
- Command that proves it: the `ctest` line of Done when.
- Stops: a project asset above the limit; a different refusal policy from ticket 48.
