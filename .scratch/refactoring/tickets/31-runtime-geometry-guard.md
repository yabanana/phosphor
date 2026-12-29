```json plan-ticket
{
 "id": "31",
 "title": "Geometry is immutable after the load: a late mesh upload fails at the caller",
 "epic": "R1",
 "kind": "contract",
 "roadmap": [],
 "blocked_by": [],
 "needs": ["gpu-window"],
 "decisions": ["D02"],
 "lane": "scene-api",
 "owns": ["src/renderer/gpu_scene.h","src/renderer/gpu_scene.cpp","src/app/engine.cpp","tests/test_gpu_scene.cpp"],
 "shares": ["src/renderer/gpu_scene.h","src/renderer/gpu_scene.cpp","src/app/engine.cpp","tests/test_gpu_scene.cpp"],
 "anchors": [
  {"file":"src/app/engine.cpp","find":"    if (mesh_) mesh_->syncGeometry(*gpuScene_);","why":"last geometry upload of a scene load: the seal goes on the next line"},
  {"file":"src/renderer/gpu_scene.cpp","find":"    assert(!positions.empty());","why":"first statement of uploadMesh: the check goes before it, before any array changes"},
  {"file":"src/renderer/gpu_scene.cpp","find":"    materialLibrarySealed_ = false;","why":"clear(): the geometry seal is reopened here"},
  {"file":"src/renderer/gpu_scene.h","find":"// (see src/platform/metal) mirrors the arrays into GPU buffers whenever the","why":"false promise of the class comment"},
  {"file":"src/renderer/gpu_scene.h","find":"    /// Kept for source compatibility with loaders: geometry is flushed by the","why":"second false promise (flushMeshData)"}],
 "tests": [
  {"id":"rf.31.sealed_upload_throws","level":"L1","mutant":"delete the check at the top of uploadMesh: no exception, the mesh count becomes 2 and both checks fail"},
  {"id":"rf.31.refusal_changes_nothing","level":"L1","mutant":"move the check to the end of uploadMesh: the exception is thrown but geometryVersion() and the vertex count have changed"},
  {"id":"rf.31.clear_reopens","level":"L1","mutant":"do not reset the seal in clear(): the upload of the next scene throws"}],
 "gates": [
  {"id":"RF31-1","level":"L2","metric":"exit status of a run that switches through all eight benches under API validation","threshold":"0, last line EXIT 0","control":"a local build with sealGeometry() moved before the bench setup: the first bench throws, main logs Fatal and exits 1","argv":["{APP}","--frames","300","--warmup","0","--switch-every","20","--no-ui"],"expect_exit":0,"expect_regex":"^EXIT 0$"}],
 "state": "draft"
}
```
## Classification
- Finding L14-01 · severity S2 · priority P1 · **contract change** (Steps 1-2: an accepted call becomes an error) and a comment correction (Step 3, behaviour-preserving).
- Certainty: empirical for the CPU half (probe), deduced from the source for the Metal half (not observed on a GPU).
- D02 option A. It is also the default of D02, so no further owner answer is needed beyond the authorisation of the plan.

## Objective
A mesh uploaded after a scene is loaded fails at the call that uploads it, instead of producing draws outside the GPU buffers.

## Evidence
- `src/renderer/gpu_scene.h:24-28` and `:116-118`: the comments promise that the backend mirrors the arrays when the version counter changes.
- `src/app/engine.cpp:1418-1419` (`Engine::switchTestBench`): the only two calls of `syncGeometry`. The frame calls only `store_->sync` (`engine.cpp:1724`).
- `src/renderer/scene_store.cpp:1724-1725`: a changed geometry version makes the store rebuild and accept the new mesh. Its buckets then name index ranges that were never uploaded.
- Counterexample: `../proofs/L14-runtime-mesh.cpp`. Load one plane (2 triangles, 6 indices), sync, upload a second mesh, spawn it, sync. The second bucket asks for indices [6, 774) while 6 indices are on the GPU.
- The same late mesh can index past `selections` in the ray-tracing proxy path (`src/app/engine.cpp:1756-1757`).
- No caller does this today. Every `uploadMesh` call of `src/testbench` is reached from `setup`, the other product call is the glTF loader (`src/scene/gltf_loader.cpp:471`), and `TestBench::update` receives no `GpuScene`.

## Contracts
- `GpuScene::geometryVersion()` changes only in `uploadMesh` and `clear()`. This stays true.
- Material edits after the load (`addMaterial`, `setMaterialDescription`) stay legal: they reach the GPU through `SceneStore` deltas. The seal concerns geometry only.
- A `GpuScene` that nobody seals accepts uploads at any time. Tests and `bench/` spikes that upload after a sync rely on it and are not edited.
- `src/main.cpp` catches `std::exception`, logs `Fatal: ...` and exits with `EXIT_FAILURE`. `Engine::~Engine` waits for the GPU before it releases anything, so an exception from a frame unwinds safely.
- **New invariant:** between `sealGeometry()` and `clear()` the geometry version is constant, so every mesh the store can accept lies inside the uploaded buffers.

## Solution
`GpuScene` gets one bool, `geometrySealed_`, and one method, `void sealGeometry()`. There is no getter: the outcome to observe is the exception. The engine seals after the two uploads. `uploadMesh` on a sealed scene throws `std::logic_error` before it changes any array. `clear()` reopens the scene.

Rejected:
- Comparing versions in the frame (the first idea of the review). It reports the error one frame late, cannot name the caller, and still needs a policy for the frame in progress.
- An `assert` only: a Release build would keep the invalid draw.
- `commitGeometry()` (D02 option B): every geometry consumer must reload (raster, mesh path, ray tracing, shadows, DI, GI, reflections). It is a feature, to be built when an editor needs it.

## Removable
Two false comments. No state is removed; one bool is added. It is justified because the outcome of `uploadMesh` differs on its two values.

## Callers, dependencies, risks
- Callers of `uploadMesh` in `src`: the benches (inside `setup`) and the glTF loader. No signature changes.
- Ticket 55 removes `sealMaterialLibrary` and `flushMeshData` in the same files. The two seals are independent. If 55 lands first, its anchors are gone: place the reset in `clear()` next to `++geometryVersion_`.
- Ticket 19 also edits `gpu_scene.cpp`; 32 and 33 also edit `engine.cpp`. Integrate one at a time; no order is needed.
- Ticket 91 relies on this rule in `addMesh`. Ticket 74 may move `switchTestBench`: the seal follows the last `syncGeometry` call.
- Risk: an upload path not seen by the source search. RF31-1 switches through every bench to find it.

## Metrics
- Late uploads that produce an out-of-range bucket: 1 of 1 in the probe → 0, because the upload is refused.
- New public methods of `GpuScene`: 1. Compare the rest with `./phosphor quality diff` against the base; no target is set on size.

## Steps
### Step 1 — Refuse an upload on a sealed scene
- **Do:** declare `sealGeometry()` (stub: empty body) in `gpu_scene.h`. Add the three tests to `tests/test_gpu_scene.cpp`, using its helper `upload(scene, mesh)`. For `rf.31.refusal_changes_nothing` record `geometryVersion()`, `getMeshCount()` and `vertices().size()` before the refused call and compare them after it.
- **Red:** `rf.31.sealed_upload_throws` builds and fails: `CHECK_THROWS_AS(upload(scene, cube), std::logic_error)` reports that nothing was thrown, and the mesh count is 2 instead of 1.
- **Green:** add `bool geometrySealed_ = false;`, implement the method, reset the bool in `clear()`, and start `uploadMesh` with the check. Message: `GpuScene::uploadMesh: geometry is immutable after the scene is loaded; upload every mesh in setup()`. All three tests pass.
- **Stop if:** an existing test fails. It would mean that a test seals a scene and then uploads, which the source search did not find.

### Step 2 — Seal in the engine
- **Do:** in `Engine::switchTestBench` call `gpuScene_->sealGeometry();` on the line after `if (mesh_) mesh_->syncGeometry(*gpuScene_);`.
- **Red:** none on the CPU (`src/app` is not linked into the tests). RF31-1 and its control cover this line.
- **Green:** `metal_syntax_check` builds.
- **Stop if:** `grep -rn "uploadMesh(" src` shows a call outside `src/testbench`, `src/scene/gltf_loader.cpp` and `GpuScene` itself.

### Step 3 — Correct the two comments
- **Do:** the class comment states: the backend copies the geometry once per scene load; after `sealGeometry()` an upload throws until `clear()`; materials can still be edited. The `flushMeshData` comment only says that the call does nothing.
- **Red:** not applicable (comments).
- **Green:** the full CPU suite passes.
- **Stop if:** ticket 55 already removed `flushMeshData`; then edit only the class comment.

## Verification
- Regression: the three tests and the whole CPU suite. The probe is the counterexample: with `scene.sealGeometry()` after its first sync it must throw at the second upload.
- Formal argument, no solver needed: `geometryVersion_` has two writers; one is refused while sealed and the other unseals.
- Device, by the coordinator: RF31-1 with its control. Images are not affected: no successful path changes.

## Done when
1. `ctest --test-dir build -R phosphor_tests --output-on-failure` exits 0 (writer).
2. `cmake --build build --target metal_syntax_check` exits 0 (writer).
3. RF31-1 passes and its control fails (coordinator).

## Rollback
Revert the commits together. Reverting only Step 2 leaves an unused method and the original defect.

## Out of scope
- `commitGeometry()`: D02 option B, no ticket until an editor needs it.
- Removal of `flushMeshData` and `sealMaterialLibrary`: ticket 55.
- Invalid mesh handles on an instance: ticket 48.

## Cold-read answer key
- Files touched: `gpu_scene.h`, `gpu_scene.cpp`, `engine.cpp` (one line), `tests/test_gpu_scene.cpp`.
- First red test: `rf.31.sealed_upload_throws` fails because the stub seal does not make `uploadMesh` throw.
- Command that proves the ticket is written: `ctest --test-dir build -R phosphor_tests`.
- Stops: an existing test uploads after sealing; a product upload outside `setup` and the loader.
