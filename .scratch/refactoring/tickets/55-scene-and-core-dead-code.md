```json plan-ticket
{
 "id": "55",
 "title": "Remove members, constants and refusals that nothing can reach",
 "epic": "R3",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [],
 "needs": [],
 "decisions": [],
 "lane": "scene-core",
 "owns": ["src/renderer/gpu_scene.h","src/renderer/gpu_scene.cpp","src/scene/gltf_loader.cpp","src/app/engine.cpp","src/platform/metal/direct_lighting_passes.cpp","tests/test_gpu_scene.cpp","src/scene/components.h","src/scene/camera.h","src/scene/camera.cpp","src/core/types.h","src/core/launch_options.cpp","src/diagnostics/frame_stats.h","src/diagnostics/frame_stats.cpp","src/diagnostics/bench_report.h","CMakeLists.txt","src/renderer/scene_store.cpp","src/diagnostics/soc_results.cpp","tests/test_soc_results.cpp"],
 "shares": ["src/renderer/gpu_scene.h","src/renderer/gpu_scene.cpp","src/scene/gltf_loader.cpp","src/app/engine.cpp","src/platform/metal/direct_lighting_passes.cpp","tests/test_gpu_scene.cpp","src/scene/components.h","src/scene/camera.h","src/scene/camera.cpp","src/core/types.h","src/core/launch_options.cpp","src/diagnostics/bench_report.h","CMakeLists.txt","src/renderer/scene_store.cpp","src/diagnostics/soc_results.cpp","tests/test_soc_results.cpp"],
 "size_waiver": "steps 1 to 3 only delete declarations, their definitions and at most one call each; the compiler checks completeness, and each step is one commit on its own files; step 4 is one function",
 "anchors": [
  {"file":"src/app/engine.cpp","find":"gpuScene_->sealMaterialLibrary();","why":"only product call of the unread seal"},
  {"file":"src/platform/metal/direct_lighting_passes.cpp","find":"lightScene.rebuild(g,s,g.lights());","why":"only reader of a list that is always empty"},
  {"file":"src/core/types.h","find":"constexpr u32 FRAMES_IN_FLIGHT      = 2;","why":"unread constant that contradicts METAL_FRAMES_IN_FLIGHT"},
  {"file":"src/diagnostics/soc_results.cpp","find":"out = runs.front();","why":"the merge starts from the first run only"},
  {"file":"src/core/launch_options.cpp","find":"Visibility IDs allow at most 128 triangles per meshlet","why":"refusal already made by the option parser"},
  {"file":"src/scene/components.h","find":"struct CameraComponent {","why":"component without a user"}],
 "tests": [
  {"id":"rf.55.merge_union","level":"L1","mutant":"start again from the first run only: the benchmark present in the second run is absent from the result"},
  {"id":"rf.55.material_edit_after_sync","level":"L1","mutant":"make setMaterialDescription return false after the first sync: the edit version stays at 1 and the test expects 2"}],
 "gates": [],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | certainty |
|---|---|---|---|---|
| L03-11, L14-04 | S4, S3 | P3 | behaviour-preserving (step 1) | deduced: no caller in src, tests, bench, tools |
| L02-11 | S4 | P3 | behaviour-preserving (steps 2, 3) | refusals proved unreachable with Z3, the rest deduced |
| L02-12, option A | S4 | P3 | bugfix (step 4) | deduced from the source |

## Objective
Nothing in the scene and core modules is declared, compiled or documented without a reader, and merging benchmark runs loses no benchmark.

## Evidence
- `src/renderer/gpu_scene.h`: `updateInstances` (53), `updateLights` (56) and `updateMaterials` (62) have no caller. `flushMeshData` (118) is empty; its one caller is `gltf_loader.cpp:231`.
- The seal: the comment at 95-97 says later edits are rejected, 85-89 says they are always valid. The code accepts them. `materialLibrarySealed()` is read only by `tests/test_gpu_scene.cpp`.
- `GpuScene::lights()` has one reader, `direct_lighting_passes.cpp:181`. Since `updateLights` has no caller, that reader always gets an empty list: at a scene load the local-light scene is built without the punctual lights, and line 214 rebuilds it every frame with the real ones.
- `CameraComponent` (`components.h:151`); `Camera::getPrevViewProjection`, `setMoveSpeed`, `setMouseSensitivity`, `getFar`, and the fields only they expose (`prevViewProjection_`, `farPlane_`): no user.
- `scene_store.cpp:1261` and `:2019` mention a swap-and-pop of slots that no longer exists.
- `src/core/launch_options.cpp`: 1422 repeats the limit enforced at 1010; 1461 is covered by 1456; the `shadowCache` half of 1515 is covered by 1514. Proof: `../proofs/L02-implications.py`.
- `src/diagnostics/frame_stats.cpp`: 147 lines, six functions called only by one another. `src/core/types.h:20-23`: four unread constants; `FRAMES_IN_FLIGHT = 2` contradicts the real value 3. `LightingReport::historyResets` (`bench_report.h:233`): never written nor printed.
- `mergeRuns` (`soc_results.cpp:249-291`) copies the first run and looks for its benchmarks in the others. One missing from a later run becomes `Failed`; one missing from the first run disappears.

## Contracts
- Images, the run report and its schema do not change.
- Every rejected combination of options stays rejected with the same message: only branches that no input reaches are removed.
- Material edits stay valid at any time and bump `materialEditVersion()`.
- `FrameStats::update` and the accessors used by the performance panel stay.
- Merging runs that contain the same benchmarks gives the same result as today.

## Solution
Delete declarations and definitions together. At `direct_lighting_passes.cpp:181` pass an empty span explicitly: that is today's behaviour, now visible. `mergeRuns` starts from the union of the benchmark ids, in order of first appearance; a benchmark missing from any run is `Failed` with a note naming the run.

Rejected: feeding the real lights at the load. It would change the first allocation and is a decision for the owner of that pass. Rejected: a separate CMake library for the SoC model (L02-12, option B): it moves files without removing work.

## Removable
Eight public members of `GpuScene` with three fields (seal, instances, lights), one component, four camera methods with two fields, four constants, one report field, one source file and two and a half refusals. The core part is about 170 lines (review L02); the scene part is not quantified.

## Callers, dependencies, risks
- The compiler finds every missed caller, except in code built only on macOS: the coordinator builds the app and the spikes.
- The constructor argument `farPlane` of `Camera` has about twenty call sites; it stays in this ticket.
- `launch_options.cpp` is also edited by tickets 04, 15, 43 and 76, and `CMakeLists.txt` by several: each step is a separate commit so that conflicts stay local.
- Ticket 50 removes the only product user of `soc_model`. If it lands first, step 4 is unchanged.

## Metrics
- Names removed: count with the search of "Done when" 5; it finds 33 lines today, all declarations, their definitions, the two product calls and the seal test.
- Lines: `git diff --shortstat` per step; the total of steps 1 to 3 must be negative.
- Translation units of the core library: one fewer.

## Steps
### Step 1 — Scene and camera members
- **Do:** delete the members listed for `GpuScene`, `Camera` and `components.h`; make the empty span explicit; correct the two comments of the store. Turn the seal test into `rf.55.material_edit_after_sync`.
- **Red:** none for a pure removal; the characterisation is `rf.55.material_edit_after_sync`, green before and after.
- **Green:** the unit tests, `metal_syntax_check` and the spikes build.
- **Stop if:** a caller appears on macOS only.

### Step 2 — Core and diagnostics
- **Do:** delete the four constants, `historyResets` of the lighting report, `frame_stats.cpp`, its declarations and its line in `CMakeLists.txt`.
- **Green:** build and tests pass; the report of a unit-test run is byte-identical.
- **Stop if:** a tool reads one of the names.

### Step 3 — Unreachable refusals
- **Do:** delete the branches at 1422 and 1461 and the `shadowCache` term at 1515.
- **Green:** `../proofs/L02-implications.py` still reports the three implications on the previous revision; the option tests pass with the same messages.
- **Stop if:** ticket 15 or 43 has changed the order of the checks: rerun the proof on the new text first.

### Step 4 — Merge every benchmark
- **Do:** start `mergeRuns` from the union of the ids.
- **Red:** `rf.55.merge_union`: a benchmark present only in the second run must appear as `Failed`; today it is absent.
- **Green:** the test and the existing case "soc results: merging runs" pass.
- **Stop if:** a consumer relies on the order of the first run.

## Verification
- The proof of the refusals assumes the order of the checks in the reviewed file.
- CPU: full unit tests. Coordinator: build of the app and of `bench/` on macOS; no image check is needed if step 1 contains only removals.

## Done when
1. `cmake --build build/f16-writer-asan --target phosphor_tests`: exit 0.
2. `build/f16-writer-asan/tests/phosphor_tests -tc="rf.55.*"`: exit 0, no sanitizer report.
3. `ctest --test-dir build/f16-writer --output-on-failure`: exit 0.
4. `cmake --build build/f16-writer --target metal_syntax_check`: exit 0.
5. This search finds nothing (`legacy/` keeps its own copies and is not built):
   `rg -n '\b(updateInstances|updateLights|updateMaterials|flushMeshData|sealMaterialLibrary|materialLibrarySealed_?|CameraComponent|getPrevViewProjection|prevViewProjection_|setMoveSpeed|setMouseSensitivity|getFar|farPlane_|FRAMES_IN_FLIGHT|MAX_BINDLESS_TEXTURES|MAX_BINDLESS_BUFFERS|MAX_MESHLETS_PER_MESH)\b|frame_stats\.cpp' src tests bench tools shaders cmake CMakeLists.txt`
   and `rg -n historyResets src/diagnostics/bench_report.h` no longer lists the field of `LightingReport`.

## Rollback
Each step is an independent commit.

## Out of scope
- Moving `extractFrameScene`, `FrameScene`, `forwardPassWork` and `sceneVariant(const FrameScene&)` to test support: follow-up of this ticket. They serve as a reference for eight test files and `bench/f9_spike`, so the move touches at least fourteen files.
- A metric (not a benchmark) missing from the first run: follow-up of this ticket.
- `GPULight::shadowMapIndex`, unread but part of the GPU layout: note in `../review/L03.md` (L03-09). Lighting dead code: ticket 56.

## Cold-read answer key
- Files touched: the files of `owns`, by step.
- First red test: `rf.55.merge_union`, because the merge only knows the ids of the first run.
- Command that proves the ticket is written: commands 3 and 5 of "Done when".
- Stops: a caller exists only on macOS, or the order of the option checks has changed.
