```json plan-ticket
{
 "id": "78",
 "title": "One function builds the base material record, one builds its description flags",
 "epic": "R4",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "12",
   "why": "both edit the glTF loader; the texture outcome of 12 is part of the material record"
  },
  {
   "id": "07",
   "why": "its tool and case list capture the parent revision and compare two folders"
  }
 ],
 "needs": [
  "gpu-window"
 ],
 "decisions": [
  "D01"
 ],
 "lane": "scene-store",
 "owns": [
  "src/renderer/material_record.h",
  "src/renderer/scene_extract.cpp",
  "src/scene/gltf_loader.cpp",
  "src/renderer/gpu_scene.cpp",
  "src/renderer/scene_store.cpp",
  "tests/test_material_record.cpp",
  "tests/CMakeLists.txt"
 ],
 "shares": [
  "src/scene/gltf_loader.cpp",
  "src/renderer/gpu_scene.cpp",
  "src/renderer/scene_store.cpp",
  "src/renderer/scene_extract.cpp",
  "tests/CMakeLists.txt"
 ],
 "anchors": [
  {
   "file": "src/renderer/scene_extract.cpp",
   "find": "GPUMaterial toGPUMaterial(const MaterialComponent& mat) {",
   "why": "first copy of the base mapping, without the emission clamp"
  },
  {
   "file": "src/scene/gltf_loader.cpp",
   "find": "// Build GPUMaterial from component and upload",
   "why": "second copy, through a temporary component"
  },
  {
   "file": "src/renderer/gpu_scene.cpp",
   "find": "for (size_t i = 0; i < 3; ++i) g.emissive[i] = std::max(0.0f, b.emissive[i]);",
   "why": "third copy, with the clamp"
  },
  {
   "file": "src/renderer/scene_store.cpp",
   "find": "[[nodiscard]] GPUMaterial entityRecord(const MaterialComponent& mc) const {",
   "why": "second copy of the flag composition"
  },
  {
   "file": "src/renderer/scene_store.cpp",
   "find": "if (desc && sceneDepthThickness(*desc)) want.flags |= MATERIAL_FLAG_SCENE_THICKNESS;",
   "why": "fourth copy, inside verify"
  }
 ],
 "tests": [
  {
   "id": "rf.78.paths_agree",
   "level": "L1",
   "mutant": "swap metallic and roughness in one path: the byte comparison of the three records fails on the first random description"
  },
  {
   "id": "rf.78.negative_emission",
   "level": "L1",
   "mutant": "remove the clamp from the shared function: the record holds -2 instead of 0"
  },
  {
   "id": "rf.78.flag_table",
   "level": "L1",
   "mutant": "shift the feature bits by one: the expected literal of every row differs"
  } ],
 "gates": [
  {
   "id": "RF78-1",
   "level": "L2",
   "metric": "different pixels against the parent revision: the case list of ticket 07 plus the scenarios of the material fixture and of tools/f15_chess_check.py, captured by this ticket on both",
   "threshold": "0 pixels",
   "control": "force roughness to 1 in the shared function: the scenes must differ"
  }
 ],
 "state": "draft"
}
```

## Classification
- Findings: L03-05 · severity S3 · priority P2 · certainty deduced from the source.
- Nature: behaviour-preserving (steps 1 to 3), one contract change (step 4: negative emission of a MaterialComponent).

## Objective
A base parameter or a feature bit reaches the GPU record through one function, whatever path the material comes from.

## Evidence
- Base parameters, three copies: `toGPUMaterial` (`src/renderer/scene_extract.cpp:13-38`); `GltfLoader::processMaterial` (`src/scene/gltf_loader.cpp:514-557`), which fills a temporary `MaterialComponent` and copies it again; `GpuScene::setMaterialDescription` (`src/renderer/gpu_scene.cpp:172-200`).
- They differ: the loader (527) and `setMaterialDescription` (184) clamp a negative emission to 0; `toGPUMaterial` (28-30) does not. A component with emission -2 puts -2 in the GPU record.
- Feature, thickness and transform bits, four copies in `src/renderer/scene_store.cpp`: `applyMaterial` (913-914, 945-947), `entityRecord` (1493-1497), and twice in `verify` (2277-2280 with 2307-2308; 2633-2636).
- The copy in `verify` is not an independent check: it calls the same helpers (`featureMask`, `layerFeatureUnion`, `ttFlagBits`).

## Contracts
- `GPUMaterial` layout and bit numbers do not change.
- A slot without a texture binds the default of that slot; in `setMaterialDescription` a path not resolved yet keeps the current binding.
- The description keeps the authored negative emission; only the GPU record is clamped.
- The alpha cutoff is 0 for a blended material.
- `setMaterialDescription` keeps the flags it does not own, the extension index and the transform index.
- Extension groups and transform blocks are allocated by the store, never by the shared functions.

## Solution
`src/renderer/material_record.h`, header only, no dependency on the store:
- `baseRecord(const BaseMaterial&, const BaseTextures&)` returns the record; `BaseTextures` holds the five indices already chosen by the caller, because the rule for a missing texture differs by caller.
- `descriptionFlags(const MaterialDescription*, u32 layerUnion, bool layerTarget)` returns feature, thickness and transform bits, and `DESCRIPTION_FLAGS` is the mask of the bits it owns. `ttFlagBits` moves here.

`toGPUMaterial` converts the component to a `BaseMaterial` and calls the first function. The loader passes the parsed description directly and the temporary component disappears.

Rejected: `MaterialComponent` holding a full description. It would remove the double representation, but every bench writes the component, so it belongs to the construction API (ticket 91).

## Removable
Two of three base mappings, three of four flag compositions, and the temporary component of the loader (about 35 lines there). Total lines not quantified.

## Callers, dependencies, risks
- `toGPUMaterial` is called by the store, by `extractFrameScene` (tests and one spike) and by verify.
- Loss of redundancy: once verify shares the function, a wrong bit is wrong on both sides. The literal table `rf.78.flag_table` replaces that check with an independent one and must land first.
- An entity material whose description is `unlit` does not get `MATERIAL_FLAG_UNLIT` today, because the component has no such field. Keep it in this ticket and record it as a characterised case.
- Tickets 11 and 12 edit the loader before this one. Ticket 79 comes after. Decision D01 keeps this group stopped until the F17 tickets that own the same files are integrated.

## Metrics
- Writers of `GPUMaterial::roughness` from authored data: 3 today, target 1. Count: `rg -n "roughness += " src/renderer src/scene` and read the matches.
- Uses of `sceneDepthThickness` in the store: 4 today, target 0.
- Compare complexity and duplicates with `./phosphor quality diff --base`; the clone groups of these functions must disappear.

## Steps
### Step 1 — Pin today's records
- **Do:** write `rf.78.paths_agree` (random descriptions with non-negative emission; reuse the shape of `randomDescription` in `tests/test_scene_store_hold_fuzz.cpp`) and `rf.78.flag_table` (one row per feature with a literal expected value, one with a layer union).
- **Green:** all pass on the unmodified code.
- **Stop if:** the three paths disagree on anything besides negative emission and the unlit flag: report the new divergence.

### Step 2 — One base record
- **Do:** add `baseRecord`; convert the three callers, keeping the clamp in the two that have it.
- **Green:** the tests of step 1 pass without a new expected value.
- **Stop if:** a caller needs a parameter that only it uses.

### Step 3 — One flag function
- **Do:** add `descriptionFlags`; convert `applyMaterial`, `entityRecord` and both places in `verify`.
- **Green:** the tests of step 1, the churn and the hold fuzz pass with their default seeds.
- **Stop if:** the held-placement check in verify needs a different rule: it would mean the copies had already diverged.

### Step 4 — Clamp the emission everywhere
- **Do:** move the clamp into `baseRecord` (contract change).
- **Red:** `rf.78.negative_emission`: a component with emission -2 must give 0, today it gives -2.
- **Green:** the test passes and `rf.78.paths_agree` now includes negative values.
- **Stop if:** a bench uses a negative emission on purpose.

## Verification
- The functions are pure: the test compares bytes on random descriptions plus one row per flag; no formal model is needed.
- During steps 2 and 3, print `materials()` of the store after each sync of the default fuzz seeds in both builds and compare the text. The print is a local patch, not committed: a stored digest would break at every new material field.
- Device checks for the coordinator: RF78-1.

## Done when
1. `cmake --build build/f16-writer-asan --target phosphor_tests`: exit 0.
2. `build/f16-writer-asan/tests/phosphor_tests -tc="rf.78.*"`: exit 0, no sanitizer report.
3. `ctest --test-dir build/f16-writer --output-on-failure`: exit 0.
4. The coordinator records RF78-1. Steps 1 to 3 change no capture. Step 4 is meant to change none either: if one differs, a scene has a negative emission and the stop condition applies.

## Rollback
Step 4 alone, or steps 2 and 3 together. The tests of step 1 stay.

## Out of scope
- Hold decisions that read these flags: ticket 79.
- The inverse mapping in `rt_proxy_transition.cpp`, used by one check: ticket 91.
- Fallback values of the shaders for a missing texture: ticket 81.

## Cold-read answer key
- Files touched: the seven files of `owns`.
- First red test: `rf.78.negative_emission`, because `toGPUMaterial` copies the value.
- Command that proves the ticket is written: command 2 of "Done when".
- Stops: an unknown divergence between the paths, or a bench with negative emission.
