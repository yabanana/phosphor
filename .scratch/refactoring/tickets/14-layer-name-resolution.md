```json plan-ticket
{
 "id": "14",
 "title": "A layer stack never reaches the GPU with a material index outside the library",
 "epic": "R1",
 "kind": "contract",
 "state": "draft",
 "lane": "materials and BSDF",
 "roadmap": [],
 "needs": [],
 "blocked_by": [],
 "decisions": [],
 "owns": ["src/renderer/material_description_io.cpp","src/renderer/material_description.h","src/renderer/material_description.cpp","src/renderer/scene_store.cpp","src/scene/gltf_material_extensions.cpp","tests/test_material_description_io.cpp","tests/test_scene_store.cpp","tests/test_gltf_materials.cpp"],
 "shares": ["src/renderer/material_description_io.cpp","src/renderer/material_description.h","src/renderer/material_description.cpp","src/renderer/scene_store.cpp","src/scene/gltf_material_extensions.cpp","tests/test_scene_store.cpp","tests/test_gltf_materials.cpp","tests/test_material_description_io.cpp"],
 "anchors": [
  {"file":"src/renderer/material_description_io.cpp","find":"// F15.4 (texxform): a layer names its material;","why":"the loop that leaves an unknown name at ~0u"},
  {"file":"src/renderer/material_description.cpp","find":"u32 layerFeatureUnion(const LayerStack& stack, const std::vector<MaterialDescription>& library) {","why":"the new mask function goes next to it"},
  {"file":"src/renderer/scene_store.cpp","find":"void applyMaterial(u32 idx, GPUMaterial gm, const MaterialDescription* desc) {","why":"first of the three copies of the mask expression"},
  {"file":"src/renderer/scene_store.cpp","find":"[[nodiscard]] GPUMaterial entityRecord(const MaterialComponent& mc) const {","why":"second copy"},
  {"file":"src/renderer/scene_store.cpp","find":"const auto checkMaterial = [&](u32 idx, GPUMaterial exp, const MaterialDescription* desc) -> std::string {","why":"third copy, the self-check"},
  {"file":"src/scene/gltf_material_extensions.cpp","find":"info.warnings.push_back(\"invalid value: \" + problem);","why":"invalid values are reported and kept here"}
 ],
 "tests": [
  {"id":"rf.14.unknown-layer-name","level":"L1","mutant":"Remove the pre-pass: the call returns true and materialIndex stays ~0u"},
  {"id":"rf.14.out-of-library-index","level":"L1","mutant":"In storedFeatureMask test index <= size instead of index < size: index == size keeps the LAYERS bit"},
  {"id":"rf.14.invalid-ior","level":"L1","mutant":"Replace the domain test ior >= 1 by ior > 0: an authored 0.5 survives"}
 ],
 "gates": [
  {"id":"RF14-1","level":"L1","metric":"records whose flags carry LAYERS while a used layer index is >= the library size, over the test stacks","threshold":"0","control":"the mutant of rf.14.out-of-library-index"},
  {"id":"RF14-2","level":"L1","metric":"packed records of valid stacks against the parent revision","threshold":"byte-identical","control":"one changed uvScale is reported"}
 ]
}
```

## Classification
- L07-01 · S1 · priority P0 · bugfix (steps 1, 2) · certainty: proved from the source, all readers followed.
- L07-12 · S4 · contract change (step 3) · certainty: empirical for the two values below.

## Objective
A wrong layer name is an error with the name in it, and no layer index outside the material library can select the shader's layer path.

## Evidence
- `applyMaterialOverridesToScene` (`src/renderer/material_description_io.cpp:581-588`) looks a layer name up and does nothing when it is not found: `materialIndex` stays `~0u` and the function returns true.
- `validate` accepts it: `material_description.cpp:269-271` rejects a missing index only when the name is empty too, and checks the bound only when the caller passes `materialCount` (the file loader does not, `material_description_io.cpp:484`).
- `packMaterialExtensions` copies the index (`material_extension_pack.cpp:127`). The shaders read `materials[e3.layerMaterial[i]]` without a bound: `shaders/layer_resolve.h:125`, `:147`, `shaders/material_shading.h:690`.
- `scene_store.cpp:918-919` skips such an index when it computes the features, without a message.
- Counterexample: materials "base" and "rock"; an override gives "base" a stack whose layer names "rokc". Result: success, index 4294967295, out-of-bounds buffer read on the GPU.
- Second route: a description set by code (`terrain_fixture.cpp:528` writes indices directly) never passes the override loader.
- L07-12: `gltf_material_extensions.cpp:387` turns every `validate` error into a warning and keeps the value. Shown to matter for `KHR_materials_ior` below 1 and not 0 (ior -1 gives f0 = 1, a mirror) and for `iridescenceIor` below 1 (film ior 0 gives Fresnel 1).

## Contracts
- An override that names an unknown layer material fails with `material 'X': layer N names unknown material 'Y'` and changes nothing in the scene, like the existing baked-UV check.
- The first material of a duplicated name still wins.
- `MATERIAL_FEATURE_LAYERS` in a stored record implies that every packed layer index is below the library size. A stack that breaks it is drawn with its own base record, reported once per material.
- The pure functions (`applyMaterialOverrides`, `loadMaterialDescriptions`) may still hold a name that they cannot resolve: they have no library.
- glTF: an ior outside {0} and [1, inf) becomes 1.5; an iridescence ior below 1 becomes 1.3; the warning stays. Other invalid values keep today's behaviour: the authored negative emissive strength is kept on purpose (`tests/test_gltf_materials.cpp`, "noted, not applied").

## Solution
1. In `applyMaterialOverridesToScene` resolve all layer names of all changed materials in a pass before any texture is resolved and before `setMaterialDescription`.
2. Add `u32 storedFeatureMask(const MaterialDescription*, const std::vector<MaterialDescription>& library)` beside `layerFeatureUnion`. It returns `featureMask | layerFeatureUnion`, without the LAYERS bit and without the union when an index is out of range. The three copies of that expression in `scene_store.cpp` call it.
3. In the glTF parser replace the two invalid values by their defaults.
Rejected: a bound test in the shaders (cost in every layered pixel, and it hides the error); making `validate` reject unresolved names (a standalone description file legitimately has them); dropping a whole invalid glTF block (loses valid fields next to the wrong one).

## Removable
- Two of the three copies of the stored-mask expression in `scene_store.cpp`.

## Callers, dependencies, risks
- Callers of the override function: `scene_viewer.cpp:77`, `chess_fixture.cpp:238`. Both already turn false into an exception with the text.
- All shader readers of the stack test the LAYERS flag first: `material_shading.h:767`, `:788`, `layer_resolve.h:198`, `gi_common.h:119`, `rt_intersections.metal:80`, `:143`.
- Risk: the library grows after a stack was stored. The mask is computed from the library at apply time, so materials must be added before the stack that uses them, as today.
- Tickets 11, 12 and 29 also edit the glTF parser; 78 and 80 also edit the store.

## Metrics
- Copies of the mask expression: 3 before, 1 after. No per-frame cost: the test runs when a material is applied.

## Steps
### Step 1 — Reject unknown names
**Do:** Add the pre-pass and the message.
**Red:** In `tests/test_material_description_io.cpp` apply a stack naming "rokc" to a scene with "base" and "rock"; expect false, "rokc" in the error and an unchanged description. Today the call returns true.
**Green:** The case passes; a correct name still resolves to its index; the duplicate-name case takes the first.
**Stop if:** an override file of the repository now fails: report it, do not add an exception.

### Step 2 — One stored mask, guarded
**Do:** Add `storedFeatureMask`, first without the guard, and use it in the three places. Then add the guard and one `LOG_WARN` through `warnedLayers_`.
**Red:** In `tests/test_scene_store.cpp` store a stack with index equal to the library size and check that the record has no LAYERS bit. It fails before the guard.
**Green:** The case passes; the store self-check agrees; records of valid stacks are byte-identical.
**Stop if:** the first, unguarded, part changes any existing store test.

### Step 3 — Two invalid glTF values
**Do:** After reading `ior` and `iridescenceIor`, replace a value outside the domain by the default and warn with the old value.
**Red:** `KHR_materials_ior` with -1 must give 1.5 and a warning; today it gives -1. Same for `iridescenceIor` 0 and 1.3.
**Green:** Both pass; ior 0 stays 0; the emissive-strength case is unchanged.
**Stop if:** an asset of the test corpus uses such a value.

## Verification
- L1: `phosphor_tests` filtered on "RF 14" and on the existing override, store and glTF cases. No device check is needed: valid scenes keep identical records.

## Done when
- The three tests are green with their mutants red, and both gates are recorded.

## Rollback
Each step is one commit and reverts alone.

## Out of scope
- The layers' UV rotation (28a). Descriptions as one record (78). glTF accessor and texture errors (11, 12).

## Cold-read answer key
- Why two guards? The first gives the user the wrong name; the second covers indices written by code.
- What is drawn when an index is invalid? The stack's own base record, with one warning.
- Is a negative emissive strength changed? No.
