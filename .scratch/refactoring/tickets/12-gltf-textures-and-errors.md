```json plan-ticket
{
 "id": "12",
 "title": "A texture that fails to load is no texture, 16-bit images are converted, every refusal has a reason",
 "epic": "R1",
 "kind": "contract",
 "roadmap": [],
 "blocked_by": [{"id":"11","why":"both edit the glTF loader and its tests; 11 fixes the reads this ticket builds on"},
  {"id":"07","why":"its tool and case list capture the parent revision and compare two folders"}],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "gltf",
 "owns": ["src/scene/gltf_loader.cpp","src/scene/texture_manager.h","src/scene/texture_manager.cpp","src/platform/metal/metal_texture_manager.cpp","src/renderer/material_description_io.cpp","src/testbench/terrain_fixture.cpp","tests/test_gltf_loader.cpp","tests/test_texture_manager.cpp"],
 "shares": ["src/scene/gltf_loader.cpp","tests/test_gltf_loader.cpp","src/renderer/material_description_io.cpp","src/testbench/terrain_fixture.cpp","src/platform/metal/metal_texture_manager.cpp"],
 "anchors": [
  {"file":"src/scene/gltf_loader.cpp","find":"bindlessIndex = textures_.loadTextureFromMemory(","why":"passes the bytes of a 16-bit image as 8-bit"},
  {"file":"src/scene/gltf_loader.cpp","find":"LOG_ERROR(\"glTF has no scenes\");","why":"returns false with an empty lastError()"},
  {"file":"src/scene/texture_manager.cpp","find":"auto it = loadedPaths_.find(path);","why":"cache key without the colour space"},
  {"file":"src/platform/metal/metal_texture_manager.cpp","find":"LOG_ERROR(\"Bindless texture table full (%u)\", MAX_TEXTURES);","why":"white fallback of the backend"},
  {"file":"src/renderer/material_description_io.cpp","find":"ref.index = resolve(ref.path, ref.colorSpace == TextureColorSpace::SRGB);","why":"single place where an override texture resolves"},
  {"file":"tests/test_texture_manager.cpp","find":"TEST_CASE(\"invalid input falls back to the default white texture\")","why":"test that encodes the old contract"}],
 "tests": [
  {"id":"rf.12.png16","level":"L1","mutant":"take the low byte of each 16-bit component: the flat normal becomes 0 instead of 128"},
  {"id":"rf.12.missing_texture_per_slot","level":"L1","mutant":"return the white default from loadTexture on failure: the normal slot binds white and the comparison with the flat normal fails"},
  {"id":"rf.12.path_colour_space","level":"L1","mutant":"drop sRGB from the cache key: the second request returns the first index and the two indices are equal"},
  {"id":"rf.12.error_reason","level":"L1","mutant":"remove the lastError_ assignment of the no-scene exit: lastError() is empty and the check fails"},
  {"id":"rf.12.override_texture","level":"L1","mutant":"ignore an unresolved override texture: applyMaterialOverridesToScene returns true and the old binding stays"}],
 "gates": [
  {"id":"RF12-1","level":"L2","metric":"different pixels against the parent revision: the case list of ticket 07 (sponza-d2 is its glTF case) plus the scenes of tools/f15_chess_check.py, captured by this ticket on both","threshold":"0 pixels","control":"bind the white default to every normal slot: sponza-d2 must differ"}],
 "state": "draft"
}
```

## Classification
- L03-03: severity S1 · priority P0 · bugfix (step 1) · certainty empirical.
- L03-04: severity S2 · priority P1 · contract change (steps 2-4) · certainty empirical for the missing texture and the empty error, deduced from the source for the cache and the override path.

## Objective
A texture either has the decoded content the file describes or is absent, in which case its slot binds its own default, and a refused file always says why.

## Evidence
- `src/scene/gltf_loader.cpp:593`: tinygltf decodes a 16-bit PNG to 16-bit components and says so in `image.bits`. The loader passes the bytes without reading it. Probe case png16: a flat normal arrives as (0,128,0,128) (255,255,255,255) instead of (128,128,255,255).
- `src/scene/texture_manager.cpp:22` and `:37`, `src/platform/metal/metal_texture_manager.cpp:34` and `:46`: every failure returns the white texture. On a normal slot white is a tilted normal. Probe case missing-normal: `loadFromFile` is true and `normalTex` is white.
- `gltf_loader.cpp:603`: an image with neither data nor URI also binds white.
- `textureOr` (510) already picks the right default of each slot for `INVALID_TEXTURE_INDEX`, and `gltf_material_extensions.cpp` (81, 138) already warns for it.
- `texture_manager.cpp:13`: the path cache ignores `sRGB`. The same file asked as colour and then as data returns the colour version.
- `gltf_loader.cpp:221`: "glTF has no scenes" returns false with an empty `lastError()`, against `gltf_loader.h` ("Why the last loadFromFile() failed"). The scene was already changed at 203 and 215.
- `texture_manager.h:35` documents the metallic-roughness default as (0,128,0,255); the code creates white (63), which is right because the factors multiply it.
- Counterexamples: `../proofs/L03-probe-gltf.cpp`.

## Contracts
- 8-bit images reach `createTexture` with the same bytes as today.
- A glTF scene with a missing texture still loads and returns true.
- The four default textures and their contents do not change.
- `GpuScene::setMaterialDescription` keeps the current binding of a slot whose path is not resolved yet. That rule is for "not asked yet"; a failed resolution must not reach it.

## Solution
- `loadTexture`, `loadTextureFromMemory` and the backend return `INVALID_TEXTURE_INDEX` on failure. The caller, which knows the slot, chooses the default.
- Image depth: 8 passes through; 16 is converted to 8 with rounding, `(v * 255 + 32767) / 65535` in 32-bit unsigned arithmetic; any other depth is no texture, with a warning.
- Cache key: (path, sRGB).
- `lastError_` is set at every `return false`. The scene index is checked before the loader changes `GpuScene`.
- An override texture that does not resolve makes `applyMaterialOverridesToScene` return false with the slot and the path: its callers already turn that into an error. The terrain fixture, which already treats a missing map as an error, also refuses a map that does not decode.

Rejected: a 16-bit texture format for normal maps. It is a feature with a memory cost and needs its own reason. Also rejected: a slot parameter in `TextureManager`: the manager would have to know about materials.

## Removable
Four white fallbacks (two portable, two in the backend) and the white branch at 603. One wrong comment.

## Callers, dependencies, risks
- Callers of `loadTexture`: `gltf_loader.cpp`, `chess_fixture.cpp:235` and `scene_viewer.cpp:73` (both through the override resolver), `terrain_fixture.cpp:105-109`.
- Risk: procedural code that binds the returned index without a check now binds `INVALID_TEXTURE_INDEX`. The shaders already treat it as "factor only", but a normal slot must be checked in each fixture: the list above is complete at the reviewed revision, recount it. Callers of `loadTextureFromMemory` in the fixtures pass generated 8-bit data and cannot fail short of a full table.
- Existing test to change on purpose: the case named in the anchors, which asserts the white fallback.

## Metrics
- Failure paths that return a valid-looking texture: 5 today, target 0. Count: `rg -n "return defaultWhite_|return getDefaultWhite" src`; only the accessor in the header may remain.
- `return false` exits of `loadFromFile` without a reason: 1 today, target 0.

## Steps
### Step 1 — Convert 16-bit images
- **Do:** read `image.bits`; convert 16-bit data before the upload; refuse other depths.
- **Red:** `rf.12.png16`: first pixel expected (128,128,255,255), today (0,128,0,128).
- **Green:** the test passes and 8-bit uploads keep their bytes.
- **Stop if:** tinygltf reports 16 bits for data that is already 8-bit.

### Step 2 — Failure is no texture
- **Do:** change the return value in the manager and the backend; update the header contract and the old test; make the terrain fixture refuse an undecodable map.
- **Red:** `rf.12.missing_texture_per_slot`: for base colour, metallic-roughness, normal, occlusion and emission the slot must bind its own default; today the normal slot binds white.
- **Green:** the test passes and the material warnings name the slot.
- **Stop if:** a caller outside the list above uses the returned index.

### Step 3 — Key the cache by colour space
- **Do:** extend the key of `loadedPaths_`.
- **Red:** `rf.12.path_colour_space`: the two indices must differ; today they are equal.
- **Green:** the test passes; the same path and colour space still return one index.
- **Stop if:** a scene loads the same file twice and its texture memory grows: report the size.

### Step 4 — Give every refusal a reason
- **Do:** set `lastError_` for the missing scene and check it before any change of `GpuScene`; report an unresolved override texture.
- **Red:** `rf.12.error_reason`: `lastError()` must not be empty and `GpuScene` must be unchanged; today it is empty. `rf.12.override_texture`: expected false, today true.
- **Green:** both tests pass.
- **Stop if:** a committed override file names a texture that does not exist.

## Verification
- Regression: the cases png16 and missing-normal of the probe become doctest cases.
- Exhaustive check of the conversion: all 65,536 inputs, monotonic, 0 to 0, 65535 to 255, error at most half a step.
- Device checks for the coordinator: RF12-1; `metal_syntax_check` for the backend file. The eight benches of the visual check load no glTF file and cannot see this change.

## Done when
1. `cmake --build build/f16-writer-asan --target phosphor_tests`: exit 0.
2. `build/f16-writer-asan/tests/phosphor_tests -tc="rf.12.*"`: exit 0, no sanitizer report.
3. `ctest --test-dir build/f16-writer --output-on-failure`: exit 0.
4. `cmake --build build/f16-writer --target metal_syntax_check`: exit 0.
5. The coordinator records RF12-1. No capture is meant to change: a difference means a committed asset has a missing or 16-bit texture, and is reported before going on.

## Rollback
Step 1 is independent. Steps 2 and 4 go back together, because the override error relies on the invalid index.

## Out of scope
- Accessors, indices and nodes: ticket 11. Layer names in override files: ticket 14.
- An all-or-nothing load with staging of the whole scene: ticket 91 decides the construction API.
- Reporting refusals in the run report: ticket 48.

## Cold-read answer key
- Files touched: the eight files of `owns`.
- First red test: `rf.12.png16`, because the depth of the image is ignored.
- Command that proves the ticket is written: command 2 of "Done when".
- Stops: an unlisted caller of the texture index, or a committed override file with a missing texture.
