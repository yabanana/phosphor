```json plan-ticket
{
 "id": "65",
 "title": "One alpha-test body in meshlet.metal and no dead or contradictory culling residue",
 "epic": "R3",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its compare command and case list capture the parent revision, the parity oracle of the shared fragment body"}
 ],
 "needs": ["owner","gpu-window"],
 "decisions": ["D11","D22"],
 "lane": "geometry",
 "owns": ["shaders/meshlet.metal","src/renderer/meshlet_cull_math.h","src/renderer/meshlet_cull_reference.h","src/renderer/meshlet_cull_reference.cpp","src/renderer/meshlet_layout.h","src/renderer/meshlet_check.h","tests/test_meshlet_cull.cpp"],
 "shares": ["shaders/meshlet.metal","src/renderer/meshlet_cull_math.h","src/renderer/meshlet_cull_reference.h","tests/test_meshlet_cull.cpp"],
 "anchors": [
  {"file":"shaders/meshlet.metal","find":"fragment uint visibility_alpha_fs(","why":"first of the eight copies"},
  {"file":"shaders/meshlet.metal","find":"fragment uint visibility_alpha_lit_tt_vc_fs(","why":"last of the eight copies"},
  {"file":"shaders/meshlet.metal","find":"static float visibilityStackAlpha(const device GPUMaterial *materials, uint materialIndex, const device VisibilityTextureHandle *textures,","why":"the helper the shared body sits next to"},
  {"file":"src/renderer/meshlet_cull_math.h","find":"PHOSPHOR_MC_FN bool meshletIsSimilarity(","why":"dead shared function"},
  {"file":"src/renderer/meshlet_cull_reference.h","find":"float hizOcclusionMargin(float nearestDepth, float minTexel);","why":"function used only by its own test"}
 ],
 "tests": [
  {"id":"rf.65.alpha-entry-points","level":"L1","mutant":"drop visibility_alpha_lit_tt_vc_fs or rename it: the closed list of eight names no longer matches the source"}
 ],
 "gates": [
  {"id":"RF65-1","level":"L2","metric":"pixels different from the parent revision on cut-out scenes, one capture for each of the eight entry points","threshold":"0","control":"negate the cutoff comparison of the shared body: every cut-out scene must differ"}
 ],
 "state": "draft"
}
```

## Classification
- L06-07 S3 (alpha fragments part), L06-11 S4 · priority P2 · certainty: demonstrated from the source. L06-08 is a follow-up, see Out of scope.
- Nature: behaviour-preserving (steps 1 to 3). Step 2 needs D22: the compiled AIR text may change while the image must not.

## Objective
The visibility alpha test has one body behind its eight entry points, and the culling headers contain no dead function and no comment that contradicts the code.

## Evidence
- `shaders/meshlet.metal:942,959,985,1003,1069,1086,1112,1130`: eight fragments with the same body. They differ in three independent choices: implicit bias or explicit gradients, texture transform or not, vertex-colour alpha or not. The file has 8 `discard_fragment` calls, one per copy.
- Lines 981-984 and 1108-1111 explain the entry points: `metal-tt` cannot lower an unspecialised descriptor that references a function constant. The constraint is on names, not on bodies; `meshletObject<Pass>` (`:322-447`) already shares a body behind several names.
- `meshletIsSimilarity` and `MESHLET_SIMILARITY_TOL` (`src/renderer/meshlet_cull_math.h:82,127-142`) have no caller in `src`, `shaders`, `tests` or `bench`.
- `hizOcclusionMargin` (`meshlet_cull_reference.h:46-49`, `.cpp:54`) is called only by its own test (`tests/test_meshlet_cull.cpp:448-451`). The checker uses its own band.
- `src/renderer/meshlet_check.h:26` documents a rounding band of 1e-4; the code uses `kBand = 1.0e-3f` (`meshlet_check.cpp:15`).
- `src/renderer/meshlet_layout.h:34-35` says the lists are consumed at Vertex, Object and Mesh; the graph declares Object and Mesh (`mesh_renderer.cpp:570`) and spike F6-S4 measured that Vertex does not order them.

## Contracts
- The eight entry-point names, their argument indices and their pairing in `MeshRenderer::visibilityRasterDesc` stay: the pipeline script and the archive name them.
- Per-pixel result: same sample call, same footprint rule, same comparison `alpha * vertexAlpha < alphaCutoff`, same returned id.
- The implicit-bias variants keep `bias(...)`. They must not become gradient samples: the anisotropic footprint differs (comment at `:964-966`).
- The checker's tolerance does not change; only its comment does.

## Solution
A `static inline` template `visibilityAlphaKeep<bool ExplicitFootprint, bool TextureTransform>(...)` takes the interpolated uv, material index, vertex alpha, textures, temporal parameters and the extension pointer, and returns whether the pixel survives. Each entry point becomes a call, one `discard_fragment` helper and `return in.primitive.id`. Variants without vertex colour pass `1.0f`: the product by one is exact. Variants without transform pass a null extension pointer that the `false` branch never reads.

Rejected: one entry point with function constants, which `metal-tt` cannot lower here. Rejected: a macro that generates the functions, which hides the signatures from the reader and from the source tests. If the owner keeps D22 option A, step 2 is skipped and steps 1 and 3 are delivered.

## Removable
- About 70 of the 150 lines of the eight fragments: signatures and entry points stay (recount at the end).
- 17 lines of `meshletIsSimilarity` with its constant; `hizOcclusionMargin` with its declaration and 4 test lines.
- 2 comments that contradict the code.

## Callers, dependencies, risks
- Ticket 81 (alpha coverage rule) decides the coverage formula shared with other modules and may edit the same body. If 81 lands first, build on its function; otherwise 81 edits one body instead of eight.
- Ticket 20 rewrites `meshletWorldSphere` in the same header: textual conflict only.
- Tests that read `meshlet.metal` as text: find them with `rg -l "meshlet.metal" tests` and keep them green without weakening them; ticket 02 owns the helper for such tests.
- Derivatives inside an inlined helper are the same as in the entry point. The device image is the proof, not this argument.

## Metrics
- Initial: 8 bodies, 8 `discard_fragment`. Target: 1 and 1.
- Clone groups inside `meshlet.metal` reported by `./phosphor quality`: record before and after.
- Pipeline count and names: unchanged.

## Steps
### Step 1 — Characterise the entry points
**Do:** add `rf.65.alpha-entry-points`: the source declares exactly the eight names, and every name returned by `visibilityRasterDesc` is among them.
**Green:** passes before any change and after every step.
**Stop if:** the pipeline script references a ninth name.

### Step 2 — One alpha-test body
**Do:** add the template, convert the eight entry points, run `metal_syntax_check` where it covers shaders and report the module as uncompiled otherwise.
**Red:** `rg -c discard_fragment shaders/meshlet.metal` prints 8 today; the target is 1. This is a search, not a permanent test.
**Green:** the search prints 1, entry-point test still green, pipeline script test green.
**Stop if:** D22 is not approved, or a variant needs a fourth difference.

### Step 3 — Dead functions and comments
**Do:** delete `meshletIsSimilarity`, its constant and `hizOcclusionMargin` with its three checks; correct the two comments.
**Green:** the build has no reference left; `hizOccluded` keeps its own cases in the same test file.
**Stop if:** a caller appears on the branch being modified.

## Verification
- Regression: `rf.65.alpha-entry-points` and the existing Hi-Z cases of `tests/test_meshlet_cull.cpp`.
- Formal: not applicable; the transformation is inlining plus a product by one.
- CPU: `cmake --build build --target phosphor_tests && ctest --test-dir build -R "^phosphor_tests$" --output-on-failure`.
- Device, later, by the coordinator: MSL compilation, archive regeneration check, RF65-1 on scenes that use each of the eight entry points (lit and legacy, with and without texture transform and vertex colour). An AIR difference is diagnostic only.

## Done when
- `cmake --build build --target phosphor_tests && ctest --test-dir build -R "^phosphor_tests$" --output-on-failure` passes.
- `rg -c discard_fragment shaders/meshlet.metal` prints 1; `rg "meshletIsSimilarity|hizOcclusionMargin" src shaders tests bench` prints nothing.
- RF65-1 recorded with its control.

## Rollback
One commit per step. Reverting step 2 restores the archive entries without regeneration because names do not change.

## Out of scope
- Ticket 65a, needs D11: retire the mesh forward path and the spike options `--meshlet-object` and `--meshlet-triangle-cull`, with `gObjectStage`, `gTriangleCull`, four mesh entry points, the direct argument words and the empty `MeshRenderer::bindFrame`. It also changes the option parser, two pipeline entries, `tools/f15_vertex_color_check.py:212-213` and most of `tools/f6_check.sh`, which uses the forward mesh path as its subject.
- Not promoted to a ticket: the duplicated surface reconstruction of `material_lighting_guides` and `resolveVisibilityPixel` (`visibility_resolve.metal`). Only one copy is inside the exact-maths region, so sharing can change bits. The clones of `forward_surface.inc` belong with it.
- The unused `cameraForward` parameter of `makeCullParams`: not promoted to a ticket; it would add two files for one unused argument.
- Coverage formula: ticket 81. Conditional passes: ticket 60.

## Cold-read answer key
- Files touched: one shader, five headers or sources of the culling reference, one test file.
- First red check: the `discard_fragment` search of step 2; `rf.65.alpha-entry-points` is a characterisation, green from the start.
- Command that proves it: the `ctest` line, then RF65-1 on the device.
- Stops: D22 not approved; a ninth entry point.
