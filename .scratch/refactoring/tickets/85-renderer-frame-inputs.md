```json plan-ticket
{
 "id": "85",
 "title": "Frame inputs of the scene and mesh renderers are values handed over once, not setters with an implicit order",
 "epic": "R4",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its case list and compare command capture the parent revision"},
  {"id":"60","why":"it makes the overflow draws conditional in the same functions; the inputs are defined on the reduced set of passes"}
 ],
 "needs": ["owner","gpu-window"],
 "decisions": ["D01"],
 "lane": "geometry",
 "size_waiver": "one interface change: the struct, its two consumers, the producers of its addresses, the single call site and the test must change together or the build breaks",
 "owns": ["src/renderer/forward_frame_inputs.h","src/platform/metal/scene_renderer.h","src/platform/metal/scene_renderer.cpp","src/platform/metal/mesh_renderer.h","src/platform/metal/mesh_renderer.cpp","src/platform/metal/visibility_renderer.cpp","src/platform/metal/direct_lighting_passes.h","src/platform/metal/direct_lighting_passes.cpp","src/app/engine.cpp","tests/test_forward_frame_inputs.cpp","tests/test_overflow_skip.cpp","tests/test_visibility_feature_union.cpp","tests/CMakeLists.txt"],
 "shares": ["src/platform/metal/scene_renderer.h","src/platform/metal/scene_renderer.cpp","tests/test_overflow_skip.cpp","tests/test_visibility_feature_union.cpp","src/platform/metal/mesh_renderer.h","src/platform/metal/mesh_renderer.cpp","src/platform/metal/visibility_renderer.cpp","src/platform/metal/direct_lighting_passes.h","src/platform/metal/direct_lighting_passes.cpp","src/app/engine.cpp","tests/CMakeLists.txt"],
 "anchors": [
  {"file":"src/platform/metal/scene_renderer.h","find":"void setDrawGate(MTL::GPUAddress gate) { drawGate_ = gate; }","why":"the setter that prepareFrame silently resets"},
  {"file":"src/platform/metal/mesh_renderer.cpp","find":"scene_.setDrawGate(frames_[params.slot].gate->gpuAddress());","why":"its only caller, valid only after SceneRenderer::prepareFrame"},
  {"file":"src/platform/metal/visibility_renderer.cpp","find":"scene_.setTemporalInputs(previousInstances_[view_]->gpuAddress(), temporalAddress_);","why":"a renderer that writes into the argument table of another"},
  {"file":"src/platform/metal/direct_lighting_passes.cpp","find":"scene.setLobeGuideInputs(","why":"the lobe guide, or the DI parameters in its slot"},
  {"file":"src/platform/metal/visibility_renderer.cpp","find":"if (lighting_) scene_.setLightingInputs(","why":"a setter called inside an encode callback"}
 ],
 "tests": [
  {"id":"rf.85.temporal-pair","level":"L1","mutant":"accept previousInstances without temporalParams: the error text is empty"},
  {"id":"rf.85.guide-pair","level":"L1","mutant":"accept a lobe guide without its parameters: the error text is empty"},
  {"id":"rf.85.visibility-needs-gate","level":"L1","mutant":"treat a zero gate as valid with the mesh path: the forgotten hand-over is not reported"}
 ],
 "gates": [
  {"id":"RF85-1","level":"L2","metric":"pixels different from the parent revision, captured with the case list of ticket 07 plus one run with forced meshlet overflow","threshold":"0","control":"hand over a zero draw gate: the run must stop with the named error"},
  {"id":"RF85-2","level":"L2","metric":"graph dump and command count per frame","threshold":"identical to the parent revision","control":"remove one pass from the compared dump: the comparison must fail"}
 ],
 "state": "draft"
}
```

## Classification
- L06-09 (option B) · severity S3 · priority P2 · certainty: demonstrated from the source.
- Nature: behaviour-preserving refactoring in every step. No image, pass or option changes.

## Objective
The engine hands the per-frame addresses to `SceneRenderer` and `MeshRenderer` in one checked call, so that no result depends on the order of setters spread over four classes.

## Evidence
- `SceneRenderer::prepareFrame` resets the draw gate to "always open" (`scene_renderer.cpp:244`). `MeshRenderer::prepareFrame` overwrites it (`mesh_renderer.cpp:416`). If the two calls are swapped, the indexed path draws the whole scene over the meshlets, without an error.
- `VisibilityRenderer::prepareFrame` writes slots 7 and 8 of the scene's argument table and slot 16 of the mesh tables (`visibility_renderer.cpp:231-232`).
- `DirectLightingPasses` writes the lobe-guide slots of the same table (`direct_lighting_passes.cpp:314-315`).
- "Visibility overflow fallback" writes the lighting slots from inside its encode callback (`visibility_renderer.cpp:705-708`), so the content of the table depends on which passes were encoded before.
- Five setters, six call sites, one reset. The order is fixed only by the sequence in `engine.cpp:1922,1952,1995,2055` and by comments ("the mesh path overrides it after prepareFrame").
- No failure is known today: the present order is correct. The finding is about how it can break.

## Contracts
- Same addresses in the same slots at every draw, including the DI parameters in the guide slot when the scene has no lobe guide.
- Without the mesh path the gate is the constant-1 word. Without visibility or direct lighting their slots stay unbound, as today.
- The lighting textures are graph resources: their handles exist only while encoding, so they remain an argument of the draw.
- No allocation is added per frame beyond the upload slices used today.

## Solution
- New portable header `forward_frame_inputs.h`: a plain struct with five `u64` addresses (`drawGate`, `previousInstances`, `temporalParams`, `lobeGuide`, `lobeGuideParams`; 0 means absent) and `forwardInputsError(inputs, meshPath, visibility)`, which names the missing partner or an absent gate.
- `SceneRenderer::bindFrameInputs(const ForwardFrameInputs&)` and `MeshRenderer::bindFrameInputs(...)` replace the setters. They throw `std::logic_error` with that text.
- The producers expose addresses: `VisibilityRenderer` already does (`temporalAddress()`, `previousPoseAddress()`); `MeshRenderer` and `DirectLightingPasses` gain one accessor each.
- `Engine` fills the struct once, after the last `prepareFrame` and before the graph key.
- `encodeOverlay` takes an optional pointer to the lighting parameters and textures; the callback passes them with the draw.

Rejected: passing everything to `SceneRenderer::prepareFrame`. The addresses are produced later in the frame by renderers that need its results. Rejected: a shared frame-context object that every renderer can write; it moves the implicit order into a larger struct.

## Removable
- 5 setters, 6 call sites, the `drawGate_` reset and 2 ordering comments. Net lines: not quantified, the new header and test are of similar size.
- Not reduced here: `VisibilityRenderer::prepareFrame` stays at 260 lines and cognitive complexity 139.

## Callers, dependencies, risks
- `encodeOverlay` has five callers: `visibility_renderer.cpp:709`, `shadow_passes.cpp:635`, `direct_lighting_passes.cpp:375`, `debug_overlays.cpp:159,180`. Only the first passes lighting; the default argument keeps the others unchanged.
- D01: this ticket waits until the F17 tickets that own the same files are merged. Ticket 74 moves the calling code out of `Engine`: do 85 first or rebase the single call.
- `tests/test_overflow_skip.cpp` and `tests/test_visibility_feature_union.cpp` read these calls as source text: update the expected text in the same commit, never the property they check. Ticket 60b deletes part of the first file: rebase if it landed.
- Metal 4 captures argument-table contents at the draw: binding earlier in the frame is safe only if nothing rewrites the slot before the encode. Step 2 checks this by listing every write to the five slots.

## Metrics
- Initial: 5 setters, 6 call sites, 4 classes that write the scene's argument table. Target: 0, 1 and 1.
- `./phosphor quality diff --base` on the owned files: no function may gain cognitive complexity except `Engine::frame`, by at most one call.

## Steps
### Step 1 — The struct and its rule
**Do:** add the header, the test file and its line in `tests/CMakeLists.txt`.
**Red:** the three `rf.85.*` tests against a rule that always returns an empty string.
**Green:** each incomplete combination returns a text that names the missing address.
**Stop if:** a sixth per-frame address is found.

### Step 2 — Draw gate, temporal and lobe-guide addresses
**Do:** add the accessors and the two `bindFrameInputs`, call them once from the engine, delete the three setters and the reset.
**Green:** CPU suite and `metal_syntax_check` green; `rg` finds no other write to the five slots.
**Stop if:** an address is consumed between its `prepareFrame` and the new call.

### Step 3 — Lighting inputs with the draw
**Do:** give `encodeOverlay` the optional lighting argument and delete `setLightingInputs`.
**Green:** same checks; the callback of the overflow fallback contains one call.
**Stop if:** another pass relies on the lighting slots left by the fallback.

## Verification
- Regression: `rf.85.*`; the characterisation is the parent revision, captured with the case list of ticket 07.
- Formal: not applicable; the rule is a finite table of five optional fields, enumerated by the test.
- CPU: `cmake --build build --target phosphor_tests && ctest --test-dir build -R "^phosphor_tests$" --output-on-failure` and `cmake --build build/linux --target metal_syntax_check`.
- Device, later, by the coordinator: RF85-1 and RF85-2 with API and shader validation, one run with forced overflow, one with two views.

## Done when
- `cmake --build build --target phosphor_tests && ctest --test-dir build -R "^phosphor_tests$" --output-on-failure` and `metal_syntax_check` pass.
- `rg "setDrawGate|setTemporalInputs|setLobeGuideInputs|setLightingInputs" src` prints nothing.
- RF85-1 and RF85-2 recorded with their controls.

## Rollback
Steps 2 and 3 revert independently; step 1 alone is unused code and must be reverted with step 2.

## Out of scope
- Extraction of the subsurface module (diffusion, walk, accumulation, history) from `VisibilityRenderer`: ticket 85a, after ticket 18 fixes the per-view history. It is the change that would reduce the 260-line function.
- `countCommands` as a side counter with about 30 call sites: not promoted to a ticket.
- Splitting `Engine::frame`: ticket 74. Graph key: ticket 70.

## Cold-read answer key
- Files touched: the thirteen in `owns`, two of them new.
- First red test: `rf.85.visibility-needs-gate` with its two companions.
- Command that proves it: the `ctest` line and `metal_syntax_check`, then RF85-1 on the device.
- Stops: D01 not cleared; a slot rewritten between the bind and the draw.
