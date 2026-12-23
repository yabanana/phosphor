```json plan-ticket
{
 "id": "60a",
 "title": "The five overflow-only textures exist only in frames that declare the overflow passes",
 "epic": "R3",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"60","why":"it provides mesh.overflowPossible() and removes the passes that read these textures from the common frame"}
 ],
 "needs": ["gpu-window","quiet-window"],
 "decisions": ["D10"],
 "lane": "geometry",
 "size_waiver": "two .metal files, one step each: the receiver keys are cleared in lighting_guides.metal, the four material targets in visibility_resolve.metal; each step builds and reverts alone",
 "owns": ["src/rendergraph/render_graph.h","shaders/lighting_guides.metal","shaders/visibility_resolve.metal","src/platform/metal/shadow_passes.cpp","src/platform/metal/direct_lighting_passes.cpp","tests/test_tbdr_passes.cpp"],
 "shares": ["src/rendergraph/render_graph.h","shaders/visibility_resolve.metal","src/platform/metal/shadow_passes.cpp","src/platform/metal/direct_lighting_passes.cpp"],
 "anchors": [
  {"file":"src/rendergraph/render_graph.h","find":"float color[4] = {0.0f, 0.0f, 0.0f, 0.0f};","why":"a float clear value cannot hold the all-ones key"},
  {"file":"shaders/lighting_guides.metal","find":"if (all(pixel < uint2(p.width,p.height))) keys.write(uint4(~0u),pixel);","why":"full-screen write of the keys, every frame"},
  {"file":"shaders/visibility_resolve.metal","find":"fallbackShading.write(float4(0),pixel);","why":"the four other full-screen writes"},
  {"file":"src/platform/metal/shadow_passes.cpp","find":"keyRef=b.createTexture(\"Indexed receiver keys\"","why":"creation of the 16 bytes per pixel texture"},
  {"file":"src/platform/metal/direct_lighting_passes.cpp","find":"fallbackShading=b.createTexture(\"Indexed DI shading normal roughness\"","why":"creation of the four material targets"},
  {"file":"src/platform/metal/metal_graph_executor.cpp","find":"c->setClearColor(MTL::ClearColor::Make(","why":"the clear value reaches Metal as doubles"}
 ],
 "tests": [
  {"id":"rf.60a.clear-value-exact","level":"L1","mutant":"store the colour clear value as float: 4294967295 reads back as 4294967296"},
  {"id":"rf.60a.clear-beside-preserve","level":"L1","mutant":"declare the key attachment with LoadIntent::Preserve: its load action is Load instead of Clear"}
 ],
 "gates": [
  {"id":"RF60a-1","level":"L2","metric":"pixels different from the parent revision, captured with the case list of ticket 07 plus one run with forced meshlet overflow","threshold":"0","control":"skip the receiver pack in the forced run: the image must differ. Clearing the keys to 0 is seen by --debug-lighting 1, not by the image, because an overflow frame draws the whole scene through the fallback"},
  {"id":"RF60a-2","level":"L2","metric":"the five texture names in the graph dump of a common run, and in the dump of a forced-overflow run","threshold":"0 and 5","control":"the dump of the parent revision: all five names are present in the common run"},
  {"id":"RF60a-3","level":"L3","metric":"GPU frame time before and after, paired, serial timing","threshold":"open: the paired noise measured by ticket 07","control":"--debug-gpu-cost of a known size must be detected"}
 ],
 "state": "draft"
}
```

## Classification
- L06-01, second part (option A of D10) · severity S3 · priority P2 · certainty: demonstrated from the source; the memory saved after aliasing and the time saved are not measured.
- Nature: optimisation, image-identical. No contract change.

## Objective
A frame that cannot overflow neither creates nor writes the five textures that only the indexed overflow fallback uses.

## Evidence
- "Indexed receiver keys" (RGBA32Uint, 16 bytes per pixel) is created in "Shadow receiver clear" (`src/platform/metal/shadow_passes.cpp:617-620`) and written on every pixel by `shadow_receiver_clear` (`shaders/lighting_guides.metal:13-18`).
- "Indexed DI shading normal roughness" and "Indexed DI albedo metallic" (RGBA16Float), "Indexed material occlusion" (R16Float) and "Indexed resolve emission" (R32Uint) are created in "Pre-resolve material lighting guides" (`src/platform/metal/direct_lighting_passes.cpp:373`) and written on every pixel by `material_lighting_guides` (`shaders/visibility_resolve.metal:460`).
- Their only readers are "Indexed receiver pack" (`shadow_passes.cpp:636`) and "Indexed DI receiver pack" (`direct_lighting_passes.cpp:380-381`). Both skip a pixel whose key is still the clear value (`lighting_guides.metal:34,89`). Ticket 60 removes both passes when overflow is impossible, so these five writes per pixel have no reader left.
- Size: 38 bytes per pixel, 78,796,800 bytes at 1920x1080, before aliasing in the transient heap.
- The values written are constants: all ones for the keys; 0, 0, 1 and 0 for the others. A render pass can produce them as clear values. The two overflow raster passes already write these textures, today with `LoadIntent::Preserve` (`shadow_passes.cpp:633`, `direct_lighting_passes.cpp:375`).
- Trap: `rg::ClearValue::color` is `float` (`src/rendergraph/render_graph.h:135`). The all-ones key 4294967295 rounds to 4294967296 in float, out of range for a 32-bit unsigned texel. The executor passes the value to `MTL::ClearColor`, which holds doubles (`metal_graph_executor.cpp:430`); a double holds 4294967295 exactly.

## Contracts
- With overflow the frame stays complete: same keys, same fallback values, same packs.
- `GPUShadowCounters` is zeroed every frame, with or without overflow: other passes add to it.
- `motion`, the DI surfaces and the lobe guide are still initialised on every pixel by `material_lighting_guides`.
- No GPU allocation in measured frames (rule O7).

## Solution
- `ClearValue::color` becomes `double[4]`. Existing callers assign float values, which convert without change.
- "Shadow receiver clear" writes only the counters: its kernel loses the texture and runs on one thread.
- The keys are created in "Indexed overflow receiver prepass" and written there with `LoadIntent::Clear` and the all-ones value.
- The four material targets are created in "Indexed overflow material receivers" with `LoadIntent::Clear` (occlusion clears to 1). `material_lighting_guides` loses four texture arguments and line 460.
- The raster clear covers the whole attachment; the kernels covered only the active extent. The packs read only the active extent, so the difference is not observable.

Rejected: a flag in `GPUDIParams` that skips the writes, with 1x1 stand-in textures. It keeps the arguments and adds a branch and a second resource path for the same saving.
Rejected: clearing the keys to 0 and storing `slot + 1`. It avoids the double but changes the key encoding in three shader files.

## Removable
From the common frame: five textures, five full-screen texel writes and four kernel arguments; the full-screen clear dispatch becomes one thread. In an overflow frame the compute writes become load actions.

## Callers, dependencies, risks
- `ShadowPasses::receiverKeys()` keeps the reference of the last built graph. Reset it to an invalid reference when the graph is rebuilt, so that a wrong reader fails at declaration.
- The same kernel text is compiled in four modules (`shaders/material_passes*.metal` include `visibility_resolve.metal`). Any recorded digest of `material_lighting_guides` changes and must be recorded again.
- `tests/test_decal_texture.cpp`, `tests/test_decal_probe.cpp` and `tests/test_guide_capture.cpp` read the two shader files as text and must stay green.
- Assumption, not measured here: Metal converts the double 4294967295 to the all-ones texel. The forced-overflow run of RF60a-1 decides it.
- Tickets 40, 41, 50 and 51 also edit `render_graph.h`, 54 and 94 `visibility_resolve.metal`: rebase, no order required.

## Metrics
- Initial, common frame: 5 textures, 38 bytes per pixel, 2 kernels that write them. Target: 0, 0, 0.
- Read the transient heap size from the report before and after. No target is stated because aliasing decides it.

## Steps
### Step 1 — Exact clear value
**Do:** widen `ClearValue::color` and add the two tests in `tests/test_tbdr_passes.cpp`, with a graph whose raster pass preserves one attachment and clears a uint one.
**Red:** `rf.60a.clear-value-exact` fails today by value: the attachment plan holds 4294967296.
**Green:** both tests pass and the existing cases of the file are unchanged.
**Stop if:** `ClearValue` is compared or hashed by code that relies on its size.

### Step 2 — Receiver keys
**Do:** move the creation and the clear to the prepass, reduce the clear kernel to the counters, dispatch one thread, reset the reference on rebuild.
**Green:** CPU suite and `metal_syntax_check` pass; the shaders compile on macOS.
**Stop if:** a pass other than the two packs reads the keys.

### Step 3 — Material targets
**Do:** the same for the four targets; delete the four arguments, line 460 and their bindings.
**Green:** CPU suite green, including the text tests listed above.
**Stop if:** shader validation reports an unbound texture in `material_lighting_guides`.

## Verification
- Regression: `rf.60a.*`, `tests/test_tbdr_passes.cpp`, `tests/test_guide_capture.cpp`, the `rf.60.*` tests.
- CPU: `cmake --build build --target phosphor_tests && ctest --test-dir build -R "^phosphor_tests$" --output-on-failure` and `cmake --build build/linux --target metal_syntax_check`.
- Device, later, by the coordinator: RF60a-1 to RF60a-3 with API and shader validation; run the forced case on a scene with shadows and ReSTIR, otherwise the packs do not exist.

## Done when
- `cmake --build build --target phosphor_tests && ctest --test-dir build -R "^phosphor_tests$" --output-on-failure` passes.
- RF60a-1 and RF60a-2 recorded with their controls. RF60a-3 recorded even if the gain is zero.
- If neither the transient heap nor the frame time improves, steps 2 and 3 are not merged: the saving was already covered by aliasing.
- New base recorded, because the graph dumps change on purpose: parent sha, list of changed dumps, no changed image.

## Rollback
Steps 2 and 3 revert independently. Step 1 can stay.

## Out of scope
- "Pre-resolve pixel motion", world position and geometric normal: they have readers in the common frame.
- The overflow twins: ticket 60b. It does not make this ticket useless: the textures and their full-screen writes belong to the passes, not to the twins, and stay the same with or without them.

## Cold-read answer key
- Files touched: the six in `owns`.
- First red test: `rf.60a.clear-value-exact`.
- Command that proves it: the `ctest` line, then RF60a-1 with forced overflow on the device.
- Stops: another reader of the keys; a size-dependent use of `ClearValue`; an unbound texture under validation.
