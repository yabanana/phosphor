```json plan-ticket
{
 "id": "60b",
 "title": "The overflow passes skip transparent instances through a frame parameter, not through twin pipelines",
 "epic": "R3",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"60","why":"option A of D10 comes first; it edits the same three passes, and in the frames it leaves without them the parameter has no effect"},
  {"id":"07","why":"its case list and compare command produce the parent images and graph dumps"}
 ],
 "needs": ["owner","gpu-window"],
 "decisions": ["D10","D22"],
 "lane": "geometry",
 "size_waiver": "51 files, one mechanism removed end to end: a warning, a report key, an option value, a build list, two archive entries and the tests that name the twins stop building or passing if separated. Steps 1 and 2 change 14 files and land alone; step 3 only deletes.",
 "owns": ["shaders/forward.metal","shaders/forward_surface.inc","shaders/forward_overflow_skip.inc","shaders/forward_overflow_skip.metal","shaders/material_passes_decals.metal","shaders/pipelines.mtl4-json","src/renderer/temporal_layout.h","src/renderer/overflow_skip.h","src/renderer/overflow_skip.cpp","src/renderer/transparent_list.h","src/renderer/transparent_list.cpp","src/renderer/blend_gate.h","src/renderer/union_owner_readiness.h","src/renderer/feature_pipelines.h","src/renderer/transparency_pass_rules.h","src/renderer/gpu_types.h","src/platform/metal/overflow_skip_cache.h","src/platform/metal/visibility_renderer.h","src/platform/metal/visibility_renderer.cpp","src/platform/metal/shadow_passes.h","src/platform/metal/shadow_passes.cpp","src/platform/metal/direct_lighting_passes.h","src/platform/metal/direct_lighting_passes.cpp","src/platform/metal/transparency_passes.h","src/platform/metal/transparency_passes.cpp","src/app/engine.h","src/app/engine.cpp","src/app/engine_f16_oit.cpp","src/core/launch_options.h","src/core/launch_options_f16.cpp","src/diagnostics/bench_report.h","src/diagnostics/bench_report.cpp","CMakeLists.txt","cmake/App.cmake","tools/archive_check.sh","tools/f16_battery/46c.json","tools/test_f16_collect.py","tools/test_f16_decal_module.py","tests/f16/13a.cmake","tests/test_overflow_skip.cpp","tests/test_overflow_indexed.cpp","tests/test_transparency_draw.cpp","tests/test_transparent_order_icb.cpp","tests/test_blend_gate.cpp","tests/test_visibility_feature_union.cpp","tests/test_union_owner_readiness.cpp","tests/test_decal_overflow.cpp","tests/test_transmission_route.cpp","tests/test_f16_report.cpp","tests/test_f16_options.cpp","tests/test_f16_layouts.cpp"],
 "shares": ["shaders/pipelines.mtl4-json","src/renderer/overflow_skip.h","src/renderer/overflow_skip.cpp","src/renderer/blend_gate.h","src/renderer/union_owner_readiness.h","src/renderer/feature_pipelines.h","src/renderer/transparency_pass_rules.h","src/renderer/gpu_types.h","src/platform/metal/visibility_renderer.h","src/platform/metal/visibility_renderer.cpp","src/platform/metal/shadow_passes.h","src/platform/metal/shadow_passes.cpp","src/platform/metal/direct_lighting_passes.h","src/platform/metal/direct_lighting_passes.cpp","src/platform/metal/transparency_passes.h","src/platform/metal/transparency_passes.cpp","src/app/engine.h","src/app/engine.cpp","src/app/engine_f16_oit.cpp","src/core/launch_options.h","src/core/launch_options_f16.cpp","src/diagnostics/bench_report.h","src/diagnostics/bench_report.cpp","CMakeLists.txt","cmake/App.cmake","tools/f16_battery/46c.json","tools/test_f16_decal_module.py","tests/test_overflow_skip.cpp","tests/test_overflow_indexed.cpp","tests/test_transparency_draw.cpp","tests/test_transparent_order_icb.cpp","tests/test_blend_gate.cpp","tests/test_visibility_feature_union.cpp","tests/test_union_owner_readiness.cpp","tests/test_decal_overflow.cpp","tests/test_transmission_route.cpp","tests/test_f16_report.cpp","tests/test_f16_options.cpp","tests/test_f16_layouts.cpp"],
 "anchors": [
  {"file":"src/renderer/temporal_layout.h","find":"u32 debugFlags, pad0;","why":"the free word that becomes the mask"},
  {"file":"shaders/forward_overflow_skip.inc","find":"if (candidateTransparent(materials[gi.materialIndex].flags, kTransparency))","why":"the only statement the twins exist for"},
  {"file":"src/app/engine.cpp","find":"prepareF16OverflowSkip(); // F16 ticket 13a: the three overflow owners prepare later in the frame","why":"the mask is known here, before the temporal parameters are uploaded"},
  {"file":"src/platform/metal/visibility_renderer.cpp","find":"servedFallback_ = serveOverflowSkip(overflowSkip_, pipelines_, servedFallback_,","why":"owner 1 of 3"},
  {"file":"src/platform/metal/shadow_passes.cpp","find":"receiverServed=serveOverflowSkip(overflowSkip,pipelines,receiverServed,receiverIntended);","why":"owner 2 of 3"},
  {"file":"src/platform/metal/direct_lighting_passes.cpp","find":"receiverServed=serveOverflowSkip(overflowSkip,p,receiverServed,","why":"owner 3 of 3"}
 ],
 "tests": [
  {"id":"rf.60b.skip-bits","level":"L1","mutant":"ignore the overflow-opaque control: the mask is the list bits instead of 0 and the negative control draws nothing opaque"}
 ],
 "gates": [
  {"id":"RF60b-1","level":"L2","metric":"pixels different from the parent revision: the case list of ticket 07 plus the forced-overflow captures of tools/f16_battery/13a.json and 13b.json, all with --pipeline-sync","threshold":"0","control":"--debug-transparency-corrupt overflow-opaque: 13a.b14 and 13a.b16 must still find a difference from the opaque-background twin"},
  {"id":"RF60b-2","level":"L2","metric":"under forced overflow: the frame that un-routes the last routed glass (route-toggle/late=1/declared=1), against the same frame with --pipeline-sync, and the frame that applies the first blended material (activation-toggle, --pipeline-sync), against the same frame of the parent revision","threshold":"0 different pixels and 0 fallback draws","control":"keep the mask of the previous frame: on the second frame it is 0, the instance is drawn by both passes and the image must differ (on the first frame it drops the same instances)"},
  {"id":"RF60b-3","level":"L2","metric":"render pipelines requested at load on the scene oit-planes-4/light=1, and names of forward_surface_tskip_vs in the archive script","threshold":"fewer than the parent; 0 names","control":"the parent binary: its request list contains the twins"}
 ],
 "state": "draft"
}
```

## Classification
- L06-01, option C of D10 · severity S3 · priority P2 · certainty: source read, modified shaders compiled on the CPU; the image is not proven until RF60b-1.
- Nature: refactoring with identical images. The compiled shader text changes, so D22 option B is a precondition. Two intended contract changes: the `overflow_skip` report object and the `no-full-twins` control disappear with their subject.

## Objective
The overflow passes skip transparent instances because of one value in the frame parameters. No pipeline exists only for that.

## Evidence
- The twins differ from the base pipelines by one parameter and one statement (`shaders/forward_overflow_skip.inc:66-69`). The value it tests is a pipeline constant, so every base pipeline needs a twin per list-bit value.
- The rest follows from that choice: requests, waits, holds, a ledger, counters, a verdict, three terms of the BLEND gate. Files: `overflow_skip.h` 344 lines, `overflow_skip.cpp` 360, `overflow_skip_cache.h` 68, the two shader files 117.
- `forward_surface_vs` is used by three descriptors only, the three overflow passes: `visibility_renderer.cpp:162`, `shadow_passes.cpp:44`, `direct_lighting_passes.cpp:139`. No other draw can see the new statement.
- The stage already reads `GPUTemporalParams` at slot 8, and `pad0` (`temporal_layout.h:16`) has no reader. The materials are at slot 3 of the same argument table, bound for Vertex and Fragment (`scene_renderer.cpp:351,727`).
- Order is right today: the list bits are known at `engine.cpp:1953` and the parameters are uploaded later, in `VisibilityRenderer::prepareFrame` (`visibility_renderer.cpp:226-231`).
- CPU trial on a scratch copy with the project flags: the seven modules that include the changed files compile. In `meshlet`, `visibility_resolve` and `material_passes_exact` the compiled instructions are identical; in `forward` only `forward_surface_vs` and its vertex-colour variant change.

## Contracts
- A frame that overflows stays complete, and a transparent instance is drawn once, by the transparent pass.
- The mask equals the list bits of the frame's transparent kernels. It is 0 when the list did not run and under `overflow-opaque`.
- The warning "overflow skip not served (--debug-transparency-corrupt overflow-opaque)" stays, printed once by the engine: `tools/f16_keys/13b.py` and `19.py` require it, and the log allowlist names it.
- A held BLEND edit is never applied later than today. It can be applied earlier, because the gate has three fewer pipelines to wait for.
- The DECALS exactness errors and `unionPipelinesReady` still request and wait for the three base pipelines.

## Solution
- `pad0` becomes `overflowSkipBits`. `forward_surface_vs` takes the materials and ends with the existing statement, reading `temporal.overflowSkipBits`. `candidateTransparent` with 0 is false for every material.
- `overflowSkipRuns` and its two arguments are deleted. Right after the mesh renderer is prepared, the engine assigns `MeshRenderer::transparentFrameBits()` to the parameters, or 0 under `overflow-opaque`.
- The three owners encode the pipeline they chose. Everything that served, held, counted or awaited a twin is deleted, including `setIndexedOverflowAllowed`: its answer is now always true.

Rejected: option B of D10, which loses the no-truncation guarantee. Rejected: a separate buffer for the mask; the free word is already uploaded, bound and read by the stage.

## Removable
- The five files above: 889 lines. The 19 lines of `overflowDrawnSlots` move into its only user, `tests/test_overflow_skip.cpp`.
- In that test file, seven cases of 716 lines on twins; the cases on the drawn list and on the rigs stay. In `tests/test_visibility_feature_union.cpp` 24 cases name the mechanism: delete those that test only it, keep those on the gate and the unions.
- Glue in the three owners, `engine_f16_oit.cpp` (`:576-678`), `engine.cpp`, the gate terms `Overflow*`, `noFullTwins`, the report object, the archive entries of the two twin stages. Count the net lines at the end.

## Callers, dependencies, risks
- Trap: `prepareF16OverflowSkip` also calls `prewarmF16UnionOwners()`. Keep that call at the same point.
- Trap: a later user of `forward_surface_vs` would lose transparent instances in normal frames. Say so in the comment of the stage.
- `tools/f16_battery/46c.json` rows `solo-vo`, `solo-vn`, `solo-ao` read the overflow-skip verdict through the rig script in `.scratch/f16/closure-a7`, and `solo-vc` is its control. The first three judge `fallback draws 0` instead; the last is retired.
- Control 13b.e4 (`46c.CTRL-13b-e4` and its marker step) is retired with its subject. Its patch removed a term of the rule that held the indexed draw when a pass served its base pipeline; that draw is always allowed now, so `covered_pixels_last` stays 921600 whatever the mask is and the step cannot fail. The claim that stays, that `overflow-opaque` reaches the opaque passes, keeps two checks: `rf.60b.skip-bits` for the mask on the CPU, 13a.b14 and 13a.b16 for the image on the device.
- The log checks that forbade `overflow skip not served (skip pipeline not final)`, and its allowlist line, go too: nothing prints it.
- Removing a report key follows the schema rule of the plan; the coordinator assigns the number.
- 60a stays useful: its five textures and their writes come from the passes, not from the twins.
- Tickets 61 and 85 edit the same owners: rebase.

## Metrics
- Indexed surface vertex stages 8 to 4, twin pipelines per base 1 to 3 (by list bits) to 0, readiness terms of the gate 8 to 5.
- Load time and archive size: report before and after, no target.

## Steps
### Step 1 — Parameter and statement
**Do:** rename the word, add the parameter and the statement; the engine still writes 0.
**Red:** `rf.60b.skip-bits` with a stub that returns the list bits always: the control row expects 0.
**Green:** CPU suite; the shader modules compile on macOS.
**Stop if:** a fourth pipeline uses `forward_surface_vs`.

### Step 2 — Switch
**Do:** write the mask, make the three owners encode their own pipeline, let the engine print the control warning.
**Green:** `metal_syntax_check`; RF60b-1 and RF60b-2 on the device before anything is deleted.
**Stop if:** one pixel differs: keep the twins and report the case.

### Step 3 — Delete the twins
**Do:** remove what is listed above; the coordinator updates the archive script on the device.
**Green:** the searches of Done when, the CPU suite, the Python tests of `tools`, RF60b-3.
**Stop if:** a gate of the F16 battery loses its only negative control.

## Verification
- CPU: `cmake --build build --target phosphor_tests && ctest --test-dir build -R "^phosphor_tests$" --output-on-failure`; `cmake --build build/linux --target metal_syntax_check`; `python3 tools/test_f16_collect.py` and `python3 tools/test_f16_decal_module.py`.
- Formal: not needed; the drawn list is the existing property test on `candidateTransparent` with every bit value.
- Device, later, by the coordinator: RF60b-1 to RF60b-3, API and shader validation.

## Done when
- `cmake --build build --target phosphor_tests && ctest --test-dir build -R "^phosphor_tests$" --output-on-failure` passes.
- `rg "tskip|OverflowSkipPipelines|no-full-twins|IndexedOverflowAllowed" src shaders tests cmake CMakeLists.txt` prints nothing.
- The three gates are recorded with their controls.

## Rollback
Revert step 3, then step 2. Step 1 alone writes 0 and changes no image.

## Out of scope
- Not declaring the passes: ticket 60. Their textures: ticket 60a.
- The other readiness terms of the BLEND gate and the pipeline-delay option.

## Cold-read answer key
- Files touched: the fifty-one in `owns`; steps 1 and 2 touch fourteen.
- First red test: `rf.60b.skip-bits`.
- Command that proves it: the `ctest` line, then RF60b-1 on the device.
- Stops: D10 option C or D22 option B not approved; a fourth user of the stage; one different pixel.
