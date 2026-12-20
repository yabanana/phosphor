```json plan-ticket
{
 "id": "07a",
 "title": "Chain host: PostChain runs the plan, uploads the parameter blocks and encodes the pre-exposure pass",
 "epic": "F17.0",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "07",
   "why": "it implements the class PostChain declared in post_f17_chain.h and calls the five factories the stub files define"
  },
  {
   "id": "06",
   "why": "the host executes the plan, the pre-exposure declaration, the capture mapping and the block filler of post_chain_rules.h, and the kernel calls postChainPreExposed"
  },
  {
   "id": "05",
   "why": "shaders/post_chain.metal follows the include and namespace lines of shaders/post_common.metal, the first F17 shader"
  },
  {
   "id": "03a",
   "why": "configFromOptions reads the F17 fields of LaunchOptions and calls f17EffectiveDebugView"
  },
  {
   "id": "02",
   "why": "post_f17_chain.cpp is built through its glob src/platform/metal/post_f17_*.cpp and the test through tests/f17/07a.cmake"
  }
 ],
 "needs": [],
 "decisions": [
  "D01",
  "D13",
  "D18"
 ],
 "lane": "foundation",
 "owns": [
  "src/platform/metal/post_f17_chain.cpp",
  "shaders/post_chain.metal",
  "tests/f17/test_post_chain_sites.cpp",
  "tests/f17/07a.cmake"
 ],
 "anchors": [
  {
   "file": "src/platform/metal/opaque_depth_copy.cpp",
   "find": "table_ = context_.device()->newArgumentTable(d, &error);",
   "why": "the exact calls that create an argument table (descriptor alloc, bind counts, label, creation, release of the descriptor)"
  },
  {
   "file": "src/platform/metal/opaque_depth_copy.cpp",
   "find": "enc->setArgumentTable(table_);",
   "why": "the exact encode sequence of a compute pass: texture lookups through the pass context, table bindings, pipeline state, table, one dispatch"
  },
  {
   "file": "src/platform/metal/opaque_depth_copy.cpp",
   "find": "copy_ = addOpaqueDepthCopyPasses(",
   "why": "the Metal side calling a portable declaration and passing its execution callback as a lambda that reads members at encode time"
  },
  {
   "file": "src/platform/metal/post_processor.cpp",
   "find": "pipe::PipelineDesc kernel(const char *name) {",
   "why": "the exact fields of a compute pipeline description (kind, label, functions)"
  },
  {
   "file": "src/platform/metal/post_processor.cpp",
   "find": "const auto p = context_.frameUploads().allocate(sizeof(params_));",
   "why": "a parameter block allocated from the per-frame upload ring while the frame is prepared and bound by address while encoding"
  },
  {
   "file": "src/platform/metal/pipeline_cache.h",
   "find": "[[nodiscard]] bool isFinal(pipe::PipelineHandle h) const { return registry_.isFinal(h); }",
   "why": "the presence condition of a pass: its pipeline is final"
  },
  {
   "file": "shaders/opaque_depth_copy.metal",
   "find": "kernel void opaque_depth_copy(",
   "why": "the shape of a compute kernel with a parameter block, a read texture, a write texture and a bounds guard"
  },
  {
   "file": "tests/test_decal_sites.cpp",
   "find": "std::string readSource(const std::string& relative) {",
   "why": "how a doctest reads a source file of the repository through PHOSPHOR_SOURCE_DIR"
  },
  {
   "file": "tests/f16/23.cmake",
   "find": "add_test(NAME f16_23_msl_pyramid",
   "why": "the existing ctest that compiles one shaders/*.metal file with -fsyntax-only -Wall -Werror (no GPU): the form that the helper f17_add_msl of ticket 02 wraps, used for this ticket's MSL probe"
  }
 ],
 "tests": [
  {
   "id": "F17 07a: the pre-exposure kernel calls the shared function and types no constant",
   "level": "L1",
   "mutant": "write clamp(source.read(gid).rgb * e, 0.0f, 65504.0f) in the kernel instead of calling postChainPreExposed: the count of 'postChainPreExposed(' is 0 instead of 1 and '65504' occurs once"
  },
  {
   "id": "F17 07a: the host declares passes only through the rules and allocates only from the engine",
   "level": "L1",
   "mutant": "declare the pass in the host with graph.addPass(...) instead of addPostPreExposurePass: the count of 'addPass(' in post_f17_chain.cpp is 1 instead of 0"
  },
  {
   "id": "F17 07a: the host passes the settings to every factory and the temporal address to the stages",
   "level": "L1",
   "mutant": "drop the assignment of frame.temporalParams: the count of 'frameBlocks_.temporalParams = ' in post_f17_chain.cpp is 1 instead of 2 (the assignment of 0 for an inactive plan remains)"
  },
  {
   "id": "SYNTAX 07a: the {SYNTAX} command of steps 3 and 4 over post_f17_chain.cpp (a command, not a doctest case)",
   "level": "L0",
   "mutant": "call makePostBloomStage(context_, pipelines_) without the settings: {SYNTAX} stops with an error line matching the regex no matching function for call to '?makePostBloomStage'? (clang's wording for a call to the single three-parameter declaration with two arguments, checked with clang++ -fsyntax-only on a reduction); the same mutant also fails doctest case 3 of section C (count of 'makePostBloomStage(context_, pipelines_, ' 0 instead of 1)"
  },
  {
   "id": "f17_07a_msl_chain",
   "level": "L0",
   "mutant": "read the exposure texture with a sampler that is not declared: the Metal compiler stops with an error in post_chain.metal"
  }
 ],
 "gates": [],
 "state": "frozen"
}
```

## Objective
One Metal file runs the plan of ticket 06: it constructs the requested stages, uploads the five parameter blocks each frame,
encodes the `Post pre-exposure` pass, calls the stages in order and answers the capture sources.

## Contracts
Decisions: D01 (one host, after reconstruction, colour at output size, depth and motion at render size), D13 (the host
forwards `fused`), D18 as amended (the chain input is pre-exposed RGBA16Float; the display pass must not multiply by the
exposure again: the host returns a 1×1 texture holding 1.0 for it; `post_fs` is not edited).

The class, its members and the stage contracts are declared by ticket 07 in `src/platform/metal/post_f17_chain.h`; this ticket
does not edit that header. Project rules that bind this ticket: pipelines only through
`PipelineCache::request(pipe::PipelineDesc)`, resolved with `compute(handle)` while encoding; no buffer or texture created here
(the textures are transients declared by the rules, the parameters come from `context.frameUploads()`); passes only through the
portable declarations (this file never calls `addPass`); no pipeline requested and no stage constructed for a stage that is
not requested.

### A. `PostChain` behaviour (`src/platform/metal/post_f17_chain.cpp`)
- `configFromOptions(o)` = `{postChainRequestFromOptions(o), f17EffectiveDebugView(o), o.debugPostViewLevel,
  o.debugPostView != PostDebugView::None, o.debugPostCorrupt}` (ticket 06, ticket 03a).
- Constructor: requests the pre-exposure pipeline with the description of the anchor `pipe::PipelineDesc kernel(const char
  *name) {` for the name `"post_pre_exposure"` (`d.kind = pipe::PipelineKind::Compute; d.label = name; d.functions = {name, "",
  ""};` then `pipelines_.request(d)`). That helper `kernel` is local to `post_processor.cpp` (an anonymous namespace), so
  the writer retypes it with these three field lines in an anonymous namespace of `post_f17_chain.cpp` and calls it once,
  `preExposure_ = pipelines_.request(kernel("post_pre_exposure"));`: the literal `"post_pre_exposure"` then occurs once in
  the file, as case 2 of section C counts (never a second time in a label, a variable or a comment). It then creates one argument table with the calls of the first anchor
  (`MTL4::ArgumentTableDescriptor::alloc()->init()`, `setMaxBufferBindCount(1)`, `setMaxTextureBindCount(4)`,
  `setLabel(NS::String::string("F17 chain arguments", NS::UTF8StringEncoding))`, `context_.device()->newArgumentTable(d,
  &error)`, `d->release()`, a `std::runtime_error("F17 chain: argument table creation failed")` when the result is null);
  then, with `s = config_.request.settings`, calls `makePostDofStage(context_, pipelines_, s)`,
  `makePostMotionBlurStage(context_, pipelines_, s)`, `makePostBloomStage(context_, pipelines_, s)`,
  `makePostDisplayOpsStage(context_, pipelines_, s)` into `stages_[0 … 3]` **only for the stages with
  `postStageRequested(s, stage)`**, and `makePostFixtureStage(context_, pipelines_, s)` only when
  `config_.request.fixture != PostFixture::None`. A stage that is not requested stays a null pointer. An exception a factory
  throws (a file that cannot be read: rule R1) is not caught here.
- Destructor: `context_.waitIdle();` then `table_->release();`.
- `prepareFrame(frame)`:
  1. `PostChainReady ready`: `preExposure = pipelines_.isFinal(preExposure_)`; `fixture = fixtureStage_ &&
     fixtureStage_->present(settings)`; `stage[s] = stages_[s] && stages_[s]->present(settings)`.
  2. `plan = planPostChain(config_.request, ready, frame.extent, frame.reconstruction)`; `versions` = `{fixtureStage_ ?
     fixtureStage_->version() : 0, stages_[0 … 3] ? …->version() : 0}`. When `!(plan == plan_)` or `versions !=
     stageVersions_`: `++version_`, store both.
  3. When `plan_.active`: `blocks = fillPostChainBlocks(config_.request, frame.extent, frame.facts)`; for each of the five
     blocks, in the order of `PostFrameBlocks`, `const UploadRing::Slice s = context_.frameUploads().allocate(sizeof(block));`
     `std::memcpy(s.cpu, &block, sizeof(block));` and the member of `frameBlocks_` = `s.gpu`; then
     `frameBlocks_.temporalParams = frame.temporalParams;`. When the plan is inactive nothing is allocated,
     `frameBlocks_ = {}` and `frameBlocks_.temporalParams = 0;`.
- `addToGraph(graph, reconstructed, depth, motion, exposure)`:
  The `exposure` ref is valid whenever the chain is called: `PostProcessor::addToGraph` imports it unconditionally
  (`exposure_ = g.importTexture("Exposure", {Format::R16Float, 1, 1}, ImportOutput);`) and its `"Exposure"` pass writes it
  every frame, auto-exposure on or off; ticket 07b passes that ref. The host does not test it and has no branch for an
  invalid one: on the pre-exposure path `addPostPreExposurePass` reads it, `RenderGraph::addRead` records the setup error
  `read of an invalid resource handle`, and the engine's compile of that graph throws
  `std::runtime_error("Failed to compile the frame graph")` (`src/app/engine.cpp`); on the fixture path no pass of this file
  reads it (the fixture stage receives it in `io.exposure`; step 3 then replaces `io.exposure` by `fx.unitExposure`).
  1. `const size_t before = graph.passes().size();` every `slots_` entry, `preExposed_` and `unitExposure_` become invalid.
     When `!plan_.active`: `passCount_ = 0`, return `{}`.
  2. Fill one `PostStageIO io`: `depth`, `motion`, `exposure` as given; the four sizes from the plan (`colorWidth`,
     `colorHeight`, `guideWidth`, `guideHeight`); `blocks = &frameBlocks_`; `settings = &config_.request.settings`; `fixture =
     config_.request.fixture`, `fused = plan_.fused`, `corrupt = config_.corrupt`, `debugView = config_.debugView`,
     `debugViewLevel = config_.debugViewLevel`.
  3. Chain input. When `plan_.fixturePass`: `PostFixtureOutputs fx; io.color = reconstructed; io.fixtureOut = &fx; color =
     fixtureStage_->addToGraph(graph, io); io.fixtureOut = nullptr;` — when `color` or one of the three refs of `fx` is
     invalid, throw `std::logic_error("F17 chain: the fixture stage returned an invalid texture")`; then `io.depth = fx.depth;
     io.motion = fx.motion; io.exposure = fx.unitExposure; unitExposure_ = fx.unitExposure;`. Otherwise
     (`plan_.preExposurePass`): `refs = addPostPreExposurePass(graph, plan_, reconstructed, exposure, [this, reconstructed,
     exposure](rg::PassContext &ctx) { encodePreExposure(ctx, reconstructed, exposure); });` `preExposed_ = refs.color;
     unitExposure_ = refs.unitExposure; color = refs.color;`.
  4. `slots_[0] = color`. For `k` = 0 … `plan_.stageCount − 1`: `io.color = color; color =
     stages_[plan_.stages[k]]->addToGraph(graph, io);` an invalid result throws `std::logic_error("F17 chain: a stage returned
     an invalid texture")`; `slots_[k + 1] = color`.
  5. Debug view on screen: when `config_.debugViewOnScreen`, with `owner = postDebugViewStage(config_.debugView)`: when
     `owner < POST_STAGE_COUNT && stagePresent(owner)`, `view = stages_[owner]->captureSource(kPostDebugViewQuery)`; an
     invalid `view` throws `std::logic_error("F17 chain: the stage that owns the debug view added no view pass")`; otherwise
     `color = view` (only the returned colour changes: `slots_` keep the chain colours, so the captures 21–24 and 28 are
     unaffected). When the owner is not present in this frame the chain colour is returned unchanged.
  6. `passCount_ = u32(graph.passes().size() − before)`; return `{color, unitExposure_}`.
- `encodePreExposure(ctx, source, exposure)` (private), with the calls of the second anchor: the four textures
  `static_cast<MTL::Texture *>(ctx.texture(ref))` for `source`, `exposure`, `preExposed_`, `unitExposure_`;
  `pipelines_.compute(preExposure_)`; when any of the five is null throw `std::runtime_error("F17 chain: pre-exposure has a
  missing texture or pipeline")`; `table_->setAddress(frameBlocks_.chain, 0)`; `table_->setTexture(texture->gpuResourceID(),
  n)` for n = 0 source, 1 exposure, 2 pre-exposed colour, 3 unit exposure; on `static_cast<MTL4::ComputeCommandEncoder
  *>(ctx.encoder())`: `setComputePipelineState(state)`, `setArgumentTable(table_)`, and exactly one
  `dispatchThreadgroups(MTL::Size::Make((plan_.colorWidth + 15) / 16, (plan_.colorHeight + 15) / 16, 1), MTL::Size::Make(16,
  16, 1))`.
- `captureSource(signal)`: invalid when `!plan_.active`; else with `p = postCapturePoint(signal)` (ticket 06): `ChainInput` →
  `slots_[0]`; `AfterStage` → with `slot = postCaptureSlot(plan_, p.stage)`: invalid when `slot == POST_NO_SLOT`, else
  `slots_[slot]`; `StageOwned` → `stages_[p.stage]->captureSource(signal)` when `stagePresent(p.stage)`, else invalid;
  `None` → invalid. An invalid result for a requested signal is an error the caller reports (ticket 07b): a capture never
  reads another point than the one its signal names.
- `stagePresent(stage)`: `stage` occurs in `plan_.stages[0 … stageCount)`.
- No string of this file starts with `Post ` (pass names come from `f17_names.h` through the rules; error texts start with
  `F17 chain:`).

### B. `shaders/post_chain.metal`
The first lines are the ones ticket 05 fixes for every F17 `.metal` file, with this file's two headers in the place it
names (includes first, using-directives after):
```
#include <metal_stdlib>
#include "renderer/post/post_prelude.h"
#include "renderer/post/post_common_math.h"
#include "renderer/post/post_chain_layout.h"
#include "renderer/post/post_chain_math.h"
using namespace metal;
using namespace phosphor;
```
Both chain headers were already compiled as MSL by the probes of the tickets that own them (`f17_04_msl_layout`,
`f17_06_msl_math`; rule R9).
One kernel:

```
kernel void post_pre_exposure(constant GPUPostChainParams &params [[buffer(0)]],
                              texture2d<float, access::read> source [[texture(0)]],
                              texture2d<float, access::read> exposure [[texture(1)]],
                              texture2d<float, access::write> target [[texture(2)]],
                              texture2d<float, access::write> unitExposure [[texture(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.outputWidth || gid.y >= params.outputHeight) return;
    const float e = exposure.read(uint2(0, 0)).x;
    target.write(float4(postChainPreExposed(source.read(gid).rgb, e, params.flags), 1.0f), gid);
    if (gid.x == 0 && gid.y == 0) unitExposure.write(float4(1.0f), uint2(0, 0));
}
```
The value in the exposure texture is the complete multiplier the display pass applies today: kernel `exposure_reduce` of
`shaders/post.metal` writes `state[0] * p.manualExposure` into it, with `state[0]` = 1 when auto-exposure is off (read on
2026-12-13). The kernel holds no arithmetic of its own and no numeric constant other than the `0`, `1.0f` above; the clamp
and the NaN rule of decision D18 are inside `postChainPreExposed` (ticket 06).

Pipeline script: this ticket does not touch `shaders/pipelines.mtl4-json` and runs no harvest. The `pipelines script`
cases of `tests/test_pipeline_script.cpp` check fixed lists of pipeline names, none of them `post_pre_exposure`, so they
stay green; the writer build has no pipeline archive, and nothing requests the pipeline before ticket 07b constructs the
chain. The archive entry for `post_pre_exposure` is the row `chain` of ticket 92b (`tools/f17_pipeline_rows.json`),
added by the targeted update `tools/f17_pipeline_harvest.py add` that the device smoke of ticket 09b starts after the
green smoke at the merge of ticket 07b: a GPU step of the orchestrator, under the GPU lock. Never
`tools/harvest_pipelines.sh`: it replaces the whole script with what one run requested.

### C. Source-sites test (`tests/f17/test_post_chain_sites.cpp`)
Reads files as the other F17 sites tests do (`std::string(PHOSPHOR_SOURCE_DIR) + "/" + relative`) and counts non-overlapping occurrences
of literal strings. Every case first `REQUIRE`s that the file was read (its text is not empty). The test file holds exactly
these three doctest cases; the fourth entry of the JSON `tests`, `SYNTAX 07a: …`, is the `{SYNTAX}` command of steps 3 and
4, and the fifth, `f17_07a_msl_chain`, is a ctest: neither is a doctest case, and `{TESTS} -tc="F17 07a:*"` matches 3 cases.
The counts include comments: no comment of `shaders/post_chain.metal` or `post_f17_chain.cpp` holds a counted literal
(for example `65504`, `clamp(`, `"Post `, `frameBlocks_.temporalParams = `).
1. kernel — in `shaders/post_chain.metal`: `#include "renderer/post/post_chain_math.h"` 1, `kernel void post_pre_exposure(` 1,
   `postChainPreExposed(` 1; `65504` 0, `255` 0, `clamp(` 0, `isnan(` 0.
2. host — in `src/platform/metal/post_f17_chain.cpp`: `addPostPreExposurePass(` 1, `planPostChain(` 1,
   `fillPostChainBlocks(` 1, `"post_pre_exposure"` 1, `dispatchThreadgroups(` 1, `frameUploads().allocate(` at least 1;
   `addPass(` 0, `newTexture(` 0, `newBuffer(` 0, `MTL4::Compiler` 0, `"Post ` 0.
3. wiring — in the same file: for each `<N>` of `Dof`, `MotionBlur`, `Bloom`, `DisplayOps`, `Fixture`:
   `makePost<N>Stage(context_, pipelines_, ` 1; `frameBlocks_.temporalParams = ` 2 (the frame's value and the reset to 0);
   `captureSource(kPostDebugViewQuery)` 1; `f17EffectiveDebugView(` 1.

## Steps
### Step 1 — Sites test (red)
- **Do:** Write `tests/f17/07a.cmake` with the one line `f17_add_doctest(07a test_post_chain_sites.cpp)` (helper of ticket 02;
  ctest `f17_07a_doctest`) and the test of section C.
- **Red:** `{TESTS} -tc="F17 07a:*"` builds and reports `test cases: 3 | 0 passed | 3 failed` (every `REQUIRE` fails: the two
  files do not exist, the text read is empty).
- **Green:** the red run above, recorded before either file exists.
- **Stop if:** the run passes: the test does not read from `PHOSPHOR_SOURCE_DIR`.

### Step 2 — The kernel
- **Do:** Write `shaders/post_chain.metal` as in section B. Add to `tests/f17/07a.cmake` the MSL probe
  `f17_07a_msl_chain` in the form ticket 05 states, with the helper of ticket 02:
  `f17_add_msl(07a chain shaders/post_chain.metal)`.
- **Green:** `{TESTS} -tc="F17 07a: the pre-exposure kernel*"` reports 1 passed; ctest `f17_07a_msl_chain` passes (the
  kernel compiled with `-fsyntax-only -Wall -Werror`: no GPU); the writer build still builds its shader library:
  `tools/f16_build.sh f16-writer --target phosphor_shaders` exits 0 (`phosphor_shaders` is the shader-library target,
  `add_custom_target(phosphor_shaders` in `cmake/App.cmake`, whose glob `shaders/*.metal` picks up the new file;
  `tools/f16_build.sh` passes the extra arguments to `cmake --build --preset f16-writer`).
- **Stop if:** the Metal compiler rejects a call of `postChainPreExposed` or of `postIsNaN` (a header of ticket 05 or 06 does
  not compile as MSL: report the compiler line; do not copy the arithmetic into the kernel).

### Step 3 — Construction, per-frame plan and upload
- **Do:** In `post_f17_chain.cpp` write `configFromOptions`, the constructor, the destructor, `prepareFrame` and
  `stagePresent` as in section A.
- **Green:** `{SYNTAX}` exits 0.
- **Stop if:** `PipelineCache::request` or `UploadRing::allocate` does not accept the arguments quoted in section A (print the
  declaration found in `src/platform/metal/pipeline_cache.h` or `src/platform/metal/upload_ring.h`); or the class of ticket
  07's header lacks a member section A names (report it: this ticket does not edit the header).

### Step 4 — Graph declaration, encoding, capture sources
- **Do:** Write `addToGraph`, `encodePreExposure` and `captureSource` as in section A.
- **Green:** `{SYNTAX}` exits 0; `{TESTS} -tc="F17 07a:*"` reports `test cases: 3 | 3 passed | 0 failed`; the application of
  the writer build links: `tools/f16_build.sh f16-writer --target phosphor` exits 0 (`phosphor` is the application target,
  `add_executable(phosphor` in `cmake/App.cmake`, which also builds `phosphor_shaders` through
  `add_dependencies(phosphor phosphor_shaders phosphor_probe_shaders)`; the five factories are defined once each by the
  stubs of ticket 07 and called once each here).
- **Stop if:** the link reports a missing `makePost…Stage` symbol (a stub file is not built: ticket 02's glob
  `src/platform/metal/post_f17_*.cpp` is missing; report it, do not edit a build file).

## Done when
ctest `f17_07a_doctest` passes (it runs `{TESTS} -tc="F17 07a:*"`: 3 cases, 0 failed); ctest `f17_07a_msl_chain` passes (the
kernel compiled as MSL with warnings as errors); `{SYNTAX}` exits 0; the application of the writer build links and its
shader library builds (`tools/f16_build.sh f16-writer --target phosphor` exits 0; it builds `phosphor_shaders` first).
No pipeline harvest belongs to this ticket (section B, "Pipeline script"). Writer, levels L0 and L1. No device run belongs to this ticket: nothing
constructs `PostChain` before ticket 07b, whose smoke runs are the first execution of this code on the device (D19).

## Out of scope
The interface header and the stubs (ticket 07). Constructing the chain, calling it from `PostProcessor::addToGraph`, binding
the unit exposure in `Display tone map`, the graph key, the capture wiring, the missing-file proof and the report (ticket
07b). The fixture pass (tickets 08a, 08b). Every effect pass and every debug view (the stage tickets).

## Cold-read answer key
- Files touched: the four files of `owns`.
- First red test: `F17 07a: the pre-exposure kernel calls the shared function and types no constant` (the file read is empty,
  the `REQUIRE` fails); the red run reports 3 failed of 3.
- Why a pointer to the block addresses: the graph is declared once per key, the addresses change every frame.
- What the chain returns as colour with `--debug-post-view coc`: the view texture of the depth-of-field stage's
  `Post debug view` pass, when that stage is present; the capture slots keep the chain colours.
- What `captureSource(23)` returns while the motion-blur pipelines are not final: an invalid ref (no slot).
- Command that proves the ticket is written: ctest `f17_07a_doctest` passing with 3 cases, `{SYNTAX}` exiting 0, and
  `tools/f16_build.sh f16-writer --target phosphor` exiting 0 (the application links, the shader library builds).
- What happens with an invalid exposure ref: the host does not test it; the graph records `read of an invalid resource
  handle` and the engine's graph compile throws. It does not occur: `PostProcessor` imports and writes `"Exposure"` every
  frame.
- Does the new kernel need a harvest in this ticket: no; its archive entry is row `chain` of ticket 92b, updated by the
  orchestrator's device smoke at the merge of ticket 07b.
- Stops: MSL rejection of a shared header; API signature differs; a member missing from ticket 07's header; a stub file not
  built.
