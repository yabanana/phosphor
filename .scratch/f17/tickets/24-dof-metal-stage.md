```json plan-ticket
{
 "id": "24",
 "title": "Depth-of-field stage on Metal: post_dof.metal (seven kernels over the shared maths) and the stage object that replaces the stub",
 "epic": "F17.2",
 "kind": "integration",
 "roadmap": [
  "F17.2"
 ],
 "blocked_by": [
  {
   "id": "02",
   "why": "tests/f17/24.cmake registers the ctest f17_24_doctest through the helper f17_add_doctest, and the Metal source is built through the post_f17_*.cpp glob, both added by ticket 02"
  },
  {
   "id": "23",
   "why": "addDofPasses, DofPlan, dofPlan, dofParams and dofCorruptFromName are what the stage object calls; the pass and transient set is fixed there"
  },
  {
   "id": "22",
   "why": "the shader includes dof_math.h: every kernel body is one call of its functions, and the stage uploads GPUDofParams and the GPUDofSample table defined there"
  },
  {
   "id": "25",
   "why": "the circle-of-confusion kernel reads depth only through dofDepthTexelCoord of dof_depth_lookup.h"
  },
  {
   "id": "07",
   "why": "it declares PostStage, PostStageIO, PostFrameBlocks and the factory makePostDofStage, and creates the stub file this ticket replaces"
  },
  {
   "id": "04",
   "why": "the kernels bind GPUPostChainParams (sizes, render-to-output scale, near plane, jitterX, jitterY of rule R1) and GPULensParams of post_chain_layout.h"
  },
  {
   "id": "06",
   "why": "fillPostChainBlocks writes the frame jitter and the circle-of-confusion scale for the output height into the two blocks the kernels read"
  },
  {
   "id": "07b",
   "why": "the smoke gates start the application: the chain must be inserted into the frame and capture signals 22 and 25 wired to captureSource"
  },
  {
   "id": "08b",
   "why": "smoke gates DOF-S1 and DOF-S3 run on --post-fixture focus-chart, whose pass that ticket adds"
  },
  {
   "id": "03a",
   "why": "the options, the capture-signal names, the refusals the smoke controls rely on and the closed list that holds dof-depth-jitter are parsed there"
  },
  {
   "id": "09b",
   "why": "tools/f17_smoke.py runs the gates DOF-S1, DOF-S2 and DOF-S3 at the merge of this ticket"
  },
  {
   "id": "09c",
   "why": "the launch-argument checker {ARGS} with which the writer parses every argv and control_argv of this ticket before the merge"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [
  "D01",
  "D02",
  "D07",
  "D13",
  "D18"
 ],
 "lane": "dof",
 "owns": [
  "shaders/post_dof.metal",
  "src/platform/metal/post_f17_dof.cpp",
  "tests/f17/test_post_dof_source.cpp",
  "tests/f17/24.cmake"
 ],
 "shares": [
  "src/platform/metal/post_f17_dof.cpp"
 ],
 "anchors": [
  {
   "file": "src/platform/metal/opaque_pyramid.cpp",
   "find": "pipe::PipelineDesc kernelDesc(const char* function) {",
   "why": "how a compute pipeline is described and requested through PipelineCache"
  },
  {
   "file": "src/platform/metal/opaque_pyramid.cpp",
   "find": "bool OpaquePyramid::pipelinesFinal() const {",
   "why": "the presence rule: a stage whose pipelines are not final adds no pass"
  },
  {
   "file": "src/platform/metal/opaque_pyramid.cpp",
   "find": "void OpaquePyramid::encode(rg::PassContext& ctx, rg::TextureRef source) {",
   "why": "the encoding of a mip loop in one compute encoder: one barrier and one parameter address per level"
  },
  {
   "file": "src/platform/metal/opaque_pyramid.cpp",
   "find": "MTL4::ArgumentTableDescriptor* d = MTL4::ArgumentTableDescriptor::alloc()->init();",
   "why": "how an argument table is created once and released after waitIdle"
  },
  {
   "file": "shaders/opaque_pyramid.metal",
   "find": "kernel void opaque_pyramid_reduce(",
   "why": "a kernel that reads one mip level of a texture and writes the next level of the same texture"
  },
  {
   "file": "tests/test_cull_classes.cpp",
   "find": "std::string repoText(const char* relative) {",
   "why": "how a doctest reads a source file of the repository"
  }
 ],
 "tests": [
  {
   "id": "F17 24: the shader module calls the shared kernels and samples with a zero border",
   "level": "L1",
   "mutant": "declare the layer sampler with address::clamp_to_edge: the case fails on the forbidden text clamp_to_edge"
  }
 ],
 "gates": [
  {
   "id": "DOF-S1",
   "level": "L2",
   "metric": "smoke run of the five depth-of-field passes on the focus chart with a linear capture of post-dof, judged by tools/f17_smoke.py: exit marker, API-validation log against the allowlist, pipeline failures",
   "threshold": "EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv without --dof on: ticket 03a refuses capture signal post-dof when the stage is absent; the log names --dof and the run ends with EXIT 1",
   "argv": [
    "{APP}",
    "--scene",
    "procedural",
    "--bench",
    "2",
    "--render-path",
    "visibility",
    "--geometry-path",
    "mesh",
    "--rt",
    "off",
    "--shadows",
    "off",
    "--lighting",
    "legacy",
    "--gi",
    "off",
    "--reflections",
    "off",
    "--ao",
    "off",
    "--lighting-denoise",
    "off",
    "--post",
    "--upscaler",
    "native",
    "--resolution",
    "1280x720",
    "--frames",
    "4",
    "--warmup",
    "0",
    "--fixed-timestep",
    "--no-ui",
    "--no-vsync",
    "--offscreen",
    "--pipeline-sync",
    "--post-fixture",
    "focus-chart",
    "--dof",
    "on",
    "--fov-y",
    "20",
    "--lens-f-number",
    "1.4",
    "--lens-focus-distance",
    "3",
    "--capture-linear",
    "{OUT}/chart.pfm",
    "--capture-linear-signal",
    "post-dof"
   ],
   "expect_exit": 0,
   "control_argv": [
    "{APP}",
    "--scene",
    "procedural",
    "--bench",
    "2",
    "--render-path",
    "visibility",
    "--geometry-path",
    "mesh",
    "--rt",
    "off",
    "--shadows",
    "off",
    "--lighting",
    "legacy",
    "--gi",
    "off",
    "--reflections",
    "off",
    "--ao",
    "off",
    "--lighting-denoise",
    "off",
    "--post",
    "--upscaler",
    "native",
    "--resolution",
    "1280x720",
    "--frames",
    "4",
    "--warmup",
    "0",
    "--fixed-timestep",
    "--no-ui",
    "--no-vsync",
    "--offscreen",
    "--pipeline-sync",
    "--post-fixture",
    "focus-chart",
    "--fov-y",
    "20",
    "--lens-f-number",
    "1.4",
    "--lens-focus-distance",
    "3",
    "--capture-linear",
    "{OUT}/chart.pfm",
    "--capture-linear-signal",
    "post-dof"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "--dof",
   "timeout": 600
  },
  {
   "id": "DOF-S2",
   "level": "L2",
   "metric": "smoke run of the stage behind the temporal scaler at render scale 0.75 with the corruption dof-depth-jitter selected and a linear capture of post-coc (the pass Post debug view with the view coc; the picture is unchanged), judged by tools/f17_smoke.py",
   "threshold": "EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with the misspelt corruption name dof-depth-jiter: the closed list of ticket 03a (rule R3) refuses it; the log names dof-depth-jiter and the run ends with EXIT 1 (a parser that accepted unknown names would make every corruption control of this lane silently select nothing)",
   "argv": [
    "{APP}",
    "--scene",
    "procedural",
    "--bench",
    "2",
    "--render-path",
    "visibility",
    "--geometry-path",
    "mesh",
    "--rt",
    "off",
    "--shadows",
    "off",
    "--lighting",
    "legacy",
    "--gi",
    "off",
    "--reflections",
    "off",
    "--ao",
    "off",
    "--lighting-denoise",
    "off",
    "--post",
    "--upscaler",
    "temporal",
    "--render-scale",
    "0.75",
    "--resolution",
    "1280x720",
    "--frames",
    "8",
    "--warmup",
    "0",
    "--fixed-timestep",
    "--no-ui",
    "--no-vsync",
    "--offscreen",
    "--pipeline-sync",
    "--dof",
    "on",
    "--fov-y",
    "20",
    "--lens-f-number",
    "1.4",
    "--lens-focus-distance",
    "3",
    "--debug-post-corrupt",
    "dof-depth-jitter",
    "--capture-linear",
    "{OUT}/coc.pfm",
    "--capture-linear-signal",
    "post-coc"
   ],
   "expect_exit": 0,
   "control_argv": [
    "{APP}",
    "--scene",
    "procedural",
    "--bench",
    "2",
    "--render-path",
    "visibility",
    "--geometry-path",
    "mesh",
    "--rt",
    "off",
    "--shadows",
    "off",
    "--lighting",
    "legacy",
    "--gi",
    "off",
    "--reflections",
    "off",
    "--ao",
    "off",
    "--lighting-denoise",
    "off",
    "--post",
    "--upscaler",
    "temporal",
    "--render-scale",
    "0.75",
    "--resolution",
    "1280x720",
    "--frames",
    "8",
    "--warmup",
    "0",
    "--fixed-timestep",
    "--no-ui",
    "--no-vsync",
    "--offscreen",
    "--pipeline-sync",
    "--dof",
    "on",
    "--fov-y",
    "20",
    "--lens-f-number",
    "1.4",
    "--lens-focus-distance",
    "3",
    "--debug-post-corrupt",
    "dof-depth-jiter",
    "--capture-linear",
    "{OUT}/coc.pfm",
    "--capture-linear-signal",
    "post-coc"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "dof-depth-jiter",
   "timeout": 600
  },
  {
   "id": "DOF-S3",
   "level": "L2",
   "metric": "smoke run with --debug-post-view dof-near on the focus chart (the stage adds the pass Post debug view and the chain host of ticket 07a puts its texture on screen; Post DoF composite is then unread), judged by tools/f17_smoke.py",
   "threshold": "EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv without --dof on: ticket 03a refuses a depth-of-field debug view when the stage is absent; the log names --debug-post-view and the run ends with EXIT 1",
   "argv": [
    "{APP}",
    "--scene",
    "procedural",
    "--bench",
    "2",
    "--render-path",
    "visibility",
    "--geometry-path",
    "mesh",
    "--rt",
    "off",
    "--shadows",
    "off",
    "--lighting",
    "legacy",
    "--gi",
    "off",
    "--reflections",
    "off",
    "--ao",
    "off",
    "--lighting-denoise",
    "off",
    "--post",
    "--upscaler",
    "native",
    "--resolution",
    "1280x720",
    "--frames",
    "4",
    "--warmup",
    "0",
    "--fixed-timestep",
    "--no-ui",
    "--no-vsync",
    "--offscreen",
    "--pipeline-sync",
    "--post-fixture",
    "focus-chart",
    "--dof",
    "on",
    "--fov-y",
    "20",
    "--lens-f-number",
    "1.4",
    "--lens-focus-distance",
    "3",
    "--debug-post-view",
    "dof-near"
   ],
   "expect_exit": 0,
   "control_argv": [
    "{APP}",
    "--scene",
    "procedural",
    "--bench",
    "2",
    "--render-path",
    "visibility",
    "--geometry-path",
    "mesh",
    "--rt",
    "off",
    "--shadows",
    "off",
    "--lighting",
    "legacy",
    "--gi",
    "off",
    "--reflections",
    "off",
    "--ao",
    "off",
    "--lighting-denoise",
    "off",
    "--post",
    "--upscaler",
    "native",
    "--resolution",
    "1280x720",
    "--frames",
    "4",
    "--warmup",
    "0",
    "--fixed-timestep",
    "--no-ui",
    "--no-vsync",
    "--offscreen",
    "--pipeline-sync",
    "--post-fixture",
    "focus-chart",
    "--fov-y",
    "20",
    "--lens-f-number",
    "1.4",
    "--lens-focus-distance",
    "3",
    "--debug-post-view",
    "dof-near"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "--debug-post-view",
   "timeout": 600
  }
 ],
 "state": "reviewed"
}
```

## Objective
With `--dof on` the frame contains the five depth-of-field passes executing the shared kernels of tickets 22 and 25, plus
the pass `Post debug view` when a debug view or capture signal 25 asks for it, and the stage offers capture signals 22 and
25; with `--dof off` the stage adds nothing.

## Contracts
- Decisions implemented: D01 (first stage of the chain, output resolution, depth at render resolution, the de-jittered
  lookup of ticket 25 as the baseline). D01 as amended on 2026-12-17: [R125] slide 14 runs depth of field before
  temporal AA in UE4 "for exactly 1:1 matching scene color and depth" (`research/depth-of-field.md`, keys D26 and D28);
  F17 keeps the position after reconstruction for its own reason — the denoised scaler consumes noisy radiance and sharp
  guides, so nothing may blur its input, and one position serves the three reconstructions — and the 1:1 matching is
  what the de-jittered lookup of ticket 25 restores. D02 as amended on 2026-12-17: depth of field stays the first stage,
  before motion blur, as [R134] orders them; [R124] p. 8 reports slightly better results the other way round (key D29),
  which is a question for the grilling (ticket P04), not a change. D07 as amended (the prefilter writes a mip chain; the gather reads the level of its
  sample spacing), D13 (the shader holds accessors and the seven `kernel` entry points only; all arithmetic is in
  `dof_math.h` and `dof_depth_lookup.h`), D18.
- Engine rules that bind this ticket: every pipeline through `PipelineCache::request` (first anchor), resolved while
  encoding; no GPU buffer or texture created here (transients come from the graph, per-frame data from
  `context.frameUploads()`); no pass or barrier outside the graph except the dispatch-to-dispatch barriers inside the
  prefilter encoder (third anchor); every loop bounded (they are, in ticket 22).
- The stub file `src/platform/metal/post_f17_dof.cpp` of ticket 07 is replaced whole. The factory has the signature of
  rule R1: `std::unique_ptr<PostStage> makePostDofStage(MetalContext &, PipelineCache &, const PostSettings &)`. This
  stage loads no file, so it does not use the third argument.

### A. `shaders/post_dof.metal`
Starts with the first lines of ticket 05 (includes first, then `using namespace metal;` and `using namespace phosphor;`).
Includes `<metal_stdlib>`, `renderer/gpu_types.h`, `renderer/post/post_chain_layout.h` (ticket 04),
`renderer/post/dof_math.h`, `renderer/post/dof_depth_lookup.h`. Two samplers, both `coord::normalized`,
`address::clamp_to_zero`: `kDofTrilinear` (`filter::linear`, `mip_filter::linear`) and `kDofBilinear` (`filter::linear`).
Why normalised coordinates: the SDK header `Metal/MTLSampler.h` states that non-normalised coordinates "should only be used
with 1D and 2D textures with the ClampToEdge wrap mode, otherwise the results of sampling are undefined"; a pixel-coordinate
sampler with a zero border is therefore never written here. Why reading `.xy` of the radii texture is enough: the same
header states that `ClampToZero` returns (0, 0, 0, 1) for a format without alpha (the RG16Float radii) and (0, 0, 0, 0)
with alpha (the RGBA16Float layers and blurs); no kernel reads `.w` of the radii texture.

Accessor structs (ticket 22, section D; the form the probe `tests/f17/msl/22_dof_math.metal` of ticket 22 already compiled):
`MetalDofScene` (input and radius textures, `read`), `MetalDofLayers` (three `texture2d<float, access::sample>`, the
reciprocal of the padded size, `const device GPUDofSample *`; `farLayer(x, y, lod)` =
`tex.sample(kDofTrilinear, float2(x, y) * invPadded, level(lod))`), `MetalDofLevel` (`read(uint2, level)`),
`MetalDofTiles` (`read`, 0 outside the grid), `MetalDofBlur` (`sample(kDofBilinear, float2(x, y) * invHalf, level(0))`).

Bindings common to every kernel: buffer 0 `GPUPostChainParams` (`chain`), buffer 1 `GPULensParams` (`lens`), buffer 2
`GPUDofParams` (`dof`).

| Kernel | Grid (threads) | Body | Textures |
|---|---|---|---|
| `post_dof_coc` | output size | `tx = dofDepthTexelCoord(gid.x, chain.renderToOutputX, chain.jitterX, chain.renderWidth, dof.corrupt)`, `ty = dofDepthTexelCoord(gid.y, chain.renderToOutputY, chain.jitterY, chain.renderHeight, dof.corrupt)`; `d` = depth at `(tx, ty)`; write `dofCocRadius(d, lens.cocScalePx, lens.focusDistance, chain.nearPlane, lens.maxCocRadiusPx, dof.corrupt)` | 0 depth, 1 radius (write) |
| `post_dof_prefilter` | padded size | `dofPrefilter(scene, gid.x, gid.y, chain.outputWidth, chain.outputHeight, dof.corrupt)` into level 0 of the three layers | 0 input, 1 radius, 2–4 layers (write) |
| `post_dof_reduce` | padded size >> `dof.level` | `dofReduce` of level `dof.level − 1` of each layer into level `dof.level` | 0–2 layers (read), 3–5 the same layers (write) |
| `post_dof_near_tiles` | tilesX × tilesY | `dofTileMax(scene, gid.x, gid.y, chain.outputWidth, chain.outputHeight)` | 0 radius, 1 tiles (write) |
| `post_dof_gather` | half size | `dofGatherFar(layers, gid.x, gid.y, dof.rings, dof.corrupt)` → far blur; `dofGatherNear(layers, gid.x, gid.y, dofNearRadius(tiles, gid.x, gid.y, dof.tileReach), dof.rings, dof.corrupt)` → near blur; buffer 3 = the sample table | 0–2 layers, 3 tiles, 4–5 blurs (write) |
| `post_dof_composite` | output size | `dofComposite(blur, input.read(gid).xyz, radius.read(gid).x, gid.x, gid.y, dof.corrupt)`, alpha 1 | 0 input, 1 radius, 2 far blur, 3 near blur, 4 output (write) |
| `post_dof_view` | output size | `dofView(blur, radius.read(gid).x, lens.maxCocRadiusPx, gid.x, gid.y, dof.viewMode)` | 0 radius, 1 far blur, 2 near blur, 3 view (write) |

Every kernel returns at once for a thread outside its grid. Depth is read as `texture2d<float, access::read>` with
`.read(pixel).x` (contract of ticket 07: never `depth2d`, never through a sampler; the texture may be larger than the render
size, which is why the lookup clamps to the render size). `cocScalePx` in `GPULensParams` is the value **for the output
height** (ticket 06 fills it with `lensCocScalePx(lens, fovY, outputHeight)`): every radius of this stage is in output
pixels. The jitter is `chain.jitterX`, `chain.jitterY` (rule R1, open item F1): render pixels, +right and +down, 0 when the
frame has none. `GPUDofParams` has no jitter field (rule R2).

### B. Stage object (`src/platform/metal/post_f17_dof.cpp`)
The file replaces the stub of ticket 07 completely. What ticket 07 asks of a replacing ticket (its section C, "What a
replacing ticket keeps and reruns"; conventions rules R8 and R9):
- the first line of the stub, the comment that holds `stub stage, never present`, is removed (that text switches off the
  stub-only checks of ticket 07's sites test for this file);
- the factory is defined exactly once, outside the unnamed namespace, on this line:
  `std::unique_ptr<PostStage> makePostDofStage(MetalContext &context, PipelineCache &pipelines, const PostSettings &settings) {`
  and returns `std::make_unique<PostDofStage>(context, pipelines, settings)`. The return type and the three parameter
  types are those of the declaration in `post_f17_chain.h`; the names are free. The text
  `std::unique_ptr<PostStage> makePostDofStage(MetalContext &` must occur exactly once in the file (the one check of
  ticket 07's sites test that stays on for a replaced file): no forward declaration of the factory in this file, and no
  comment that repeats that text;
- `tests/f17/test_post_stage_stub_sites.cpp` (ticket 07) is not edited; after the replacement `{TESTS} -tc="F17 07:*"` still reports
  `2 passed` (ctest `f17_07_doctest`), and its line ending in `MESSAGE: stub files: <n>` shows `n` one smaller than
  before this ticket (ticket 07 prints the count with doctest `MESSAGE`, which a passing run shows without `-s`; the
  line reads `<path>/tests/f17/test_post_stage_stub_sites.cpp:<line>: MESSAGE: stub files: <n>`).

`class PostDofStage final : public PostStage` in an unnamed namespace:
- Constructor: requests the seven pipelines (first anchor) and creates one argument table per kernel (fourth anchor).
  Destructor: `context.waitIdle()`, then releases the tables.
- `present(settings)`: `settings.dof.enabled` and the seven pipelines are final (second anchor).
- `addToGraph(graph, io)`: `plan_ = dofPlan(io.settings->dof, io.outputWidth, io.outputHeight, io.renderWidth,
  io.renderHeight, kDofDefaultRings, io.debugView)`; `graph_ = addDofPasses(graph, plan_, io.color,
  io.depth, callback)`; returns `graph_.output`, which is always the composite. The stage keeps `io.blocks`, `io.settings` and `io.corrupt` (ticket 07:
  they live as long as the chain) and reads `io.blocks->chain` and `io.blocks->lens` only inside the callback.
- **Which view (rule 10 of ticket 07).** `io.debugView` is the effective view of ticket 03a (`f17EffectiveDebugView`):
  the view of `--debug-post-view`, or `Coc` when only capture signal 25 asks for it (ticket 03a refuses signal 25
  together with another view). The stage adds `Post debug view` for `Coc`, `DofNear` and `DofFar` and ignores every other
  view. The view pass never changes the stage output: when `--debug-post-view` asks for it, the chain host of ticket 07a
  reads `captureSource(kPostDebugViewQuery)` and returns that texture as the chain colour. The value is fixed for a run.
- `version()`: 1 when the seven pipelines are final, else 0 — the form tickets 13 and 34 use. It must not depend on
  `plan_`: ticket 07a reads every stage's `version()` before the graph key is formed and calls `addToGraph` only when the
  key changed, so a value computed from state that `addToGraph` sets would change between frame 0 and frame 1 and build
  the graph twice at the start of every run. Nothing else needs to reach the key through the stage: the sizes are part
  of the chain plan (`PostChainPlan`, ticket 06), the view and the corruption are fixed for a run (they are part of the
  chain's configuration), and the corruption changes no resource. This is the rule of ticket 07, contract 10 (a change
  of presence reaches the key through `PostChainPlan`, which bumps the chain version in ticket 07a, section A, `prepareFrame` item 2 (written in its step 3): `++version_`
  when the plan or a stage version changes; a stage's `version()` does not depend on state that `addToGraph` sets). Here
  the view pass exists exactly in the frames where the stage is present; the view itself is fixed for the run.
- `captureSource(signal)`: 22 → `graph_.composite`; 25 → `graph_.view` when `plan_.viewMode == DOF_VIEW_COC`, otherwise an
  invalid ref; `kPostDebugViewQuery` (ticket 07) → `graph_.view` (invalid when no view pass was added); any other signal
  → an invalid ref. Both textures are output-sized RGBA16Float (rule R3). Signal 25 holds the view `coc` in the encoding
  of ticket 22: the signed radius in output pixels is `(red − green) · lens.maxCocRadiusPx`.
- Callback, per `DofPassKind`: on `Coc` (the first pass of the stage in every frame) one slice of
  `context.frameUploads()` of `plan_.mipLevels * 256 + plan_.sampleCount * 16` bytes is filled: the block
  `dofParams(plan_, level, corrupt)` of level `l` at byte offset `l * 256` for l = 0 … mipLevels − 1 (the stride of the
  third anchor's file, `kParamStride = 256`), then, at offset `mipLevels * 256`, the table written by
  `dofBuildSampleTable(…, plan_.rings, io.settings->lens.bladeCount, io.settings->lens.bladeRotation)`;
  `corrupt = dofCorruptFromName(io.corrupt)`. Size for the default plan, by `python3 -c "print(4*256 + 49*16)"` → `1808`.
  An allocation of the frame-upload ring inside an execute callback is the existing practice of
  `src/platform/metal/known_cost_pass.cpp` (`context_.frameUploads().allocate(sizeof(u32))` in its callback).
  `Prefilter`: level 0 with `post_dof_prefilter`, then for each further level one
  `barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageDispatch, MTL4::VisibilityOptionDevice)`, the parameter address
  of that level and one dispatch of `post_dof_reduce` (third anchor). The other kinds, `View` included: one dispatch each,
  with the level-0 block. Threadgroups of `kDofGroup × kDofGroup`.
- The stage writes nothing into the report (no stage has a report sink; the pass names reach the report through the graph).

### C. L2 smoke (gates DOF-S1, DOF-S2, DOF-S3 of the JSON block)
The orchestrator runs them after the merge with `{PY} tools/f17_smoke.py run --ticket 24 --wait-lock` (ticket 09b, decision D19: API
validation, exit marker, log against the allowlist, pipeline failures; one GPU process at a time). What each proves:
- DOF-S1: the seven pipelines build, the five passes encode on the focus chart, the prefilter writes three mip chains in one
  encoder and the gather samples them with a zero border without a validation message, and capture signal 22 has a source.
- DOF-S2: the stage runs behind the temporal scaler (render size below output size, non-zero jitter in the chain block),
  `Post debug view` runs with the view `coc` without replacing the picture, capture signal 25 has an output-sized
  RGBA16Float source, and the corruption name `dof-depth-jitter` is accepted by the closed list.
- DOF-S3: the host shows a debug view of the stage (`captureSource(kPostDebugViewQuery)` is valid), and
  `Post DoF composite`, which nothing reads then because depth of field is the last stage of this run, is removed by the
  graph compiler without an empty encoder.
The other two debug views (`coc`, `dof-far`) are values of the same parameter of the same kernel: no further pipeline, no
further smoke. The smoke judges no image: the values are judged by the gates of ticket 29.

## Steps
### Step 1 — Source test first
- **Do:** Write `tests/f17/24.cmake` with the line `f17_add_doctest(24 test_post_dof_source.cpp)` (ctest
  `f17_24_doctest`) and `tests/f17/test_post_dof_source.cpp`: one case that reads `shaders/post_dof.metal` (sixth anchor)
  and requires the text of each of the seven kernel names of the table, each of `dofCocRadius(`, `dofDepthTexelCoord(`,
  `dofPrefilter(`, `dofReduce(`, `dofTileMax(`, `dofNearRadius(`, `dofGatherFar(`, `dofGatherNear(`, `dofComposite(`,
  `dofView(`, the texts `chain.jitterX`, `chain.jitterY`, `address::clamp_to_zero` and `coord::normalized`, and the absence
  of `clamp_to_edge`, `coord::pixel`, `sqrt(`, `sin(`, `cos(` and `pow(` (arithmetic belongs to the headers).
- **Red:** the writer build succeeds and `{TESTS} -tc="F17 24:*"` reports `test cases: 1 | 0 passed | 1 failed`: the text of
  `shaders/post_dof.metal` is empty because the file does not exist yet, and the first required kernel name is not found.
- **Green:** after step 2, `{TESTS} -tc="F17 24:*"` reports `test cases: 1 | 1 passed | 0 failed`.
- **Stop if:** the helper of the sixth anchor is not reachable from a file under `tests/f17` (copy its lines into the
  test; do not edit the anchor's file); or the helper aborts the whole test binary on a missing file instead of failing
  the case (then read the file with `std::ifstream` in the test and fail by `REQUIRE(!text.empty())`).

### Step 2 — The shader module
- **Do:** Write `shaders/post_dof.metal` as section A.
- **Green:** the source case passes, and the writer build succeeds: on macOS every build compiles every
  `shaders/*.metal` (`cmake/App.cmake`, the shader glob; conventions rule R9), so this module is compiled by the Metal
  compiler here, with its seven kernels over the real textures. The two shared headers were already compiled as MSL by
  the ctests `f17_22_msl_math` and `f17_25_msl_math` of their own tickets. What the writer has not done is RUN a kernel:
  that is the L2 smoke (say "MSL compiled, not executed" in the hand-off).
- **Stop if:** a kernel needs arithmetic that is not in `dof_math.h` (the header is missing a function: report it, do not
  write it in the shader); or `GPUPostChainParams` as merged has no `jitterX`, `jitterY` (rule R1 was not applied by ticket
  04: report it; do not add a jitter field to `GPUDofParams`).

### Step 3 — The stage object
- **Do:** Replace the stub with `PostDofStage` as section B.
- **Green:** `{SYNTAX}` passes; `{TESTS} -tc="F17 07:*"` reports `2 passed` and its line ending in
  `MESSAGE: stub files: <n>` shows `n` one smaller than before this step (ctest `f17_07_doctest`: the factory line of
  section B is found once and the stub comment is gone); the whole
  `{TESTS}` reports 0 failed; `rg -c "stub stage, never present" src/platform/metal/post_f17_dof.cpp` prints nothing.
- **Stop if:** `PostStageIO` of ticket 07 as merged lacks one of `color`, `depth`, the four sizes, `blocks`, `settings`,
  `corrupt`, `debugView` (name it); or `kPostDebugViewQuery` is not declared there; or the factory declared by ticket 07
  does not take `const PostSettings &` (rule R1 was not applied: report the declaration); or the case
  `F17 07: each stub file defines its own factory once and is never present` fails on `post_f17_dof.cpp` although the
  factory line is the one of section B (the sites test of ticket 07 as merged still pins unnamed parameters or the
  direct include: quote its failing check; do not edit that test and do not unname the parameters).

### Step 4 — Smoke on the device (orchestrator)
- **Do:** Before the merge parse the six argv lists with `{ARGS}` (method rule M3): the three `argv` lists are accepted
  and the three `control_argv` lists are refused with a message that contains the gate's `control_expect_regex` — the
  refusals are parse errors, so this proves them without a device. After the merge of this ticket run
  `{PY} tools/f17_smoke.py run --ticket 24 --wait-lock`: it runs the three gate commands DOF-S1, DOF-S2, DOF-S3, one
  process at a time. The smoke of ticket 09b runs the gate command only; the three `control_argv` runs on the device
  belong to the manifest row of each gate (ticket 00b) and are not part of this step.
- **Green:** the three runs print `EXIT 0` with no log line outside the allowlist and 0 pipeline failures.
- **Stop if:** a pipeline is refused by Metal (quote the compiler message); the validation layer reports a texture read
  outside its mip range in `post_dof_reduce`, or a read and a write of one texture in one dispatch (the run-time half of
  open item F9: quote the message); `GPU allocations` is above 0; or DOF-S2 ends with a message that capture signal 25 has
  no source (the stage was absent in the capture frame: its pipelines were not final at frame 0 under `--pipeline-sync`).

## Done when
ctest `f17_24_doctest` passes (`{TESTS} -tc="F17 24:*"` → `1 passed`, `0 failed`), ctest `f17_07_doctest` still passes
on the replaced file (`{TESTS} -tc="F17 07:*"` → `2 passed`; conventions rule R9), `{SYNTAX}` → exit 0 and the writer
build compiles `shaders/post_dof.metal` (writer, L0 and L1). Gates DOF-S1, DOF-S2 and DOF-S3 are green at the merge
(orchestrator, L2, `tools/f17_smoke.py`); their controls are refused by `{ARGS}` (writer) and run on the device with
the manifest rows of ticket 00b. The image quality is not judged here.

## Out of scope
The archive entries of the seven pipelines and the pipeline inventory (ticket 92). The metrics and the device gates (tickets
27, 29 and 29b). The fixtures and scenes (tickets 08a, 08c, 26, 28). A history of the radius (limit A2 of ticket 25, decision D01
as amended). Zeroing the jitter in a fixture frame (ticket 06, conventions rule R8).

## Cold-read answer key
- Files touched: the four files of `owns`; `post_f17_dof.cpp` existed as a stub of ticket 07.
- First red test: `F17 24: the shader module calls the shared kernels and samples with a zero border`; the build succeeds
  and the case fails because the shader file is still missing. Red count: 1 failed.
- Where the arithmetic lives: `dof_math.h` and `dof_depth_lookup.h`; the shader has accessors and entry points only.
- Where the jitter comes from: `chain.jitterX`, `chain.jitterY` of `GPUPostChainParams` (rule R1); never `GPUDofParams`.
- Which pass uploads the per-frame parameters: the callback of `Post CoC`, one slice of the frame uploads (1808 bytes for
  the default plan).
- What capture signal 25 reads: the view texture of `Post debug view` with the view `coc` (signed radius =
  (red − green) · maximum radius), never the R16Float radius texture.
- Commands: `{TESTS} -tc="F17 24:*"`, `{TESTS} -tc="F17 07:*"`, `{SYNTAX}`, `{ARGS}`, the writer build, then
  `tools/f17_smoke.py run --ticket 24 --wait-lock` by the orchestrator.
- Stops: arithmetic missing from the header; no jitter in the chain block; a member missing from `PostStageIO`; the
  factory without the settings argument; the sites test of ticket 07 failing on the replaced file; Metal refusing a pipeline; a validation message; allocations above 0.
