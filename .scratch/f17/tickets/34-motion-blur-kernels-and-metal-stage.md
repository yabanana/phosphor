```json plan-ticket
{
 "id": "34",
 "title": "Motion blur on the GPU: five kernels, the stage that replaces the stub, the debug-view pass as capture source and the smoke runs",
 "epic": "F17.3",
 "kind": "integration",
 "roadmap": [
  "F17.3"
 ],
 "blocked_by": [
  {
   "id": "33",
   "why": "motionBlurPlan, motionBlurViewMode, motionBlurFrameBlock and addMotionBlurPasses are what the stage calls; this ticket adds only the GPU objects"
  },
  {
   "id": "07",
   "why": "it declares PostStage, PostStageIO (with blocks->temporalParams, rule R1) and makePostMotionBlurStage(MetalContext &, PipelineCache &, const PostSettings &) and creates the stub file src/platform/metal/post_f17_motion_blur.cpp that this ticket replaces"
  },
  {
   "id": "32",
   "why": "the shader includes motion_blur_math.h and calls its functions; the kernels add no formula"
  },
  {
   "id": "03a",
   "why": "the options, the effective debug view (f17EffectiveDebugView: signal 26 is the view blur-vector, 27 blur-tiles), the refusal rows 25 and 29 that the smoke controls rely on and the capture signal names are frozen there"
  },
  {
   "id": "09b",
   "why": "tools/f17_smoke.py runs and judges the four L2 smoke gates and regenerates the pipeline script after them"
  },
  {
   "id": "02",
   "why": "tests/f17/34.cmake calls the helper f17_add_doctest of ticket 02 (ctest f17_34_doctest); the glob of src/platform/metal/post_f17_*.cpp compiles the stage file"
  },
  {
   "id": "07b",
   "why": "the four smoke gates start the application: the chain is inserted into the frame and the capture signals 23, 26 and 27 are wired to PostStage::captureSource there (rule R9: the smoke's dependencies are explicit)"
  },
  {
   "id": "08b",
   "why": "smoke gates MBL-S1, MBL-S2 and MBL-S4 run on --post-fixture motion-bars, whose pass that ticket adds"
  },
  {
   "id": "09c",
   "why": "the launch-argument checker {ARGS} that step 4 runs on the four argv lists and the four control lists"
  }
 ],
 "needs": ["gpu-window", "spike"],
 "decisions": [
  "D09",
  "D10",
  "D13",
  "D18"
 ],
 "lane": "motion-blur",
 "owns": [
  "shaders/post_motion_blur.metal",
  "src/platform/metal/post_f17_motion_blur.cpp",
  "tests/f17/test_motion_blur_shader_sites.cpp",
  "tests/f17/34.cmake"
 ],
 "shares": [
  "src/platform/metal/post_f17_motion_blur.cpp"
 ],
 "anchors": [
  {
   "file": "src/platform/metal/opaque_depth_copy.cpp",
   "find": "void OpaqueDepthCopy::encodeCopy(rg::PassContext& ctx, rg::TextureRef source) {",
   "why": "the existing execute callback of a compute pass: textures from the context, pipeline resolved while encoding, one argument table, one dispatch"
  },
  {
   "file": "src/platform/metal/known_cost_pass.cpp",
   "find": "const UploadRing::Slice constants = context_.frameUploads().allocate(sizeof(u32));",
   "why": "the existing per-frame parameter upload made inside an execute callback"
  },
  {
   "file": "src/platform/metal/visibility_renderer.h",
   "find": "[[nodiscard]] MTL::GPUAddress temporalAddress() const { return temporalAddress_; }",
   "why": "the GPU address of the frame's GPUTemporalParams, which holds the two unjittered matrices the sky motion needs"
  },
  {
   "file": "src/renderer/temporal_layout.h",
   "find": "float previousViewProjection[16]; // unjittered, same view",
   "why": "the field the kernel passes to motionBlurSkyMotion together with currentViewProjection"
  },
  {
   "file": "shaders/atmosphere.metal",
   "find": "kernel void atmosphere_apply(",
   "why": "the existing kernel that reads the Depth32Float scene depth as texture2d<float, access::read> at integer pixels, the form ticket 07 prescribes for stages"
  },
  {
   "file": "shaders/decal_texture.h",
   "find": "struct DecalTextureFetch {",
   "why": "the existing MSL struct that wraps textures and is passed as the template argument of a shared function"
  },
  {
   "file": "tests/f17/test_post_chain_sites.cpp",
   "find": "std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + \"/\" + relative, std::ios::binary);",
   "why": "the existing way a doctest reads a source file to check call sites"
  },
  {
   "file": "tests/f16/23.cmake",
   "find": "add_test(NAME f16_23_msl_pyramid",
   "why": "the existing ctest that compiles one shader file with -fsyntax-only -Wall -Werror (no GPU): the form that the helper f17_add_msl of ticket 02 wraps"
  }
 ],
 "tests": [
  {
   "id": "F17 34: shader calls the shared functions and types no constant",
   "level": "L1",
   "mutant": "type the depth weights inline in the shader as saturate(0.5f + dz): the count of motionBlurGather( stays 1 but the string saturate( occurs once instead of never"
  },
  {
   "id": "F17 34: host creates GPU objects only through the engine paths",
   "level": "L1",
   "mutant": "create the vector texture with device->newTexture( in the stage: the string newTexture( occurs once instead of never"
  },
  {
   "id": "F17 34: host encodes one dispatch per pass",
   "level": "L1",
   "mutant": "add a second dispatchThreadgroups call for the tile passes: the count of the string dispatchThreadgroups( is 2 instead of 1"
  },
  {
   "id": "f17_34_msl_motion_blur",
   "level": "L0",
   "mutant": "pass a struct without a fetch member to motionBlurGather: the Metal compiler stops with no member named 'fetch'"
  }
 ],
 "gates": [
  {
   "id": "MBL-S1",
   "level": "L2",
   "metric": "smoke run of the motion blur on the motion-bars fixture (four passes, no view) with a capture of signal 23, judged by tools/f17_smoke.py: exit marker, API-validation log against the allowlist, pipeline failures",
   "threshold": "EXIT 0 (expect_exit 0), no log line outside the allowlist, PIPELINES failures 0",
   "control": "the same argv with --motion-blur-samples 33, which the option table of ticket 03a refuses: the launcher throws Invalid arguments, the log names --motion-blur-samples and the process prints EXIT 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "motion-bars", "--motion-blur", "on", "--capture-linear", "{OUT}/34-s1.pfm", "--capture-linear-frame", "2", "--capture-linear-signal", "post-motion-blur"],
   "expect_exit": 0,
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "motion-bars", "--motion-blur", "on", "--motion-blur-samples", "33"],
   "control_expect_exit": 1,
   "control_expect_regex": "--motion-blur-samples",
   "timeout": 600
  },
  {
   "id": "MBL-S2",
   "level": "L2",
   "metric": "smoke run on the motion-bars fixture with a maximum radius (half-spread) of 3.5 pixels (tile side ceil(3.5) = 4; the blur vector (12, 4), half-spread 6.32, is clamped to the length 2R = 7, so the clamp, the tile reduction and the sample loop run on non-zero vectors) and a capture of signal 27 (five passes: the pass Post debug view writes the view blur-tiles), judged by tools/f17_smoke.py: exit marker, API-validation log against the allowlist, pipeline failures",
   "threshold": "EXIT 0 (expect_exit 0), no log line outside the allowlist, PIPELINES failures 0",
   "control": "the same fixture run and capture without --motion-blur on: refusal row 29 of ticket 03a (signals 23, 26 and 27 need the stage, rule R3); the log names --capture-linear-signal and the process prints EXIT 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "motion-bars", "--motion-blur", "on", "--motion-blur-max-radius", "3.5", "--capture-linear", "{OUT}/34-s2.pfm", "--capture-linear-frame", "2", "--capture-linear-signal", "post-blur-tiles"],
   "expect_exit": 0,
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "motion-bars", "--capture-linear", "{OUT}/34-s2.pfm", "--capture-linear-frame", "2", "--capture-linear-signal", "post-blur-tiles"],
   "control_expect_exit": 1,
   "control_expect_regex": "--capture-linear-signal",
   "timeout": 600
  },
  {
   "id": "MBL-S3",
   "level": "L2",
   "metric": "smoke run on the scene of bench 2 at render scale 0.5 with the temporal scaler and a capture of signal 26 (render size below output size, the real Depth32Float depth and the real motion texture; the pass Post debug view writes the view blur-vector), judged by tools/f17_smoke.py. Declared limit: this scene has no half-spread above 0.5 pixel (its spheres turn in place: 0.02 pixel of blur, a half-spread of 0.01 pixel that the floor of decision D09 raises to 0.5 x 0.01 / (0.01 + 1e-5) = 0.4995 pixel), so every neighbour maximum is within the early-return bound 0.5 + 1e-5 pixel and the gather returns at its first test",
   "threshold": "EXIT 0 (expect_exit 0), no log line outside the allowlist, PIPELINES failures 0",
   "control": "the same argv with --motion-blur-shutter 0, which the option table of ticket 03a refuses: the log names --motion-blur-shutter and the process prints EXIT 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "temporal", "--render-scale", "0.5", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--motion-blur", "on", "--capture-linear", "{OUT}/34-s3.pfm", "--capture-linear-frame", "2", "--capture-linear-signal", "post-blur-vector"],
   "expect_exit": 0,
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "temporal", "--render-scale", "0.5", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--motion-blur", "on", "--motion-blur-shutter", "0"],
   "control_expect_exit": 1,
   "control_expect_regex": "--motion-blur-shutter",
   "timeout": 600
  },
  {
   "id": "MBL-S4",
   "level": "L2",
   "metric": "smoke run on the motion-bars fixture with --debug-post-view blur-tiles (five passes; the chain shows the view texture on the screen) and a capture of signal 23 (the blurred image, which the stage returns under every view), judged by tools/f17_smoke.py",
   "threshold": "EXIT 0 (expect_exit 0), no log line outside the allowlist, PIPELINES failures 0",
   "control": "the same fixture run and view without --motion-blur on: refusal row 25 of ticket 03a; the log names --debug-post-view and the process prints EXIT 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "motion-bars", "--motion-blur", "on", "--debug-post-view", "blur-tiles", "--capture-linear", "{OUT}/34-s4.pfm", "--capture-linear-frame", "2", "--capture-linear-signal", "post-motion-blur"],
   "expect_exit": 0,
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "motion-bars", "--debug-post-view", "blur-tiles"],
   "control_expect_exit": 1,
   "control_expect_regex": "--debug-post-view",
   "timeout": 600
  }
 ],
 "state": "reviewed"
}
```

## Objective
The motion blur runs on the GPU: one shader file with five kernels that only call the shared functions of ticket 32, a stage
object that replaces the stub of ticket 07, the pass `Post debug view` as the source of the capture signals 26 and 27 and of
the two debug views, and four validated smoke runs.

## Contracts
- Decisions implemented: D09, D10 (the algorithm, entirely in `motion_blur_math.h`; no camera-only mode; the default shutter
  0.5 that the smokes run with is a declared design choice, D10 as amended 2026-12-17), D13 (the shader types no formula and
  no constant of the filter), D18 (input and output are pre-exposed RGBA16Float). The stage's place — after reconstruction,
  at output resolution, after depth of field and before bloom — is decisions D01 and D02; their amendments of 2026-12-17
  keep both defaults (D01: nothing may blur the denoised scaler's input; D02: [R124] p. 8 prefers depth of field after
  motion blur, a question for the grilling P04, not a change), so this ticket's inputs and outputs are unchanged.
- Conventions rule R1: the factory is `std::unique_ptr<PostStage> makePostMotionBlurStage(MetalContext &, PipelineCache &,
  const PostSettings &)` (the stage loads no file, so it ignores the third argument); the GPU address of the frame's
  `GPUTemporalParams` is `io.blocks->temporalParams`, and 0 means "history invalid". Rule R2: the block `GPUMotionBlurFrame`
  is filled by `motionBlurFrameBlock` of ticket 33; this file only uploads it. Rule R3: the capture sources of signals 26
  and 27 are the output-sized RGBA16Float view texture of the pass `Post debug view`; ticket 03a makes the capture signal
  and `--debug-post-view` one effective view (signal 26 = `blur-vector`, 27 = `blur-tiles`) that the chain passes in
  `io.debugView`, and leaves the encoding of the two views to this lane: it is `motionBlurViewValue` of ticket 32.
- Engine rules: every pipeline through `PipelineCache::request`; no `newTexture(`, `newBuffer(` or `MTL4::Compiler` in the
  stage (textures are graph transients, per-frame parameters come from `context.frameUploads()`, second anchor); passes and
  barriers only from the graph; no function constant for a control or a view (both are words of `GPUMotionBlurFrame`); every
  kernel returns when its thread is outside its target; every loop has a literal bound (`MOTION_BLUR_MAX_TILE`,
  `MOTION_BLUR_MAX_SAMPLES`, 3).

**`shaders/post_motion_blur.metal`** includes `<metal_stdlib>`, `renderer/post/post_common_math.h` (ticket 05),
`renderer/post/post_chain_layout.h` (ticket 04), `renderer/temporal_layout.h` and `renderer/post/motion_blur_math.h`;
`using namespace metal; using namespace phosphor;`. Buffer slots, the same in the five kernels: 0
`constant GPUPostChainParams &chain` (address `io.blocks->chain`), 1 `constant GPUMotionBlurParams &params` (address
`io.blocks->motionBlur`; its `tileSize`, in output pixels, is filled by ticket 06), 2 `constant GPUMotionBlurFrame &frame`
(uploaded by this stage), 3 `constant GPUTemporalParams &temporal` (only `post_blur_vector` declares slot 3). Depth and motion
are read as ticket 07 prescribes: `texture2d<float, access::read>` at integer render pixels, never `depth2d`, never a sampler.

| kernel | textures (slot: type) | per thread (`gid` = thread position) |
|---|---|---|
| `post_blur_vector` | 0: `texture2d<float, access::read>` `Motion pixels`; 1: `texture2d<float, access::read>` depth; 2: `texture2d<float, access::write>` vector | return when `gid` is outside (`chain.outputWidth`, `chain.outputHeight`). `rto = float2(chain.renderToOutputX, chain.renderToOutputY)`; `rp = postOutputToRender(float2(gid), rto)`; `q = min(uint2(rp), uint2(chain.renderWidth − 1, chain.renderHeight − 1))`; `d = depth.read(q).x`; `m = motion.read(q).xy`; when `d == 0.0f`: `m = motionBlurSkyMotion(rp, float2(chain.renderWidth, chain.renderHeight), temporal.currentViewProjection, temporal.previousViewProjection, frame.corrupt)`; `v = motionBlurVector(m, rto, params.shutterFraction, params.maxRadiusPx, motionBlurGate(chain.historyValid & frame.temporalValid, chain.deltaTime, frame.corrupt), frame.corrupt)`; write `float4(v, d, 1.0f)` |
| `post_blur_tile_max` | 0: read vector; 1: write tile maximum | return when `gid` is outside the tile grid (`motionBlurTileCount` of the output size and `params.tileSize`). `best = float2(0.0f)`; for `j` then `i` from 0 below `min(params.tileSize, MOTION_BLUR_MAX_TILE)`: pixel `gid * params.tileSize + uint2(i, j)`, skipped outside the output; `best = motionBlurLonger(best, vector.read(pixel).xy)`; write `float4(best, 0.0f, 1.0f)` |
| `post_blur_neighbour_max` | 0: read tile maximum; 1: write neighbour maximum | return outside the tile grid. `best = float2(0.0f)`; for `j` then `i` from −1 to 1: tile `int2(gid) + int2(i, j)`, skipped outside the grid; `best = motionBlurLonger(best, tiles.read(tile).xy)`; write `float4(best, 0.0f, 1.0f)` |
| `post_motion_blur` | 0: read colour; 1: read vector; 2: read neighbour maximum; 3: write output | return outside the output. `vn = neighbour.read(gid / params.tileSize).xy`; write `motionBlurGather(MotionBlurTextureSource{color, vector, uint2(chain.outputWidth, chain.outputHeight)}, int(gid.x), int(gid.y), vn, params.samples, motionBlurJitter(gid.x, gid.y, chain.frameIndex), chain.nearPlane, frame.corrupt)` (the near plane turns the reverse-Z depths into the metres the depth weights compare, ticket 32 item 6) |
| `post_blur_debug_view` | 0: read vector; 1: read tile maximum; 2: read neighbour maximum; 3: write view | return outside the output. `v = vector.read(gid)`; `tile = gid / params.tileSize`; write `motionBlurViewValue(frame.view, v.xy, v.z, tileMax.read(tile).xy, neighbour.read(tile).xy)` |

`chain.historyValid & frame.temporalValid`: both words are 0 or 1; the gate is 0 when the frame has no `GPUTemporalParams`
(rule R1), except under the control `blur-stale`, which forces 1.
`struct MotionBlurTextureSource` (defined in the shader, pattern of the sixth anchor) holds the colour texture, the vector
texture and the size; `MotionBlurTexel fetch(int x, int y) const` returns `inside = 0.0f` and zeros when (x, y) is outside
the size, else `color = color.read(...)`, `vector = v.xy`, `depth = v.z` with `v = vector.read(...)`, `inside = 1.0f`.
Threadgroups: 16 × 16 for `post_blur_vector`, `post_motion_blur` and `post_blur_debug_view`, 8 × 8 for the two tile kernels.
The tile side equals the maximum half-spread `R` (decision D09 as amended 2026-12-17, the sources' choice; it is not a
spike variable). The single-pass tile reduction and these shapes are the default until spike S7 of ticket P09 (cost of the
tile maximum) reports:
`open:the record of spike S7 (ticket P09) decides between this single pass and a separable reduction, and the threadgroup
shape of the tile kernels`; a change keeps the pass names, the tile side and the image.

**`src/platform/metal/post_f17_motion_blur.cpp`** (replaces the stub; the factory keeps the signature of rule R1):
- one class in an anonymous namespace deriving from `PostStage`; the constructor requests the five pipelines
  (`pipe::PipelineKind::Compute`, label and function `post_blur_vector`, `post_blur_tile_max`, `post_blur_neighbour_max`,
  `post_motion_blur`, `post_blur_debug_view`) and creates one `MTL4::ArgumentTable` (4 buffers, 4 textures) through the
  device, as the first anchor's file does;
- `present(settings)`: `settings.motionBlur.enabled` and the five pipelines are final (`PipelineCache::isFinal`);
- `version()`: 1 when the five pipelines are final, else 0 (the view is fixed by the launch options for the whole run,
  so it never changes the pass set between two frames);
- `addToGraph(graph, io)`: `view = motionBlurViewMode(io.debugView)` (`io.debugView` is the effective view of ticket 03a;
  rule 10 of ticket 07: the stage adds the pass `Post debug view` after its other passes for a view it owns, ignores every
  other view, and never changes its output for it); `plan = motionBlurPlan(
  io.settings->motionBlur, finality, io.outputWidth, io.outputHeight, io.renderWidth, io.renderHeight, view)`; then
  `addMotionBlurPasses(graph, plan, {io.color, io.depth, io.motion}, callbacks)`; keeps the returned `MotionBlurGraph`,
  the plan, `io.blocks` and `io.corrupt`; returns the `output` of the graph struct (the blurred image, under every view:
  showing the view on the screen is the chain's matter);
- the callback of `Post blur vector` makes the frame's uploads through one helper `uploadBlock(const void *, size_t)` (the
  only `frameUploads().allocate(` of the file, second anchor): the block
  `motionBlurFrameBlock(corrupt, plan.view, blocks->temporalParams != 0)` (16 bytes) and, only when
  `blocks->temporalParams == 0`, a zeroed `GPUTemporalParams` (192 bytes) bound to slot 3 in its place, so that the kernel
  never reads an unbound buffer (with zero matrices `motionBlurSkyMotion` returns (0, 0): `n <= 0`). The address of the frame
  block is kept for the later callbacks of the same frame; the addresses of the chain blocks are read through the kept
  `blocks` pointer inside each callback, never at `addToGraph` (they change every frame while the graph is cached);
- every callback sets the buffers and textures of its row on the table, then calls one helper that does
  `setComputePipelineState`, `setArgumentTable` and exactly one
  `dispatchThreadgroups(MTL::Size::Make((width + group - 1) / group, (height + group - 1) / group, 1), MTL::Size::Make(group,
  group, 1))` (the division rounds up in integers: `ceil(width / group)` with `u32` operands would floor first and leave the
  last partial tile row and column undispatched; finding of the cold read of ticket 13, round 3);
- `captureSource(signal)`: the `view` texture of the last `addToGraph` for signal 26 when `plan.view ==
  MOTION_BLUR_VIEW_VECTOR`, for signal 27 when `plan.view == MOTION_BLUR_VIEW_TILES`, and for `kPostDebugViewQuery`
  (ticket 07: the query the chain uses to show a view on the screen) whenever the view pass was added; an invalid ref
  otherwise
  (signal 23 is the stage output, which the chain of ticket 07 answers itself). The view texture is output-sized
  RGBA16Float (rule R3): signal 26 holds (vector x, vector y, depth), signal 27 (tile maximum x, tile maximum y, length of
  the neighbour maximum) in the three captured channels.

**Source-sites test** (`tests/f17/test_motion_blur_shader_sites.cpp`, reads the two files as at the seventh anchor; a file
that cannot be opened counts as empty text, so the counts fail by value): in the
shader, `#include "renderer/post/motion_blur_math.h"` occurs once, `motionBlurVector(` once, `motionBlurSkyMotion(` once,
`motionBlurGate(` once, `motionBlurLonger(` twice, `motionBlurGather(` once, `motionBlurJitter(` once,
`motionBlurViewValue(` once, `chain.nearPlane` once, and none of `saturate(`, `MOTION_BLUR_DEPTH_SCALE`, `16777216`,
`0x9E3779B1`, `hash` occurs (the depth weights and the jitter hash live in the header only); in the
host (case 2), each of `"post_blur_vector"`, `"post_blur_tile_max"`, `"post_blur_neighbour_max"`, `"post_motion_blur"`,
`"post_blur_debug_view"` occurs, `motionBlurFrameBlock(` occurs once, `motionBlurViewMode(` once,
`frameUploads().allocate(` once, and none of `newTexture(`, `newBuffer(`, `MTL4::Compiler`, `newComputePipelineState`,
`motionBlurCorruptionId(` occurs; in the host (case 3), `dispatchThreadgroups(` occurs exactly once and
`setArgumentTable(` exactly once.

**Smoke runs** MBL-S1 to MBL-S4 (L2, orchestrator, through `tools/f17_smoke.py` of ticket 09b): the argv lists of the
JSON block. They cover the fixture path with signal 23 (four passes), a non-default tile size with signal 27 on the same
fixture (five passes, view `blur-tiles`), a render size below the output size with signal 26 on the scene of bench 2 (five
passes, view `blur-vector`), and the view requested by `--debug-post-view` on the fixture (five passes; the screen shows
the view, the capture of signal 23 the blurred image). Each capture is written to `{OUT}/34-s<n>.pfm`, the folder of its
run (ticket 09b resolves `{OUT}`), never to a fixed path an older run could have filled.
**What the smokes execute under the validation layer, and what they do not.** MBL-S1, S2 and S4 run on `motion-bars`,
whose blur vector is (12, 4) (clamped to the length 2R = 7 in S2): the tile reductions and the sample loop of the gather run on non-zero
vectors, with the fixture's R32Float depth. MBL-S3 is the only run with the engine's Depth32Float depth, real motion and a
render size below the output size, and there every half-spread is at most 0.5 pixel (raised by the floor) and every pixel
takes the early return of the gather: the scene of bench 2 has a static camera and
spheres turning in place (`rotationAngle_ += dt * 0.15f` in `src/testbench/pbr_grid.cpp`), at most
`python3 -I -c "import math;F=360/math.tan(math.radians(30));print(F*0.15*0.4/60/15.6)"` → `0.03997040325158949` pixel per
frame. `--camera-yaw-rate` cannot move its camera here: the launcher accepts it only with the atmosphere, fog or clouds
(`Camera controls require --frames and F14`). So the sky recomputation under a rotating camera and the gather over real depth first run under validation in ticket
35b (gates MBL-S5 and MBL-S9, scenes `mb-object` and `mb-cut`), which this ticket cannot depend on; those two gates run
at render scale 1 (`renderToOutput` = (1, 1)). The division by `renderToOutput` on non-zero vectors is checked by value
only by the key `motion-blur-bars-scaled` of ticket 37 (gate MBL-1 of ticket 38: the fixture through the temporal scaler
at render scale 0.75, every vector of signal 26 against `blur_vector` with the ratio 0.75). What it
pins: `rto` passed to `motionBlurVector` as render / output, and reads that stay inside the render-size textures (the
fixture's motion is the constant (24, 8), so no particular render pixel is pinned). Not pinned by any run (review 34-r3,
M1; a line of item 6 of ticket 96, so the hand-off carries it): which render pixel an output pixel reads
(`postOutputToRender` and the clamp of `q`) on a field that is not constant, and the render size handed to
`motionBlurSkyMotion` (the fixture has no sky). A smoke gate is judged by exit status and log, which no `--debug-post-corrupt` name
changes, so its control is a launch the parser must refuse: an out-of-range option, or the refusals of rule R3 (rows 29 and 25 of
ticket 03a: signal 27 and the blur views without `--motion-blur on`). A refused launch throws `Invalid arguments: …` in `Engine` and `main`
prints `EXIT 1` (`src/main.cpp`), hence `control_expect_exit` 1. The named corruptions are the controls of the image gates
of ticket 38.

## Steps
### Step 1 — Source-sites test (red by value against the stub)
- **Do:** Write `tests/f17/34.cmake` with `f17_add_doctest(34 test_motion_blur_shader_sites.cpp)` (ctest `f17_34_doctest`)
  and `tests/f17/test_motion_blur_shader_sites.cpp` with the three doctest cases of the JSON block (the counts of
  Contracts; each case holds at least one count that must be positive).
- **Red:** `{TESTS} -tc="F17 34:*"` builds and reports `test cases: 3 | 0 passed | 3 failed`: the shader file does not
  exist (every count is 0) and the stub host of ticket 07 holds none of the five kernel names, no
  `frameUploads().allocate(` and no `dispatchThreadgroups(`.
- **Green:** after step 3, `test cases: 3 | 3 passed`.
- **Stop if:** `src/platform/metal/post_f17_motion_blur.cpp` does not exist (ticket 07 is not merged in the base).

### Step 2 — The shader
- **Do:** Write `shaders/post_motion_blur.metal` as in Contracts. Register in `tests/f17/34.cmake` the ctest
  `f17_34_msl_motion_blur` on the new file: the registration is the one line `f17_add_msl(34 motion_blur shaders/post_motion_blur.metal)` of ticket 02 (rule R7, the form ticket 05
  states once for every F17 probe); the helper wraps the command, the flags and the guard of the last anchor.
- **Green:** the shader case of step 1 passes (`test cases: 3 | 1 passed | 2 failed`); the writer's build still succeeds
  (on macOS it compiles every `shaders/*.metal` into the metallib, rule R9: a kernel that does not compile breaks it);
  ctest `f17_34_msl_motion_blur` passes (the same file with warnings as errors, no GPU; the orchestrator runs it again
  at merge).
- **Stop if:** the Metal compiler refuses `temporal.currentViewProjection` as the `MOTION_BLUR_MATRIX` argument (report the
  diagnostic; the fix belongs to the macro of ticket 32, not to a copy of the function here; ctest `f17_32_msl_math`
  compiles the same call).

### Step 3 — The stage
- **Do:** Replace the body of `src/platform/metal/post_f17_motion_blur.cpp` as in Contracts.
- **Green:** `{TESTS} -tc="F17 34:*"` → `test cases: 3 | 3 passed`; `{TESTS} -tc="F17 07:*"` (or `ctest -V -R f17_07_doctest`: plain ctest prints nothing for
  a passing test) still reports `2 passed` and prints its line ending in `MESSAGE: stub files: <n>` with a count one lower
  than before this step (the stage file is no longer a stub) (rule R9: the
  sites test of ticket 07 must stay green on the replaced stage file; this ticket does not edit
  `tests/f17/test_post_stage_stub_sites.cpp`, rule R8); `{SYNTAX}` passes.
- **Stop if:** `f17_07_doctest` turns red on the replaced file (report the failing count: the fix is in this file or the
  case belongs to ticket 07, never an edit of that test here); `PostFrameBlocks` as merged by ticket 07 has no member
  `temporalParams` (rule R1), `PostStageIO` lacks one of
  the members `color`, `depth`, `motion`, the four sizes, `blocks`, `settings`,
  `corrupt`, `debugView`, or the factory declared in `post_f17_chain.h` does not take `const PostSettings &` (report which;
  do not add a member to another ticket's header).

### Step 4 — Arguments
- **Do:** Run `{ARGS}` on the four argv lists and the four control argv lists of the JSON block.
- **Green:** the four argv lists are accepted; each control is refused with a message that contains its
  `control_expect_regex`. This is the proof of the four controls at merge: all four are refusals of the launcher, which
  `{ARGS}` exercises without a device; ticket 09b's smoke runs the gate command only, and the device runs of the
  controls belong to the manifest rows of the gates (ticket 00b).
- **Stop if:** an accepted argv is refused, or a control is accepted (an option or a refusal row of ticket 03a changed:
  report the message; for MBL-S2 the missing refusal is the one rule R3 requires for signal 27).

### Step 5 — Smoke on the device
- **Do:** Orchestrator: build, regenerate the pipeline script through the smoke tool of ticket 09b (the `pipelines script`
  unit test is red from step 3 until this regeneration), then run MBL-S1 to MBL-S4 with
  `{PY} tools/f17_smoke.py run --ticket 34 --wait-lock` as ticket 09b prescribes (the gate commands only).
- **Green:** each run ends with `EXIT 0`, no log line outside the allowlist, `PIPELINES … failures 0`, and each run folder
  holds its capture (`<DIR>/MBL-S<n>/out/34-s<n>.pfm`, the resolved `{OUT}`).
- **Stop if:** the capture of signal 26 or 27 fails with "no source" although motion blur is on (the chain does not pass the
  effective view of ticket 03a in `io.debugView`: tickets 07 and 07b); the validation layer reports a message that names one of the five
  kernels; the log reports `Linear capture` refusing the source format or extent (the view texture must be output-sized
  RGBA16Float).

### Step 6 — Record the spike outcome
- **Do:** When spike S7 has reported, write its decision (single pass or separable, the threadgroup shape) as
  a comment at the top of the tile kernel and, if it changes the kernel, apply it and repeat steps 2 and 5.
- **Green:** the comment names the spike record; the four smoke runs are green on the final kernel.
- **Stop if:** S7 asks for one more pass or for a tile side other than the maximum radius (the pass names are frozen by
  ticket 03a and the tile side by decision D09 and ticket 06: report to the planner, change neither here).

## Done when
ctest `f17_34_doctest` passes (`{TESTS} -tc="F17 34:*"` → `test cases: 3 | 3 passed`), `{SYNTAX}` and `{ARGS}` → exit 0
and ctest `f17_07_doctest` still passes on the replaced stage file (writer, L0 and L1); ctest `f17_34_msl_motion_blur`
passes (L0). Orchestrator: the smoke gates MBL-S1, MBL-S2, MBL-S3, MBL-S4 (L2); their controls are proven by `{ARGS}` in
step 4 and run on the device with the manifest rows.

## Out of scope
The formulas (ticket 32) and the pass declarations (ticket 33). The scenes and the accumulation references (tickets
35, 35b, 36). The image gates MBL-1 to MBL-8 and the cost gate MBL-9 (ticket 38). The insertion of the stage into the frame,
the graph key, the effective view in `PostStageIO::debugView`, its display on the screen and the capture wiring (tickets
03a, 07 and 07b). A
camera-only motion mode (decision D10 as amended: none).

## Cold-read answer key
- Files touched: the four files of `owns`; the stage file is the stub of ticket 07 (also in `shares`).
- First red test: `F17 34: shader calls the shared functions and types no constant`; the red run builds and reports
  `test cases: 3 | 0 passed | 3 failed`.
- Command that proves the ticket is written: `{TESTS} -tc="F17 34:*"` reporting 3 passed (ctest `f17_34_doctest`), ctest
  `f17_07_doctest` and `f17_34_msl_motion_blur`, `{SYNTAX}`, `{ARGS}`; then the orchestrator's four smoke gates.
- Which smokes run the gather loop: MBL-S1, S2, S4 (fixture `motion-bars`); in MBL-S3 every half-spread is at most 0.5 px
  and the gather returns early, and real moving scenes first run under validation in ticket 35b.
- What `--motion-blur-max-radius 3.5` means in MBL-S2: the maximum half-spread; tile side 4; vectors clamped to length 7.
- Source of capture signals 26 and 27: the view texture of the pass `Post debug view` (kernel `post_blur_debug_view`).
- What happens when `blocks->temporalParams` is 0: `temporalValid` 0 in the frame block, a zeroed block on slot 3, gate 0.
- Stops: the stub missing; the matrix argument refused by the Metal compiler; no `temporalParams` or the two-argument
  factory in ticket 07's header; an argv refused or a control accepted; a capture of signal 26 or 27
  without a source, or a validation message; one more pass or another tile side asked by S7.
