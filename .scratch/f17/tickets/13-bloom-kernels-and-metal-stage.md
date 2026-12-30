```json plan-ticket
{
 "id": "13",
 "title": "Bloom on the device: post_bloom.metal and the bloom stage that replaces the stub (pipelines, argument table, one dispatch per pass)",
 "epic": "F17.1",
 "kind": "integration",
 "roadmap": [
  "F17.1"
 ],
 "blocked_by": [
  {
   "id": "12",
   "why": "addBloomPasses, BloomPlan, bloomPassParams and bloomCorruptFromName are what the stage calls; this ticket adds only the GPU objects"
  },
  {
   "id": "07",
   "why": "it declares PostStage, PostStageIO and makePostBloomStage(MetalContext &, PipelineCache &, const PostSettings &) and creates the stub file src/platform/metal/post_f17_bloom.cpp that this ticket replaces"
  },
  {
   "id": "04",
   "why": "GPUBloomParams of src/renderer/post/post_chain_layout.h is the block the composite kernel reads its strength from"
  },
  {
   "id": "09b",
   "why": "tools/f17_smoke.py runs the L2 gates of this ticket and writes the argv file the launch-argument checker reads"
  },
  {
   "id": "02",
   "why": "its helper f17_add_doctest registers the ctest f17_13_doctest and its glob builds src/platform/metal/post_f17_bloom.cpp"
  },
  {
   "id": "07b",
   "why": "it makes the engine construct the chain and call the stages: before it the stage constructor never runs, no pipeline is requested and the three smoke gates would execute no line of this ticket (conventions rule R9)"
  },
  {
   "id": "08b",
   "why": "the three smoke gates run on --post-fixture impulse, whose pass that ticket adds"
  },
  {
   "id": "11",
   "why": "post_bloom.metal includes src/renderer/post/bloom_math.h and calls its five functions; the kernels and the callback use its GPUBloomLevelParams"
  },
  {
   "id": "03a",
   "why": "addToGraph compares io.debugView with PostDebugView::BloomLevel, an enumerator of the enum that ticket freezes"
  },
  {
   "id": "05",
   "why": "post_bloom.metal starts with the first lines that ticket fixes for every F17 .metal file: renderer/post/post_prelude.h, renderer/post/post_common_math.h and the two using-directives"
  },
  {
   "id": "09c",
   "why": "step 4 runs {ARGS}, its launch-argument checker build/f16-writer/tests/launch_args_check, on the argv file of 09b"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [
  "D04",
  "D05",
  "D13",
  "D18"
 ],
 "lane": "bloom",
 "owns": [
  "shaders/post_bloom.metal",
  "shaders/post_bloom_source.h",
  "src/platform/metal/post_f17_bloom.cpp",
  "tests/f17/test_bloom_shader_sites.cpp",
  "tests/f17/13.cmake"
 ],
 "shares": [
  "src/platform/metal/post_f17_bloom.cpp"
 ],
 "anchors": [
  {
   "file": "src/platform/metal/opaque_pyramid.cpp",
   "find": "void OpaquePyramid::encode(rg::PassContext& ctx, rg::TextureRef source) {",
   "why": "the existing execute callback: pipeline resolved while encoding, one argument table re-set before each dispatch"
  },
  {
   "file": "src/platform/metal/known_cost_pass.cpp",
   "find": "const UploadRing::Slice constants = context_.frameUploads().allocate(sizeof(u32));",
   "why": "the existing per-frame parameter upload made inside an execute callback"
  },
  {
   "file": "shaders/opaque_pyramid.metal",
   "find": "kernel void opaque_pyramid_reduce(",
   "why": "the existing compute kernel that includes a shared maths header and guards the thread position against the level size"
  },
  {
   "file": "shaders/decal_texture.h",
   "find": "struct DecalTextureFetch {",
   "why": "the existing MSL struct that wraps a texture and is passed as the template argument of a shared function"
  },
  {
   "file": "tests/f17/test_post_chain_sites.cpp",
   "find": "std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + \"/\" + relative, std::ios::binary);",
   "why": "the existing way a doctest reads a source file to check call sites"
  },
  {
   "file": "src/platform/metal/pipeline_cache.h",
   "find": "[[nodiscard]] bool isFinal(pipe::PipelineHandle h) const { return registry_.isFinal(h); }",
   "why": "the query the stage uses to state that its pipelines exist before it declares a pass"
  },
  {
   "file": "src/main.cpp",
   "find": "LOG_ERROR(\"Fatal: %s\", e.what());",
   "why": "the handler that turns a refused command line (and any exception of the engine constructor or of run) into exit status 1 and the line EXIT 1: the controls of the smoke gates rely on it"
  }
 ],
 "tests": [
  {
   "id": "F17 13: shader calls the shared functions and types no weight",
   "level": "L1",
   "mutant": "replace the call of bloomCombine in post_bloom_up by an inline expression: the count of the string bloomCombine( is 0 instead of 1"
  },
  {
   "id": "F17 13: host requests four pipelines through the engine paths",
   "level": "L1",
   "mutant": "create a texture with device()->newTexture( in the stage: the forbidden string newTexture( is found once instead of never (second mutant: drop the refusal of an unreadable dirt file kept from the stub: the count of the string \"--bloom-dirt: cannot read \" is 0 instead of 1)"
  },
  {
   "id": "F17 13: host encodes one dispatch per pass",
   "level": "L1",
   "mutant": "add a second dispatchThreadgroups call for the composite: the count of the string dispatchThreadgroups( is 2 instead of 1"
  }
 ],
 "gates": [
  {
   "id": "BLM-S1",
   "level": "L2",
   "metric": "smoke run of the bloom at the default six levels, judged by tools/f17_smoke.py: exit status, API-validation log against the allowlist, pipeline failures",
   "threshold": "exit status 0 with the line EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with --bloom-levels 9, which the option table of ticket 03a refuses at parse time: the log names --bloom-levels and the process exits with status 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "impulse", "--bloom", "on"],
   "expect_exit": 0,
   "expect_regex": "^EXIT 0$",
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "impulse", "--bloom", "on", "--bloom-levels", "9"],
   "control_expect_exit": 1,
   "control_expect_regex": "--bloom-levels",
   "timeout": 600
  },
  {
   "id": "BLM-S2",
   "level": "L2",
   "metric": "smoke run of the bloom with one level (one down pass and the composite), judged by tools/f17_smoke.py",
   "threshold": "exit status 0 with the line EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with --bloom-levels 0, which the option table of ticket 03a refuses at parse time: the log names --bloom-levels and the process exits with status 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "impulse", "--bloom", "on", "--bloom-levels", "1"],
   "expect_exit": 0,
   "expect_regex": "^EXIT 0$",
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "impulse", "--bloom", "on", "--bloom-levels", "0"],
   "control_expect_exit": 1,
   "control_expect_regex": "--bloom-levels",
   "timeout": 600
  },
  {
   "id": "BLM-S4",
   "level": "L2",
   "metric": "smoke run of the level view (--debug-post-view bloom-level:2: the twelve bloom passes and the pass Post debug view writing level 2 stretched over the output), judged by tools/f17_smoke.py",
   "threshold": "exit status 0 with the line EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with --debug-post-view bloom-level:6, a level at or above the six levels of the run, which ticket 03a refuses at parse time: the log names --debug-post-view and the process exits with status 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "impulse", "--bloom", "on", "--debug-post-view", "bloom-level:2"],
   "expect_exit": 0,
   "expect_regex": "^EXIT 0$",
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "impulse", "--bloom", "on", "--debug-post-view", "bloom-level:6"],
   "control_expect_exit": 1,
   "control_expect_regex": "--debug-post-view",
   "timeout": 600
  }
 ],
 "state": "reviewed"
}
```

## Objective
With `--bloom on` the engine runs the bloom of tickets 11 and 12 on the GPU: four compute kernels (down, up, composite and
the level view) that only call the shared functions, a stage object that replaces the stub of ticket 07, and three smoke runs under API validation.

## Contracts
- Decisions implemented: D04, D05 (the sampler returns zero outside the level; D05 as amended on 2026-12-17 keeps it as a
  declared departure from the clamp of [R134]), D13 (the kernels contain no arithmetic of their own), D18 (every texture
  RGBA16Float). The lens dirt and its cover-fit mapping are ticket 14; nothing of this ticket maps a texture to the output
  except the level view, a debug image of one level stretched over the output (ticket 11, `bloomLevelView`). D19 (the smoke at merge) is implemented by ticket 09b; this ticket only supplies
  gates to it.
- Patterns: the anchors in `src/platform/metal/opaque_pyramid.cpp` (encode), `src/platform/metal/known_cost_pass.cpp`
  (parameter upload), `shaders/opaque_pyramid.metal` (kernel) and `shaders/decal_texture.h` (texture wrapper).
- Rules of the project that bind this ticket: pipelines only through `PipelineCache::request(pipe::PipelineDesc)` and resolved
  with `compute(handle)` while encoding; no buffer or texture created by the stage (the levels are transients of the graph, the
  parameters come from `context.frameUploads()`); passes and barriers only from the graph; no function constant for a control
  (the corruption is the `corrupt` word of `GPUBloomLevelParams`); every kernel returns when the thread is outside the
  destination; `GPU allocations` during measured frames stays 0.

**`shaders/post_bloom.metal`** starts with the first lines of ticket 05, includes first and the two using-directives
after them: `#include <metal_stdlib>`, `#include "renderer/post/post_prelude.h"`, `#include
"renderer/post/post_common_math.h"`, then the file's own headers `renderer/post/bloom_math.h`,
`renderer/post/post_chain_layout.h` (ticket 04: `GPUBloomParams`) and `post_bloom_source.h`, then `using namespace metal;`
and `using namespace phosphor;`. It defines:
- (in `shaders/post_bloom_source.h`, included by this module and by the dirt module of ticket 14) an MSL-only header that
  starts with `#pragma once` and `#include <metal_stdlib>`, opens no namespace (its struct is at global scope) and spells
  every Metal name with `metal::`, because it is included **before** `using namespace metal;` (ticket 05: "No F17 header
  relies on a using-directive of the file that includes it"; review 13-r2, M1). Its whole content after the include:
  `constexpr metal::sampler kBloomZero(metal::coord::pixel, metal::filter::linear, metal::address::clamp_to_zero);`,
  `constexpr metal::sampler kBloomEdge(metal::coord::pixel, metal::filter::linear, metal::address::clamp_to_edge);` and
  `struct BloomTextureSource { metal::texture2d<float> texture; float3 tap(float x, float y) const { return
  texture.sample(kBloomZero, float2(x, y)).rgb; } float3 tapClamped(float x, float y) const { return
  texture.sample(kBloomEdge, float2(x, y)).rgb; } };` (`float2`, `float3` are built-in vector types and need no
  qualification). Every coordinate the down and up functions pass has bilinear weights that are multiples of 1/4 (ticket
  11), so the hardware filter and the C++ test sampler are expected to agree (see "Unverified on the device" below).
- The parameter lists of the four kernels, with these types, names and bind indices. A buffer bound by reference is in the
  MSL `constant` address space (a bare `const T &` is not a valid kernel argument); a texture handed to
  `BloomTextureSource` is `texture2d<float>` (access sample), the type of its member; every kernel declares buffer 0,
  which its guard and the corrupt word read, and the callback binds both buffers in every pass:
  `kernel void post_bloom_down(constant GPUBloomLevelParams &params [[buffer(0)]], texture2d<float> source [[texture(0)]], texture2d<float, access::write> target [[texture(2)]], uint2 gid [[thread_position_in_grid]])`;
  `kernel void post_bloom_up(constant GPUBloomLevelParams &params [[buffer(0)]], texture2d<float, access::read> down [[texture(0)]], texture2d<float> lower [[texture(1)]], texture2d<float, access::write> target [[texture(2)]], uint2 gid [[thread_position_in_grid]])`;
  `kernel void post_bloom_composite(constant GPUBloomLevelParams &params [[buffer(0)]], constant GPUBloomParams &bloom [[buffer(1)]], texture2d<float, access::read> scene [[texture(0)]], texture2d<float> lower [[texture(1)]], texture2d<float, access::write> target [[texture(2)]], uint2 gid [[thread_position_in_grid]])`;
  `kernel void post_bloom_view(constant GPUBloomLevelParams &params [[buffer(0)]], texture2d<float> level [[texture(0)]], texture2d<float, access::write> target [[texture(2)]], uint2 gid [[thread_position_in_grid]])`.
- `post_bloom_down` (texture 0 the source, texture 2 the target) writes to `target` at `gid`
  `float4(bloomDownsample(BloomTextureSource{source}, gid.x, gid.y, params.corrupt), 1.0f)`.
- `post_bloom_up` (texture 0 the down level n, texture 1 the lower level, texture 2 the target) writes
  `float4(bloomCombine(down.read(gid).rgb, bloomUpsample(BloomTextureSource{lower}, gid.x, gid.y, params.corrupt),
  params.mixWeight), 1.0f)` (alpha 1).
- `post_bloom_composite` (buffer 1 the block of ticket 04, rule R2: the strength has one home; texture 0 the scene,
  texture 1 the lower level, texture 2 the target) writes `float4(bloomComposite(scene.read(gid).rgb,
  bloomUpsample(BloomTextureSource{lower}, gid.x, gid.y, params.corrupt), bloom.strength), 1.0f)` (alpha 1).
- `post_bloom_view` (the pass `Post debug view` of `--debug-post-view bloom-level:<n>`; rule 10 of the stage interface of
  ticket 07, open item B8; texture 0 the down level n, texture 2 the target) writes `float4(bloomLevelView(BloomTextureSource{level}, gid.x, gid.y,
  params.srcWidth, params.srcHeight, params.dstWidth, params.dstHeight), 1.0f)`: red, green and blue hold the pre-exposed
  radiance of that level, stretched with a bilinear filter over the output; alpha 1.
- Each kernel starts with `if (gid.x >= params.dstWidth || gid.y >= params.dstHeight) return;`.

**`src/platform/metal/post_f17_bloom.cpp`** (replaces the stub; the factory keeps the signature of conventions rule R1,
`std::unique_ptr<PostStage> makePostBloomStage(MetalContext &, PipelineCache &, const PostSettings &)`, with the three
parameters named `context`, `pipelines`, `settings`):
- **the refusal of the stub is kept** (conventions rule R8; ticket 07, section C): the factory still starts with the one
  statement `if (!settings.bloom.dirtPath.empty() && !std::ifstream(settings.bloom.dirtPath, std::ios::binary)) throw
  std::runtime_error("--bloom-dirt: cannot read " + settings.bloom.dirtPath);` and the file keeps the includes `<fstream>`,
  `<stdexcept>`, `<string>`. This ticket reads only `settings.bloom.dirtPath` of the third argument, for that refusal;
  ticket 14 keeps the statement unchanged and adds a second refusal of its own, `--bloom-dirt: cannot decode <path>`, for a
  file that opens and is no image (review 13-r2, m1). Without the kept statement, from the merge of this ticket to the
  merge of ticket 14, a missing dirt file would run with status 0 and no dirt;
- one class in an anonymous namespace deriving from `PostStage`; the constructor requests the four pipelines
  (`pipe::PipelineKind::Compute`, label and function `post_bloom_down`, `post_bloom_up`, `post_bloom_composite`,
  `post_bloom_view`; all four always, so that a harvest run records them and no request happens after construction) and
  creates one `MTL4::ArgumentTable` (2 buffers, 3 textures) as `OpaquePyramid`'s constructor does
  (`MTL4::ArgumentTableDescriptor`, `context.device()->newArgumentTable`); the class destructor calls
  `context.waitIdle()` and releases the table, as `OpaquePyramid::~OpaquePyramid` does (first anchor's file). Each descriptor comes from one local helper
  `pipe::PipelineDesc kernelDesc(const char *function)` that sets `kind`, `label = function` and
  `functions = {function, "", ""}` (the helper of `src/platform/metal/opaque_pyramid.cpp`, the first anchor's file), called
  once per kernel (`pipelines.request(kernelDesc("post_bloom_down"))`, …), so each quoted name occurs once in the file as
  case 2 counts;
- `present(settings)`: `settings.bloom.enabled` and **all four** pipelines are final (`PipelineCache::isFinal`, sixth
  anchor). The view pipeline is part of the condition although most frames do not use it: rule 10 of ticket 07 says the
  owning stage adds the view pass in every frame where it is present, and the chain of ticket 07a throws
  `std::logic_error("F17 chain: the stage that owns the debug view added no view pass")` otherwise; without
  `--pipeline-sync` the pipelines become final one by one, so a stage present with three of four would end the process
  (review 13-r1, M1). All four are requested in the constructor, so the bloom appears at most a few frames later;
- `version()`: `all four pipelines final ? 1 : 0` (the size, the settings and the requested view are keyed by the chain,
  tickets 07a and 07b);
- `addToGraph(graph, io)`: `bloomPlan(io.settings->bloom, io.outputWidth, io.outputHeight, view)` with `view =
  io.debugViewLevel` when `io.debugView == PostDebugView::BloomLevel`, and `kBloomNoView` otherwise (no pipeline
  condition here: `present` already holds all four). `bloomPlan` clamps the level to the last one that exists (ticket 12),
  so a requested view always gives a view pass when at least one level fits (no level fits only when a side has 2 pixels or
  fewer: `bloomLevelCount(2, 2, 6)` = 0 and a 3 × 3 image has one level of 2 × 2, ticket 11 —
  `python3 -I -c "size=lambda s,n: -(-s//2**(n+1)); print([(s, size(s,0) >= 2) for s in (2, 3, 4)])"`
  → `[(2, False), (3, True), (4, True)]`; and `--resolution` accepts 64 … 8192 per side: `src/core/launch_options.cpp`, the branch of `--resolution`). Then
  `addBloomPasses(graph, plan, io.color, callback)`; keeps the returned `BloomGraph`; returns its
  `output` (never the view: the view pass changes neither the stage output nor any other texture);
- the callback (one lambda for the four kinds, created in `addToGraph`; the pipeline follows the `kind` of its `const BloomPassIO &` argument): it captures by
  value `this`, the `BloomPlan`, the word `u32 corrupt = bloomCorruptFromName(io.corrupt)` computed in `addToGraph`, and
  the pointer `io.blocks`, and reads no member that a later `addToGraph` overwrites (the graph is declared only when its
  key changes, ticket 07 rule 6, so a callback runs in frames after the one that declared it). It resolves the pipeline
  with `pipelines.compute(handle)` and the textures with `ctx.texture(…)`; when the pipeline or the texture of `first` or
  `target` is null, or a valid `second` resolves to a null texture, or `io.blocks` is null or `io.blocks->bloom` is 0, it
  throws `std::runtime_error` naming the pass kind before it binds anything, as
  `OpaquePyramid::encode` does (first anchor), and never returns without its dispatch. It allocates `sizeof(GPUBloomLevelParams)` from `context.frameUploads()`,
  writes `bloomPassParams(plan, kind, level, corrupt)`, sets buffer 0 to that word and buffer 1 to `io.blocks->bloom` (the
  GPU address of `GPUBloomParams`, read through the kept pointer inside the callback), texture 0 = `first`, texture 1 =
  `second` when `second.valid()` (the `rg::TextureRef` method; ticket 12 gives the down and view passes an invalid
  `second`) and `first` otherwise (no slot of the table is ever left unbound or holding the texture of an earlier pass), texture 2
  = `target`, then `setComputePipelineState`, `setArgumentTable` and exactly one
  `dispatchThreadgroups(MTL::Size::Make((p.dstWidth + kBloomGroup - 1) / kBloomGroup, (p.dstHeight + kBloomGroup - 1) /
  kBloomGroup, 1), MTL::Size::Make(kBloomGroup, kBloomGroup, 1))` with `p` the `GPUBloomLevelParams` word it has just
  written and `kBloomGroup` = 16 of `bloom_math.h` (ticket 11; no typed 16). The division rounds up in integers (the form
  of tickets 07a and 08b; `std::ceil` of a `u32` quotient would drop the last partial row of groups):
  `python3 -I -c "print((360 + 16 - 1) // 16, 360 // 16)"` → `23 22`;
- `captureSource(signal)`: for `kPostDebugViewQuery` (ticket 07) the `view` ref of the `BloomGraph` of the last
  `addToGraph` (invalid when no view pass was added); an invalid ref for every other signal (signal 24 `post-bloom` is an
  after-stage point answered by the chain of tickets 06 and 07a; no capture signal is reserved for a bloom level).

**What the stage takes from `PostStageIO` of ticket 07** (`src/platform/metal/post_f17_chain.h`): `io.color` (the input:
RGBA16Float, output size, pre-exposed), `io.outputWidth`, `io.outputHeight`, `io.settings->bloom`, `io.blocks` (the pointer
is kept; `io.blocks->bloom` is read only while encoding), `io.corrupt` (passed through `bloomCorruptFromName`),
`io.debugView`, `io.debugViewLevel`, and nothing else. `addToGraph` is called only when
`present` returned true and must return a texture of the format and size of `io.color`: `addBloomPasses` guarantees it, and
returns `io.color` itself when no level fits.

**Source-sites test** (`tests/f17/test_bloom_shader_sites.cpp`, reads the two files as at the anchor in
`tests/test_decal_sites.cpp` and counts non-overlapping occurrences in the raw text, comments included, as `countOf` of
that file does (a quoted name is counted with its double quotes, `kPostDebugViewQuery` bare); a file that cannot be
opened counts as an empty text, so every case fails by value):
- case 1, in the shader: `#include "renderer/post/bloom_math.h"` occurs once, `bloomDownsample(` once, `bloomUpsample(`
  twice, `bloomCombine(` once, `bloomComposite(` once, `bloomLevelView(` once, and none of `0.125`, `0.0625`, `0.03125`,
  `0.225` occurs;
- case 2, in the host: each of `"post_bloom_down"`, `"post_bloom_up"`, `"post_bloom_composite"`, `"post_bloom_view"`
    occurs once, `kPostDebugViewQuery` occurs once, `"--bloom-dirt: cannot read "` occurs once (the refusal kept from the
  stub), and none of `newTexture(`, `newBuffer(`, `MTL4::Compiler`, `newComputePipelineState` occurs;
- case 3, in the host: `dispatchThreadgroups(` occurs once.

**Smoke runs** (gates `BLM-S1`, `BLM-S2`, `BLM-S4` of the JSON block, L2, started by the orchestrator through
`tools/f17_smoke.py run --ticket 13` of ticket 09b, API validation only). `BLM-S1` is the F16 fixture command line with
`--post-fixture impulse --bloom on`; six levels exist at 1280×720:
`python3 -I -c "f=lambda s,n: -(-s//2**(n+1)); print([(f(1280,n),f(720,n)) for n in range(6)])"` →
`[(640, 360), (320, 180), (160, 90), (80, 45), (40, 23), (20, 12)]`. `BLM-S2` adds `--bloom-levels 1`; `BLM-S4` adds
`--debug-post-view bloom-level:2`. Every control is a command line the parser refuses: `Engine::Engine` throws
`std::runtime_error("Invalid arguments: …")` and the handler at the seventh anchor returns `EXIT_FAILURE`, so the status is 1
and the log holds the option name. The smoke tool judges the exit status, the log and the pipeline summary; it does not judge
that the bloom was present in these four frames: the keys of ticket 15 check `post.bloom.present` and the twelve pass units
in gate ticket 16.

**Unverified on the device, and what verifies each** (open item B13; none can be read in the source):
1. the Metal compiler accepts `metal::coord::pixel` with `metal::filter::linear` and `metal::address::clamp_to_zero` in a
   sampler declared at file scope of a header included before the using-directives, and used in a compute kernel: the
   writer builds of step 1 (the declaration) and step 2 (the use); every build compiles every shader on macOS
   (conventions rule R9);
2. `clamp_to_zero` returns exactly zero outside the level: gate BLM-2 of ticket 16 with its control `bloom-border-clamp`;
3. the hardware bilinear weights at quarter offsets are exact, and RGBA16Float writes round to nearest: gate BLM-7 of
   ticket 16 (the device image against the half-storage numpy model, pixel by pixel);
4. no validation message for a texture slot: gates BLM-S1 and BLM-S2 (the callback binds every slot in every pass).

## Steps
### Step 1 — Sites test and stub kernels (red)
- **Do:** Write `shaders/post_bloom_source.h` as in Contracts (every Metal name with `metal::`) and `shaders/post_bloom.metal`
  with the first lines of Contracts (six includes, then the two using-directives) and the four kernels as stubs (full signatures; the body is only the guard `if (gid.x >= params.dstWidth || gid.y >=
  params.dstHeight) return;`). Leave the stub host file of ticket 07 untouched. Write
  `tests/f17/test_bloom_shader_sites.cpp` with the three cases and `tests/f17/13.cmake` with `f17_add_doctest(13
  test_bloom_shader_sites.cpp)` as its only line. This ticket registers no MSL probe: rule R9 asks one for a header shared
  by C++ and MSL, and `bloom_math.h` has its own (`f17_11_msl_math`, ticket 11); `post_bloom_source.h` is MSL-only and the
  writer build compiles `post_bloom.metal` with it (rule R9).
- **Red:** the writer build succeeds (the stub shader compiles) and `{TESTS} -tc="F17 13:*"` reports
  `test cases: 3 | 0 passed | 3 failed` (the counts of the call sites, of the pipeline names and of the dispatch are 0).
- **Green:** the red run above, recorded before any kernel body is written.
- **Stop if:** `PHOSPHOR_SOURCE_DIR` is not defined for the F17 test sources; or the Metal compiler rejects the sampler
  declaration of `post_bloom_source.h` (quote the diagnostic; do not replace the sampler by four `read` calls without a
  measured cost).

### Step 2 — The four kernels
- **Do:** Replace the four stub bodies as in Contracts.
- **Green:** the writer build compiles the shader; `{TESTS} -tc="F17 13:*"` reports `3 | 1 passed | 2 failed` (the shader case
  passes).
- **Stop if:** a kernel needs arithmetic that `bloom_math.h` does not provide (add it in ticket 11, never in the shader).

### Step 3 — The stage
- **Do:** Replace the body of `src/platform/metal/post_f17_bloom.cpp` as in Contracts, keeping the first statement of the
  factory (the refusal) as it is. Do not edit `tests/f17/test_post_stage_stub_sites.cpp` (conventions rule R8).
- **Green:** `{TESTS} -tc="F17 13:*"` → `3 passed`; `{SYNTAX}` passes. What a replacing ticket keeps and reruns (ticket
  07, section C): the file defines `std::unique_ptr<PostStage> makePostBloomStage(MetalContext &` exactly once, with the
  return type and the three parameter types of the interface, and no longer contains the text `stub stage, never
  present`; `{TESTS} -tc="F17 07:*"` still reports `2 passed` (ctest `f17_07_doctest`), with one stub file fewer in its
  line ending in `MESSAGE: stub files: <n>`.
- **Stop if:** a member of `PostStageIO` named in Contracts is missing from `src/platform/metal/post_f17_chain.h`, or the
  factory declared there does not take `const PostSettings &` (name what is missing; do not add a field to a file of
  ticket 07).

### Step 4 — Argument check
- **Do:** Run `{PY} tools/f17_smoke.py plan --ticket 13 --argv-json build/f17-args/13.json`, then
  `{ARGS} build/f17-args/13.json`.
- **Green:** the checker prints `ACCEPT BLM-S1`, `ACCEPT BLM-S2` and `ACCEPT BLM-S4` and exits 0.
- **Stop if:** an entry is `REFUSED` (quote the message).

### Step 5 — Smoke on the device
- **Do:** Orchestrator at merge: `tools/f17_smoke.py run --ticket 13` (it also regenerates the pipeline script: the
  `pipelines script` unit test is red from step 3 until then).
- **Green:** `pass BLM-S1`, `pass BLM-S2`, `pass BLM-S4`, `SMOKE PASS`. The smoke runs the gate commands only; the three
  controls (`control_argv`, status 1 expected) run with the manifest rows of ticket 00b, not at merge (ticket 09b; review
  13-r2, m2).
- **Stop if:** the log holds a validation message about an empty encoder or an unbound texture: report the log line; do not
  change a gate.

## Done when
ctest `f17_13_doctest` passes (`{TESTS} -tc="F17 13:*"` → `3 passed`), `{SYNTAX}` and the `{ARGS}` command of step 4 exit 0
(writer, L0 and L1); ctest `f17_07_doctest` still passes after the stub is replaced (`{TESTS} -tc="F17 07:*"` → `2 passed`;
conventions rule R9). Orchestrator, L2: `SMOKE PASS` for ticket 13 (gates `BLM-S1`, `BLM-S2`, `BLM-S4`; their controls are
run with the manifest rows of ticket 00b).

## Out of scope
The lens-dirt term (ticket 14). The runner keys and the gates (tickets 15, 16, 16b). The archive inventory (ticket 92). A capture
signal for a single bloom level (none is reserved; the level view is an image for inspection, shown by the chain of
ticket 07a through `captureSource(kPostDebugViewQuery)`, not a gate input).

## Cold-read answer key
- Files touched: the five files of `owns` (one of them the stub created by ticket 07).
- First red test: `F17 13: shader calls the shared functions and types no weight`, which builds and fails by value in step 1
  because the stub kernels call no shared function (the count of `bloomDownsample(` is 0, not 1); all three cases fail.
- Command that proves the ticket is written: `{TESTS} -tc="F17 13:*"` reporting 3 passed, `{TESTS} -tc="F17 07:*"`
  reporting 2 passed, then `{SYNTAX}` and `{ARGS}`.
- When the stage is present: `--bloom on` and all four pipelines final (the view pipeline too); then a requested level
  view always gets its pass.
- What the factory keeps from the stub: the first statement, the refusal `--bloom-dirt: cannot read <path>`.
- Stops: `PHOSPHOR_SOURCE_DIR` missing or the sampler declaration rejected; arithmetic missing from `bloom_math.h`; a
  `PostStageIO` member or the factory argument missing; an option refused; a validation message (step 5). The control
  results belong to the manifest rows of ticket 00b, not to a stop of this ticket.
