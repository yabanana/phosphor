```json plan-ticket
{
 "id": "52",
 "title": "Fused display pass: Post fused display under --post-chain fused, entered through the hook addFusedDisplay of the display-operator stage (rules, kernel file, hook body)",
 "epic": "F17.5",
 "kind": "integration",
 "roadmap": [
  "F17.5"
 ],
 "blocked_by": [
  {
   "id": "45",
   "why": "it declares the member PostDisplayOpsStage::addFusedDisplay and its protocol (rule R6), calls it from addToGraph and creates the stub post_f17_fused.cpp that this ticket replaces; the stage owns the look table texture the fused pass reads"
  },
  {
   "id": "51",
   "why": "postFusedDisplay, GPUFusedDisplayParams and postFusedCorruptFromName are defined there; the kernel adds no arithmetic"
  },
  {
   "id": "44",
   "why": "DisplayOpsPlan, displayOpsPlanBits and displayOpsCorruptMask of display_ops_rules.h"
  },
  {
   "id": "42",
   "why": "the kernel's table lookup copies the statements of post_grade, which call postLutPosition, postLutCell, postLutTetra, postLutBlend4 (the computed tetrahedral lookup of D11 as amended on 2026-12-17, (1)) and test the switch POST_GRADE_HARDWARE_TRILINEAR of grade_math.h"
  },
  {
   "id": "46",
   "why": "the display pass it changes is the consumer of the fused output (pre-exposed input, grain after the tone curve); the fused frame is comparable with the explicit one only after it"
  },
  {
   "id": "50",
   "why": "it commits the table tools/testdata/f17_fused_square17.cube that the smoke run loads"
  },
  {
   "id": "03a",
   "why": "the pass name f17::pass::kFusedDisplay, the option --post-chain and the corruption name fused-order"
  },
  {
   "id": "07a",
   "why": "PostStageIO (color, outputWidth, outputHeight, blocks, corrupt, fused) and the chain that rebuilds the graph when the stage version changes"
  },
  {
   "id": "09b",
   "why": "tools/f17_smoke.py runs the gate FUS-S1 at merge"
  },
  {
   "id": "09c",
   "why": "the launch-argument checker {ARGS} of step 4"
  },
  {
   "id": "02",
   "why": "its helper f17_add_doctest registers the ctest f17_52_doctest"
  },
  {
   "id": "07b",
   "why": "the smoke gate FUS-S1 starts the application: the chain must be inserted into the frame for the hook to run (conventions rule R9: a smoke's dependencies are explicit, not inherited through ticket 46)"
  },
  {
   "id": "08b",
   "why": "the smoke gate FUS-S1 runs on --post-fixture gamut-chart, whose pass that ticket adds"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [
  "D02",
  "D11",
  "D12",
  "D13",
  "D18"
 ],
 "lane": "fusion",
 "owns": [
  "src/renderer/post/display_fused_rules.h",
  "shaders/post_fused_display.metal",
  "src/platform/metal/post_f17_fused.cpp",
  "tests/f17/test_display_fused_rules.cpp",
  "tests/f17/52.cmake"
 ],
 "anchors": [
  {
   "file": "src/renderer/opaque_pyramid_rules.h",
   "find": "inline rg::TextureRef addOpaquePyramidPass(",
   "why": "the existing portable declaration of one compute pass with its transient and execute callback"
  },
  {
   "file": "src/platform/metal/known_cost_pass.cpp",
   "find": "const UploadRing::Slice constants = context_.frameUploads().allocate(sizeof(u32));",
   "why": "the existing parameter upload made inside an execute callback"
  },
  {
   "file": "shaders/decal_texture.h",
   "find": "struct DecalTextureFetch {",
   "why": "the existing MSL struct that wraps a texture and is passed as the template argument of a shared function"
  },
  {
   "file": "tests/f17/test_post_chain_sites.cpp",
   "find": "std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + \"/\" + relative, std::ios::binary);",
   "why": "the existing way a doctest reads source files to check call sites"
  },
  {
   "file": "src/platform/metal/pipeline_cache.h",
   "find": "[[nodiscard]] bool isFinal(pipe::PipelineHandle h) const { return registry_.isFinal(h); }",
   "why": "the query the hook uses before it declares the fused pass"
  },
  {
   "file": "src/platform/metal/pipeline_cache.h",
   "find": "[[nodiscard]] bool harvesting() const { return serializer_ != nullptr; }",
   "why": "in a harvest run the hook requests both fused kernels so that the pipeline script holds them"
  },
  {
   "file": "src/main.cpp",
   "find": "LOG_ERROR(\"Fatal: %s\", e.what());",
   "why": "the handler that turns a refused command line into exit status 1 and the line EXIT 1: the control of the smoke gate relies on it"
  }
 ],
 "tests": [
  {
   "id": "F17 52: no operator declares no pass",
   "level": "L1",
   "mutant": "ignore DisplayOpsPlan::any: an empty plan adds one pass named Post fused display and the graph has 2 passes instead of 1"
  },
  {
   "id": "F17 52: one pass carries the three operators",
   "level": "L1",
   "mutant": "add one pass per operator of the plan: with all three operators the graph has 4 passes instead of 2"
  },
  {
   "id": "F17 52: the fused pass reads the input and writes an output-sized RGBA16Float texture",
   "level": "L1",
   "mutant": "create the output with width / 2: the written texture is 1280 wide instead of 2560"
  },
  {
   "id": "F17 52: parameters carry the plan bits and both corruption words",
   "level": "L1",
   "mutant": "store opsCorrupt into fusedCorrupt: fusedDisplayParams for the name ca-swap has fusedCorrupt 1 instead of 0"
  },
  {
   "id": "F17 52: bytes written per frame",
   "level": "L1",
   "mutant": "count one texture per operator for the fused pass: fusedDisplayBytesWritten(3840, 2160) is 199065600 instead of 66355200"
  },
  {
   "id": "F17 52: the kernel selected follows the grade bit",
   "level": "L1",
   "mutant": "always return the kernel without a table: fusedDisplayKernel of a plan with the grade is post_fused_display instead of post_fused_display_grade"
  },
  {
   "id": "F17 52: shader and hook use the shared function and the engine paths",
   "level": "L1",
   "mutant": "inline the vignette multiply in the shader instead of calling postFusedDisplay: the string postFusedDisplay( is found 0 times instead of twice (second mutant: keep a trilinear lookup in FusedLut: lut.read( is found 8 times instead of 4 and postLutBlend4( 0 times instead of once)"
  }
 ],
 "gates": [
  {
   "id": "FUS-S1",
   "level": "L2",
   "metric": "smoke run with --post-chain fused, the three display operators on and the square table, judged by tools/f17_smoke.py: exit marker, API-validation log against the allowlist, pipeline failures",
   "threshold": "EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with --post-chain bogus, which the option table of ticket 03a refuses: the engine constructor throws, the log names --post-chain and the process ends with status 1 and the line EXIT 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "16", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "gamut-chart", "--chromatic-aberration", "0.5", "--vignette", "0.5", "--grade-lut", "tools/testdata/f17_fused_square17.cube", "--post-chain", "fused"],
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "16", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "gamut-chart", "--chromatic-aberration", "0.5", "--vignette", "0.5", "--grade-lut", "tools/testdata/f17_fused_square17.cube", "--post-chain", "bogus"],
   "control_expect_regex": "--post-chain",
   "expect_exit": 0,
   "expect_regex": "^EXIT 0$",
   "control_expect_exit": 1,
   "timeout": 600
  }
 ],
 "state": "reviewed",
 "shares": [
  "src/platform/metal/post_f17_fused.cpp"
 ]
}
```

## Objective
`--post-chain fused` replaces the passes `Post chromatic aberration`, `Post vignette` and `Post grade` by the single compute
pass `Post fused display`, whose kernel is one call of `postFusedDisplay` (ticket 51). `--post-chain explicit` stays the
default and the reference.

## Contracts
- Decision D13: the explicit chain is the reference; the fused kernel calls the same shared functions and becomes the default
  only by measurement (gate FUS-2, ticket 54b). This ticket changes no default.
- Conventions rule R6 (open item B2): the fused pass enters the frame through one function,
  `rg::TextureRef PostDisplayOpsStage::addFusedDisplay(rg::RenderGraph &graph, const PostStageIO &io)`, a private member
  declared by ticket 45 in `src/platform/metal/post_f17_display_ops.h` and defined in
  `src/platform/metal/post_f17_fused.cpp`. Ticket 45 creates that file as a stub that returns an invalid ref; this ticket
  replaces its content (hence the file is in `owns` and in `shares`) and edits no other file of ticket 45.
- The protocol of the hook, as ticket 45 states it and this ticket relies on: (1) `addToGraph` calls the hook exactly when
  `io.fused` is true, before it declares any pass; (2) a valid returned ref is the stage output and no explicit pass is
  added; an invalid ref means "not this frame" and the explicit passes are added; (3) every pipeline the hook requests is
  pushed into `fusedPipelines_`; (4) `version()` changes when the size of `fusedPipelines_` or the number of its final
  handles changes, so the chain rebuilds the graph when the fused pipeline becomes final; (5) `present` does not depend on
  the hook; (6) capture signal 28 is answered by the chain from the stage output. The hook may read the members
  `context_`, `pipelines_`, `plan_`, `lut_`, `lutSize_`, owns `fusedState_` (`std::shared_ptr<void>`) and
  `fusedPipelines_`, and touches no other member.
- Pass name: `f17::pass::kFusedDisplay` = "Post fused display" (ticket 03a). The plan and its bits: `DisplayOpsPlan`,
  `displayOpsPlanBits`, `displayOpsCorruptMask` of ticket 44. The grade is in the plan exactly when
  `GradeSettings::lutPath` is not empty (ticket 44; there is no `lutEnabled` setting).

**`src/renderer/post/display_fused_rules.h`** (portable, header-only, `inline`, `namespace phosphor`; includes
`renderer/post/display_ops_rules.h` and `renderer/post/display_fused.h`; model: the first anchor):
- `inline constexpr const char *kFusedDisplayKernel = "post_fused_display";`
  `inline constexpr const char *kFusedDisplayGradeKernel = "post_fused_display_grade";`
  `const char *fusedDisplayKernel(const DisplayOpsPlan &plan)` = the second when `plan.grade`, else the first.
- `rg::TextureRef addFusedDisplayPass(rg::RenderGraph &graph, const DisplayOpsPlan &plan, rg::TextureRef input, u32 width,
  u32 height, rg::ExecuteFn execute)`: when `!plan.any()` it adds nothing and returns `input`; otherwise one
  `rg::PassType::Compute` pass named `kFusedDisplay` whose setup does `b.read(input, rg::Usage::ShaderRead,
  rg::StageDispatch)`, `out = b.createTexture("Post fused display", {rg::Format::RGBA16Float, width, height})`,
  `out = b.write(out, rg::Usage::ShaderWrite, rg::StageDispatch)`, `b.setProfileShaders(fusedDisplayKernel(plan))`; no
  side effect; returns `out`.
- `GPUFusedDisplayParams fusedDisplayParams(const DisplayOpsPlan &plan, std::string_view corruptName)`: `planBits =
  displayOpsPlanBits(plan)`, `opsCorrupt = displayOpsCorruptMask(corruptName)`, `fusedCorrupt =
  postFusedCorruptFromName(corruptName)`, `pad = 0`.
- `u64 fusedDisplayBytesWritten(u32 width, u32 height)` = `width · height · 8`;
  `u64 explicitDisplayBytesWritten(const DisplayOpsPlan &plan, u32 width, u32 height)` = that times the number of operators
  of the plan (rule O1: `python3 -I -c "print(3840*2160*8, 3*3840*2160*8)"` → `66355200 199065600`).

**`shaders/post_fused_display.metal`**: the first lines of ticket 05, in this order: `#include <metal_stdlib>`,
`#include "renderer/post/post_prelude.h"`, `#include "renderer/post/post_common_math.h"`, then the file's own header
`#include "renderer/post/display_fused.h"` (which includes `grade_math.h` and `lens_effects_math.h`), then
`using namespace metal; using namespace phosphor;`; one sampler at file scope,
`constexpr sampler kFusedLinear(filter::linear, address::clamp_to_edge);` (the form `shaders/post_display_ops.metal` of
ticket 45 uses). It defines (model: the third anchor)
- `struct FusedSource { texture2d<float> texture; … }`: `read(x, y)` = `texture.read(uint2(x, y))`; `sampleLinear(u, v)` =
  `texture.sample(kFusedLinear, float2(u, v))`;
- `struct FusedLut { texture3d<float> lut; … }`: `lookup(u, corrupt)` = the lookup of the kernel `post_grade` of ticket 45,
  statement for statement (decision D11 as amended on 2026-12-17, (1): tetrahedral, computed in the kernel), with
  `n = uint(lut.get_width())`: under `#if POST_GRADE_HARDWARE_TRILINEAR == 0` the three cells
  `cx = postLutCell(postLutPosition(u.x, n, corrupt), n)` (and `cy`, `cz`), `i0 = uint3(uint(cx.x), uint(cy.x),
  uint(cz.x))`, `PostLutTetra t = postLutTetra(float3(cx.y, cy.y, cz.y));`, and `postLutBlend4` of the four
  `lut.read(…).rgb` at `i0`, `i0 + uint3(t.offset1)`, `i0 + uint3(t.offset2)`, `i0 + uint3(1, 1, 1)` with `t.weight`;
  under `#else` `lut.sample(kFusedLinear, float3(postLutCoord(postLutPosition(u.x, n, corrupt), n), …)).rgb`. These are
  the statements of `post_grade` as ticket 45 states them; the merged kernel is the source (step 2). The switch is the
  one definition of `grade_math.h` (ticket 42); this file defines no switch of its own, so when spike S1 changes its
  value both kernels follow;
- `struct FusedNoLut { … }`: `lookup(u, corrupt)` returns `u` (never called: the plan bit is clear).

Two kernels, each with `uint2 pixel [[thread_position_in_grid]]`, `constant GPUDisplayOpsParams &p [[buffer(0)]]`,
`constant GPUFusedDisplayParams &f [[buffer(1)]]`, `texture2d<float> input [[texture(0)]]`,
`texture2d<float, access::write> output [[texture(1)]]`, as first statement
`if (pixel.x >= output.get_width() || pixel.y >= output.get_height()) return;`, and one statement
`output.write(postFusedDisplay(FusedSource{input}, <lut>, pixel.x, pixel.y, float2(output.get_width(),
output.get_height()), p, f), pixel);`: `post_fused_display` (no third texture, `FusedNoLut{}`; used when the plan has no
grade) and `post_fused_display_grade` (`texture3d<float> lut [[texture(2)]]`, `FusedLut{lut}`). Two kernels and not one, so
that a run without a table binds no 3D texture.

**`src/platform/metal/post_f17_fused.cpp`** (replaces the stub of ticket 45; includes
`platform/metal/post_f17_display_ops.h` and `renderer/post/display_fused_rules.h`). A file-local
`struct FusedState { pipe::PipelineHandle handle; MTL4::ArgumentTable *table = nullptr; const PostFrameBlocks *blocks =
nullptr; GPUFusedDisplayParams params{}; rg::TextureRef input, output; u32 width = 0, height = 0; };` and the one member
function:
1. `if (!plan_.any()) return {};`
2. First call (`fusedState_` empty): create the state with
   `fusedState_ = std::shared_ptr<void>(state, [](void *p) { auto *s = static_cast<FusedState *>(p); if (s->table)
   s->table->release(); delete s; });` request the pipeline of `fusedDisplayKernel(plan_)` with a description built like
   the explicit kernels of ticket 45 (`d.kind = pipe::PipelineKind::Compute; d.label = <kernel name>; d.functions =
   {<kernel name>, "", ""};`), keep its handle in the state and push it into `fusedPipelines_`; when
   `pipelines_.harvesting()` (sixth anchor) request the other kernel too and push its handle as well; create one argument
   table with `setMaxBufferBindCount(2)` and `setMaxTextureBindCount(3)` the way ticket 45 creates its tables; return `{}`.
3. Later calls: `if (!pipelines_.isFinal(state->handle)) return {};` (fifth anchor). Otherwise store `state->blocks =
   io.blocks` (the pointer), `state->params = fusedDisplayParams(plan_, io.corrupt)`, `state->input = io.color`, the two
   sizes; `state->output = addFusedDisplayPass(graph, plan_, io.color, io.outputWidth, io.outputHeight, callback)`; return
   `state->output`.
4. The callback `[this, state](rg::PassContext &ctx)` (encoding; `state` is the raw pointer, which lives as long as the
   stage): the two textures `static_cast<MTL::Texture *>(ctx.texture(ref))` and `pipelines_.compute(state->handle)`; when
   one of them is null, or the plan has the grade and `lut_` is null, throw
   `std::runtime_error("F17 fused display: a texture or pipeline is missing")`; upload `state->params` through
   `context_.frameUploads().allocate(sizeof(GPUFusedDisplayParams))` (second anchor); `table->setAddress(
   state->blocks->displayOps, 0)` (read through the pointer now, while encoding), `table->setAddress(<slice>.gpu, 1)`,
   textures 0 and 1 and, with the grade, `table->setTexture(lut_->gpuResourceID(), 2)`; `setComputePipelineState`,
   `setArgumentTable` and exactly one
   `dispatchThreadgroups(MTL::Size::Make((w + 15) / 16, (h + 15) / 16, 1), MTL::Size::Make(16, 16, 1))`.

No buffer, texture or pipeline is created outside `context_.frameUploads()` and `PipelineCache::request`. The frames before
the fused pipeline is final run the explicit passes (the chain is never empty), so a measured or compared run needs a
warm-up or `--pipeline-sync` plus at least one frame before its capture (the keys of ticket 53 state theirs).

**Unverified until the device** (each with the run that verifies it): that the argument table created at the first call
does not count as a GPU allocation of a measured frame (the keys of ticket 53 check `gpu_allocations` 0 after a warm-up);
that a kernel declaring `texture3d<float>` with four `read` calls builds and runs (gate GRD-S1 of ticket 45 is the first
run with a 3D texture, FUS-S1 the first with this kernel); that the unit `Post fused display` appears in the report and the
three operator units do not (keys of ticket 53, gate FUS-1; the smoke FUS-S1 proves only that both pipelines build
and that sixteen frames end without a validation message: it cannot tell whether the fused pass or the explicit fallback
drew them). A harvest run reaches the hook only with `--post-chain fused`
and at least one display operator on: ticket 92 needs such a run in its table (request in the resolution note of this
lane).

## Steps
### Step 1 — Rules stubs and the seven cases (red)
- **Do:** Write `src/renderer/post/display_fused_rules.h` with the two kernel names and four stubs: `fusedDisplayKernel`
  returns `""`, `addFusedDisplayPass` adds nothing and returns an invalid ref `{}` (NOT `input`), `fusedDisplayParams`
  returns `GPUFusedDisplayParams{}`, the two byte functions return 0. Write `shaders/post_fused_display.metal` with the
  includes and two kernels that only do the bounds check and `output.write(input.read(pixel), pixel)` (with the table
  texture declared and unused in the second). Write `tests/f17/test_display_fused_rules.cpp` (seven cases) and
  `tests/f17/52.cmake` with `f17_add_doctest(52 test_display_fused_rules.cpp)`. The graph cases import one texture
  `Test display input` (RGBA16Float, 2560 × 1440) with `importTexture("Test display input", desc,
  rg::ImportContentsDefined | rg::ImportPerFrame)` (both flags: `RenderGraph::addRead` in
  `src/rendergraph/render_graph.cpp` refuses a read of an import without `ImportContentsDefined` with the error `read
  before anything wrote it`, and `rg::compile(graph).ok` is then false in every case; no producer pass is added, so the
  pass counts of the cases are those of this ticket and of the consumer alone), call `addFusedDisplayPass` with an empty callback, add one pass
  `Test display consumer` that reads the returned ref (when it is valid) and has a side effect, and inspect
  `graph.passes()`, `graph.resources()` and `rg::compile(graph).ok`; the expected name is the typed string
  `Post fused display`; the first case also requires the returned ref to equal the input. The sites case reads
  `shaders/post_fused_display.metal` and `src/platform/metal/post_f17_fused.cpp` (fourth anchor) and requires: in the
  shader `postFusedDisplay(` twice, `#include "renderer/post/display_fused.h"` once, `#define` zero times, none of
  `postVignetteFactor(`, `postGradeShape3(`, and the lookup counts of ticket 45's `post_grade` (request of the grading
  lane, round 2): `postLutTetra(` once, `postLutBlend4(` once, `postLutBlend8(` never, `lut.read(` 4 times, `lut.sample(`
  once (the `#else` branch); in the hook file `addFusedDisplayPass(` once, `fusedPipelines_.push_back(` at
  least once, `dispatchThreadgroups(` once, none of `newTexture(`, `newBuffer(`, `MTL4::Compiler`, and none of the member
  names `handles_`, `tables_`, `refs_`, `blocks_`, `corrupt_` (the members of ticket 45 the hook must not touch).
- **Red:** `{TESTS} -tc="F17 52:*"` reports `test cases: 7 | 0 passed | 7 failed` (first: the empty plan returns an
  invalid ref where the input is expected; the sites case finds `postFusedDisplay(` 0 times and, in the stub of ticket
  45, `addFusedDisplayPass(` 0 times).
- **Green:** the red run above, recorded before any body is written.
- **Stop if:** `DisplayOpsPlan` or `displayOpsPlanBits` of ticket 44 differs from Contracts; or
  `src/platform/metal/post_f17_fused.cpp` does not exist (ticket 45 is not merged: the hook cannot be entered).

### Step 2 — Rules and kernel file
- **Do:** Write the bodies of `display_fused_rules.h` and the kernels of `shaders/post_fused_display.metal` as in Contracts.
  Copy the lookup statements of the merged kernel `post_grade` (ticket 45) into `FusedLut::lookup`; where they differ from
  the statements quoted in Contracts, the merged kernel wins, and each difference is named in the hand-off.
- **Green:** `{TESTS} -tc="F17 52:*"` reports `test cases: 7 | 6 passed | 1 failed` (the sites case still fails on the hook
  file). The writer build compiles the shader (on macOS every build compiles every `shaders/*.metal`, conventions rule R9):
  quote its result.
- **Stop if:** `grade_math.h` does not define `POST_GRADE_HARDWARE_TRILINEAR`, `PostLutTetra`, `postLutTetra` or
  `postLutBlend4` (ticket 42 is not merged as amended: the two kernels could not share one lookup).

### Step 3 — The hook body
- **Do:** Replace the content of `src/platform/metal/post_f17_fused.cpp` as in Contracts.
- **Green:** `{TESTS} -tc="F17 52:*"` reports `test cases: 7 | 7 passed | 0 failed`; `{SYNTAX}` passes;
  `{TESTS} -tc="F17 45:*"` still reports `5 passed` (ctest `f17_45_doctest`: its hook case counts
  `PostDisplayOpsStage::addFusedDisplay(` once in the replaced file; this ticket does not edit the test of ticket 45).
- **Stop if:** the class of ticket 45 lacks `addFusedDisplay`, `fusedState_`, `fusedPipelines_`, `plan_`, `lut_`,
  `pipelines_` or `context_` under these names (report the names found; do not edit `post_f17_display_ops.h`); or
  `PostStageIO` lacks `fused`, `corrupt`, `blocks`, `color`, `outputWidth` or `outputHeight`.

### Step 4 — Launch arguments and smoke on the device
- **Do:** `{PY} tools/f17_smoke.py plan --ticket 52 --argv-json build/f17-args/52.json`, `{ARGS} build/f17-args/52.json`;
  orchestrator at merge: `{PY} tools/f17_smoke.py run --ticket 52 --wait-lock`.
- **Green:** `ACCEPT FUS-S1`; at merge `pass FUS-S1` and `SMOKE PASS`. That the report holds the unit
  `Post fused display` and none of the three operator units is checked by the keys of ticket 53 in gate FUS-1.
- **Stop if:** the validation layer reports a missing binding for texture 2 of `post_fused_display` (the kernel without a
  table must not declare it); or the log holds `F17 fused display: a texture or pipeline is missing`.

## Done when
ctest `f17_52_doctest` passes (`{TESTS} -tc="F17 52:*"` → `test cases: 7 | 7 passed | 0 failed`), ctest `f17_45_doctest`
still passes on the replaced hook file, `{SYNTAX}` and `{ARGS}` → exit 0 (writer, L1). Orchestrator, L2: `SMOKE PASS` for ticket 52 (gate FUS-S1; its control is run with the manifest row
of ticket 00b). `--post-chain` still defaults to `explicit`.

## Out of scope
Changing the default chain mode (decided by ticket 54b; the change itself is a follow-up that reopens ticket 03a and the
baselines of ticket 01). Any edit of `post_f17_display_ops.h` or `post_f17_display_ops.cpp` (ticket 45). Fusing depth of
field, motion blur or bloom (they are not pure per-pixel operators). The equivalence and cost keys (ticket 53).

## Cold-read answer key
- Files touched: the five files of `owns`; `src/platform/metal/post_f17_fused.cpp` exists already as the stub of ticket 45
  and is replaced.
- First red test: `F17 52: no operator declares no pass`, failing by value against the stub (an invalid ref where the input
  is expected); the red run reports 7 failed of 7.
- Command that proves the ticket is written: `{TESTS} -tc="F17 52:*"` reporting 7 passed, then `{SYNTAX}` and `{ARGS}`.
- How the fused pass enters the frame: through `PostDisplayOpsStage::addFusedDisplay` only (rule R6); no file of ticket 45
  is edited.
- Which lookup the fused kernel computes: the statements of `post_grade` copied (tetrahedral, four reads, D11 (1)).
- Stops: `DisplayOpsPlan` differs; the stub file is missing; the switch or the tetrahedral functions are not defined by
  `grade_math.h`; a member or a
  `PostStageIO` field is missing; a missing-binding message for the kernel without a table.
