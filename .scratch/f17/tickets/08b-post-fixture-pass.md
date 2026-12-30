```json plan-ticket
{
 "id": "08b",
 "title": "The Post fixture pass: with --post-fixture the chain input, depth and motion come from the fixture kernel",
 "epic": "F17.0",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "07",
   "why": "it declares PostStage, PostStageIO with the fixtureOut hook and makePostFixtureStage(MetalContext &, PipelineCache &, const PostSettings &), and creates the stub file src/platform/metal/post_f17_fixture.cpp that this ticket replaces"
  },
  {
   "id": "07a",
   "why": "the chain host calls the fixture stage first with io.fixtureOut set and hands its outputs to the later stages; without the host the stage is never called"
  },
  {
   "id": "07b",
   "why": "the device runs need the chain in the frame and the capture of signal post-input at the output size, both wired by ticket 07b"
  },
  {
   "id": "08a",
   "why": "the pass runs the kernel post_fixture and fills GPUPostFixtureParams of post_fixtures.h; the six ids are asserted against the option enum"
  },
  {
   "id": "03a",
   "why": "PostFixture with ImpulseSweep, f17::corrupt::kFixtureShift, f17::pass::kFixture and the refusals the smoke controls use (rows 10 and 11 of its section E)"
  },
  {
   "id": "09f",
   "why": "the argv of gate CHN-10 are the six runner keys chain-fixture-<f> and their evaluator, which ticket 09f owns"
  },
  {
   "id": "02",
   "why": "08b.cmake registers its test through the helper f17_add_doctest that ticket 02 adds"
  },
  {
   "id": "09b",
   "why": "tools/f17_smoke.py runs the gates CHN-S4 and CHN-S5 at the merge of this ticket and starts the targeted update of ticket 92b (row fixture)"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [
  "D15",
  "D19"
 ],
 "lane": "foundation",
 "owns": [
  "src/platform/metal/post_f17_fixture.cpp",
  "src/renderer/post/post_fixture_rules.h",
  "tests/f17/test_post_fixture_rules.cpp",
  "tests/f17/08b.cmake"
 ],
 "shares": [
  "src/platform/metal/post_f17_fixture.cpp"
 ],
 "anchors": [
  {
   "file": "src/renderer/opaque_depth_copy_rules.h",
   "find": "copied = b.createTexture(\"Opaque depth copy\", {rg::Format::R32Float, width, height});",
   "why": "the model of a portable pass declaration that creates a transient texture and takes the execution callback from the Metal side"
  },
  {
   "file": "src/platform/metal/opaque_depth_copy.cpp",
   "find": "table_ = context_.device()->newArgumentTable(d, &error);",
   "why": "the exact calls that create an argument table"
  },
  {
   "file": "src/platform/metal/opaque_depth_copy.cpp",
   "find": "enc->setArgumentTable(table_);",
   "why": "the exact encode sequence of a compute pass"
  },
  {
   "file": "src/platform/metal/known_cost_pass.cpp",
   "find": "const UploadRing::Slice constants = context_.frameUploads().allocate(sizeof(u32));",
   "why": "a parameter block allocated from the per-frame upload ring inside the execution callback"
  },
  {
   "file": "src/platform/metal/visibility_renderer.cpp",
   "find": "rg::Format::RG16Float,   rg::Format::R8Unorm};",
   "why": "the format of the scene texture Motion pixels (RG16Float), which the fixture motion matches"
  },
  {
   "file": "tests/f17/test_post_chain_sites.cpp",
   "find": "std::string readSource(const std::string &relative) {",
   "why": "how a doctest reads a source file through PHOSPHOR_SOURCE_DIR"
  }
 ],
 "tests": [
  {
   "id": "F17 08b: the plan is present only with a fixture and a final pipeline",
   "level": "L1",
   "mutant": "take the dispatch grid from the output size only: with output 1280x720 and render 1600x900 gridWidth is 1280 instead of 1600"
  },
  {
   "id": "F17 08b: the corruption name sets the shift flag",
   "level": "L1",
   "mutant": "compare the name with \"shift\": flags stay 0 for fixture-shift instead of POST_FIXTURE_FLAG_SHIFT"
  },
  {
   "id": "F17 08b: the pass declaration",
   "level": "L1",
   "mutant": "create the depth texture at the output size: 1280x720 instead of 960x540"
  },
  {
   "id": "F17 08b: the parameter block",
   "level": "L1",
   "mutant": "write the flags into pad0: flags is 0 instead of 1 for a plan with the shift flag"
  },
  {
   "id": "F17 08b: the fixture ids of the option and of the kernel are the same numbers",
   "level": "L1",
   "mutant": "pass the enumerator index plus one as the kernel id: the plan of PostFixture::ImpulseSweep holds fixture 7 instead of 6"
  },
  {
   "id": "F17 08b: the host declares its pass through the rules and allocates from the engine",
   "level": "L1",
   "mutant": "leave the stub of ticket 07 in place: the count of 'addPostFixturePass(' in post_f17_fixture.cpp is 0 instead of 1; or bind the motion texture at index 1 and the depth texture at index 2: the count of 'table_->setTexture(depth->gpuResourceID(), 1);' is 0 instead of 1; or fetch the swapped graph textures, 'auto *depth = static_cast<MTL::Texture *>(ctx.texture(refs_.motion));' and the converse: the count of 'auto *depth = static_cast<MTL::Texture *>(ctx.texture(refs_.depth));' is 0 instead of 1; or hand the chain '*io.fixtureOut = {refs_.motion, refs_.depth, refs_.unitExposure};': the count of the section-B hand-over literal is 0 instead of 1"
  },
  {
   "id": "F17 08b: Metal syntax check of the fixture stage",
   "level": "L0",
   "mutant": "bind the parameter block with setBytes, a call Metal 4 argument tables do not have: the check stops with an error that names setBytes"
  }
 ],
 "gates": [
  {
   "id": "CHN-S4",
   "level": "L2",
   "metric": "smoke run with --post-fixture impulse and a linear capture of post-input at frame 0, judged by tools/f17_smoke.py: exit marker, API-validation log against the allowlist, pipeline failures; the manifest row also requires the log line the fixture stage prints when it adds the pass Post fixture to the graph (without it the run would be green on the fallback of ticket 06, the pre-exposed real scene)",
   "threshold": "EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with --post-reference lens:4, which ticket 03a refuses together with a fixture (row 11 of its section E, open item F8): the log names --post-reference and --post-fixture and the process ends with status 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "impulse", "--capture-linear", "{OUT}/impulse.pfm", "--capture-linear-frame", "0", "--capture-linear-signal", "post-input"],
   "expect_exit": 0,
   "expect_regex": "F17 fixture: pass added \\(fixture 1,",
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "impulse", "--post-reference", "lens:4", "--capture-linear", "{OUT}/impulse.pfm", "--capture-linear-frame", "0", "--capture-linear-signal", "post-input"],
   "control_expect_exit": 1,
   "control_expect_regex": "--post-reference",
   "timeout": 600
  },
  {
   "id": "CHN-S5",
   "level": "L2",
   "metric": "smoke run with --post-fixture motion-bars through the temporal scaler at render scale 0.75 (render size smaller than output size), judged by tools/f17_smoke.py; the manifest row also requires the log line of the fixture stage with the two sizes",
   "threshold": "EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with --post-scene dof-pane, which ticket 03a refuses together with a fixture (row 10 of its section E): the log names --post-scene and the process ends with status 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "temporal", "--render-scale", "0.75", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "motion-bars"],
   "expect_exit": 0,
   "expect_regex": "F17 fixture: pass added \\(fixture 4, output 1280x720, render 960x540\\)",
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "temporal", "--render-scale", "0.75", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "motion-bars", "--post-scene", "dof-pane"],
   "control_expect_exit": 1,
   "control_expect_regex": "--post-scene",
   "timeout": 600
  },
  {
   "id": "CHN-10",
   "level": "L3",
   "metric": "for each of the six fixtures at 1280x720 (runner keys chain-fixture-<f> of ticket 09f): pixels of the linear capture post-input of frame 0 with a component that is neither the nearest half value nor the half value toward zero of the image fixture(name, 1280, 720) of tools/f17_fixtures.py (ticket 08d, an implementation independent of the engine)",
   "threshold": "0 px in each of the six fixtures (impulse, edge, focus-chart, motion-bars and impulse-sweep are exact in half precision; for gamut-chart the bound is the set of two admitted half values per component, computed by evaluate_fixture of ticket 09f)",
   "threshold_value": 0,
   "control": "the runner control fixture-shift of every key (the same run with --debug-post-corrupt fixture-shift: the pattern is evaluated one pixel to the right): at least one pixel differs in each fixture, so the evaluator fails on every control folder; the control command reads the record of key chain-fixture-edge",
   "argv": ["{NPY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/CHN-10", "--only", "chain-fixture-impulse", "--only", "chain-fixture-edge", "--only", "chain-fixture-focus-chart", "--only", "chain-fixture-motion-bars", "--only", "chain-fixture-gamut-chart", "--only", "chain-fixture-impulse-sweep", "--wait-lock"],
   "expect_exit": 0,
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/CHN-10", "--key", "chain-fixture-edge", "--control", "fixture-shift"],
   "control_expect_exit": 1,
   "timeout": 3600
  }
 ],
 "state": "reviewed"
}
```

## Objective
With `--post-fixture <name>` the chain runs on a known input: one pass, `Post fixture`, writes the fixture colour as the chain
input and the fixture depth and motion in place of the scene's, so that an effect can be measured against a reference
without a scene.

## Contracts
Decision D15 (first tier of references: analytic fixtures); D19 (owner: two smoke runs at the merge). Rules R1, R3 and R7 of
`.scratch/f17/conventions.md`: the factory takes the settings of the run, the corruption name is `fixture-shift` of the
closed list, the sixth fixture is `impulse-sweep`.

**What replaces what.** In fixture mode `planPostChain` (ticket 06) sets `fixturePass` and clears `preExposurePass`: the fixture
colour is the pre-exposed chain input with exposure 1, and `Post pre-exposure` does not exist. `PostChain::addToGraph`
(ticket 07a) calls this stage first with `io.fixtureOut` set, then gives every later stage the fixture colour as `io.color`,
the fixture depth as `io.depth`, the fixture motion as `io.motion` and the fixture's unit exposure as `io.exposure`, and
returns that unit exposure for `Display tone map`. The `Exposure` passes still meter the real scene (D03); their result is
not used by the display while the fixture is on.

**How a stage reads depth, so that scene depth and fixture depth are interchangeable** (the contract of ticket 07, restated
because this ticket supplies the second kind):
- in MSL the depth is a `texture2d<float, access::read>`, read with `.read(pixel).x` at an integer **render** pixel; never a
  `depth2d`, never a sampler. The scene depth is Depth32Float, the fixture depth is R32Float; both hold `nearPlane / distance`
  with 0 at infinity;
- the valid region is `GPUPostChainParams::renderWidth × renderHeight` at the top-left. The scene texture may be larger, the
  fixture textures have exactly that size: a stage never calls `get_width()` or `get_height()` on depth or motion;
- motion is read the same way (`.read(pixel).xy`); the fixture motion has the format of the scene's `Motion pixels`,
  RG16Float (anchor in `visibility_renderer.cpp`).

**Departure from the assignment (open item E16), kept:** no `src/platform/metal/post_f17_fixture.h` is written. The class is private to
the `.cpp` (as in every stage file) and its factory is declared by `post_f17_chain.h`; the portable half lives in
`src/renderer/post/post_fixture_rules.h` so that it is tested on the CPU (the F16 split of `conventions.md`).

### A. `src/renderer/post/post_fixture_rules.h` (C++ only, header-only, `inline`, `namespace phosphor`, no Metal header)
Includes `renderer/f17_names.h`, `renderer/post/post_fixtures.h`, `rendergraph/render_graph.h`, `<algorithm>`, `<string_view>`.
```
static_assert(u32(PostFixture::None) == POST_FIXTURE_NONE && u32(PostFixture::Impulse) == POST_FIXTURE_IMPULSE &&
              u32(PostFixture::Edge) == POST_FIXTURE_EDGE && u32(PostFixture::FocusChart) == POST_FIXTURE_FOCUS_CHART &&
              u32(PostFixture::MotionBars) == POST_FIXTURE_MOTION_BARS && u32(PostFixture::GamutChart) == POST_FIXTURE_GAMUT_CHART &&
              u32(PostFixture::ImpulseSweep) == POST_FIXTURE_IMPULSE_SWEEP,
              "the option enum of ticket 03a and the kernel ids of ticket 08a are the same numbers");

struct PostFixturePlan {
    bool present = false;
    u32 fixture = 0, flags = 0;
    u32 outputWidth = 0, outputHeight = 0, renderWidth = 0, renderHeight = 0;
    u32 gridWidth = 0, gridHeight = 0;       // the dispatch grid: the larger of the two sizes on each axis
    bool operator==(const PostFixturePlan&) const = default;
};
PostFixturePlan postFixturePlan(PostFixture fixture, std::string_view corrupt, bool pipelineFinal,
                                u32 outputWidth, u32 outputHeight, u32 renderWidth, u32 renderHeight);
GPUPostFixtureParams postFixtureParams(const PostFixturePlan& plan);
struct PostFixtureGraph { rg::TextureRef color, depth, motion, unitExposure; };
PostFixtureGraph addPostFixturePass(rg::RenderGraph& graph, const PostFixturePlan& plan, rg::ExecuteFn execute);
```
- `postFixturePlan`: `present = fixture != PostFixture::None && pipelineFinal && outputWidth > 0 && outputHeight > 0 &&
  renderWidth > 0 && renderHeight > 0`. When not present it returns `PostFixturePlan{}`. Otherwise `fixture = u32(fixture)`;
  `flags = POST_FIXTURE_FLAG_SHIFT` when `corrupt == f17::corrupt::kFixtureShift` (the name `fixture-shift`), else 0; the four
  sizes as given; `gridWidth = std::max(outputWidth, renderWidth)`, `gridHeight = std::max(outputHeight, renderHeight)`.
- `postFixtureParams(plan)` = `{plan.fixture, plan.flags, 0, 0}`.
- `addPostFixturePass`: adds nothing and returns four invalid refs when `!plan.present`. Otherwise exactly one pass:
  `graph.addPass(std::string(f17::pass::kFixture), rg::PassType::Compute, setup, std::move(execute))`; the setup creates and
  writes, in this order, each with `b.write(ref, rg::Usage::ShaderWrite, rg::StageDispatch)`:

  | texture name | description |
  |---|---|
  | `Post fixture colour` | `{rg::Format::RGBA16Float, plan.outputWidth, plan.outputHeight}` |
  | `Post fixture depth` | `{rg::Format::R32Float, plan.renderWidth, plan.renderHeight}` |
  | `Post fixture motion` | `{rg::Format::RG16Float, plan.renderWidth, plan.renderHeight}` |
  | `Post fixture unit exposure` | `{rg::Format::R16Float, 1, 1}` |

  then `b.setProfileShaders("post_fixture")`. The pass reads nothing. It sets no side effect: its outputs are read by the
  stages or by `Display tone map`.

### B. `src/platform/metal/post_f17_fixture.cpp` (replaces the stub of ticket 07)
The factory keeps its signature, `std::unique_ptr<PostStage> makePostFixtureStage(MetalContext &context, PipelineCache
&pipelines, const PostSettings &)` (rule R1); the fixture stage reads no setting and loads no file, so the third parameter
stays unnamed.
One `final` class in an anonymous namespace deriving from `PostStage`, members `MetalContext &context_`, `PipelineCache
&pipelines_`, `pipe::PipelineHandle pipeline_`, `MTL4::ArgumentTable *table_`, `PostFixturePlan plan_`, `PostFixtureGraph
refs_`.
- Constructor: requests the pipeline (`pipe::PipelineDesc d; d.kind = pipe::PipelineKind::Compute; d.label = "post_fixture";
  d.functions = {"post_fixture", "", ""};` then `pipelines_.request(d)`); creates one argument table with the calls of the
  second anchor, `setMaxBufferBindCount(2)`, `setMaxTextureBindCount(4)`, label `F17 fixture arguments`; a null table throws
  `std::runtime_error("F17 fixture: argument table creation failed")`.
- Destructor: `context_.waitIdle();` then `table_->release();`.
- `present(settings)`: `pipelines_.isFinal(pipeline_)` (the chain constructs this stage only when a fixture is requested).
- `version()`: 1 when the pipeline is final, else 0.
- `addToGraph(graph, io)`: `io.fixtureOut == nullptr` throws `std::logic_error("F17 fixture: called without the fixture output
  hook")`. `plan_ = postFixturePlan(io.fixture, io.corrupt, true, io.outputWidth, io.outputHeight, io.renderWidth,
  io.renderHeight)`; `refs_ = addPostFixturePass(graph, plan_, [this, blocks = io.blocks](rg::PassContext &ctx) { encode(ctx,
  blocks); })`; `*io.fixtureOut = {refs_.depth, refs_.motion, refs_.unitExposure};` (this literal, one line: the order of
  `PostFixtureOutputs { depth, motion, unitExposure }`, ticket 07 item 11; case 6 counts it); returns `refs_.color`. The first
  time a call adds the pass (member `bool announced_ = false;`) it prints one line,
  `LOG_INFO("F17 fixture: pass added (fixture %u, output %ux%u, render %ux%u)", plan_.fixture, plan_.outputWidth,
  plan_.outputHeight, plan_.renderWidth, plan_.renderHeight);` — the only evidence in a log that the pass was in the graph:
  a fixture that is requested but not ready falls back to the pre-exposure pass on the real scene (ticket 06), and that run
  writes a valid capture of signal 21 too. Gates CHN-S4 and CHN-S5 require the line (`expect_regex`).
- `encode(ctx, blocks)`: the four textures, written literally with these local names, one per line (case 6 counts these
  four lines and the bind lines below):
  `auto *colour = static_cast<MTL::Texture *>(ctx.texture(refs_.color));`,
  `auto *depth = static_cast<MTL::Texture *>(ctx.texture(refs_.depth));`,
  `auto *motion = static_cast<MTL::Texture *>(ctx.texture(refs_.motion));`,
  `auto *unitExposure = static_cast<MTL::Texture *>(ctx.texture(refs_.unitExposure));`, and
  `pipelines_.compute(pipeline_)`; any null →
  `std::runtime_error("F17 fixture: missing texture or pipeline")`.
  `const UploadRing::Slice s = context_.frameUploads().allocate(sizeof(GPUPostFixtureParams));` filled by `std::memcpy` from
  `postFixtureParams(plan_)`. Then the six bind statements, literally, one per line — the indices are those of the kernel
  parameters of ticket 08a section B (`[[buffer(0)]]` chain, `[[buffer(1)]]` params, `[[texture(0…3)]]` colour, depth,
  motion, unit exposure), which case 11 of 08a counts on the shader side:
  `table_->setAddress(blocks->chain, 0);` (the `GPUPostChainParams` of this frame), `table_->setAddress(s.gpu, 1);`,
  `table_->setTexture(colour->gpuResourceID(), 0);`, `table_->setTexture(depth->gpuResourceID(), 1);`,
  `table_->setTexture(motion->gpuResourceID(), 2);`, `table_->setTexture(unitExposure->gpuResourceID(), 3);`
  (the form of `opaque_depth_copy.cpp`, whose encode binds `table_->setTexture(depth->gpuResourceID(), 0);`). On the
  compute encoder `setComputePipelineState`, `setArgumentTable(table_)` and exactly one
  `dispatchThreadgroups(MTL::Size::Make((plan_.gridWidth + 15) / 16, (plan_.gridHeight + 15) / 16, 1), MTL::Size::Make(16, 16,
  1))`.
- `captureSource(signal)`: an invalid ref for every signal (signal 21 is the chain input, answered by the chain; it is the
  fixture colour when the fixture pass is present).
- No string of the file starts with `Post ` and the file never calls `addPass`, `newTexture`, `newBuffer` or an
  `MTL4::Compiler`.

### C. Tests (`tests/f17/test_post_fixture_rules.cpp`)
1. plan: `(None, "", true, 1280, 720, 960, 540)` → `PostFixturePlan{}`; `(Impulse, "", false, …)` → `PostFixturePlan{}`;
   `(Impulse, "", true, 1280, 720, 960, 540)` → present, fixture 1, flags 0, the four sizes, grid 1280 × 720;
   `(Impulse, "", true, 1280, 720, 1600, 900)` → grid 1600 × 900; `(Impulse, "", true, 1280, 720, 0, 540)` → `PostFixturePlan{}`.
2. flag: corrupt `"fixture-shift"` → `flags == POST_FIXTURE_FLAG_SHIFT`; `""` and `"identity-offset"` → 0.
3. declaration: on an `rg::RenderGraph`, with the present plan of case 1 (render 960 × 540) and an empty `rg::ExecuteFn`:
   `g.passes().size()` grows by 1; the pass has `name == "Post fixture"` (typed in the test), `type == rg::PassType::Compute`,
   0 reads, 4 writes, each `rg::Usage::ShaderWrite` with `stages == rg::StageDispatch`; the four resources have the names
   and descriptions of the table of section A (colour 1280 × 720 RGBA16Float, depth 960 × 540 R32Float, motion 960 × 540
   RG16Float, unit exposure 1 × 1 R16Float); `profileShaders` holds `post_fixture`. With `PostFixturePlan{}`: no pass, four
   invalid refs.
4. block: for the plan of `(FocusChart, "fixture-shift", true, 1280, 720, 1280, 720)`: `fixture == 3`, `flags == 1`,
   `pad0 == 0`, `pad1 == 0`.
5. ids: the plans of `Impulse`, `Edge`, `FocusChart`, `MotionBars`, `GamutChart`, `ImpulseSweep` hold `fixture` 1, 2, 3, 4,
   5, 6.
6. sites — in `src/platform/metal/post_f17_fixture.cpp` (read as at the last anchor; `REQUIRE` a non-empty text):
   `addPostFixturePass(` 1, `"post_fixture"` 2 (label and function), `dispatchThreadgroups(` 1, `frameUploads().allocate(` 1;
   `"F17 fixture: pass added (fixture %u, output %ux%u, render %ux%u)"` 1;
   the six bind statements of section B, each 1: `table_->setAddress(blocks->chain, 0);`, `table_->setAddress(s.gpu, 1);`,
   `table_->setTexture(colour->gpuResourceID(), 0);`, `table_->setTexture(depth->gpuResourceID(), 1);`,
   `table_->setTexture(motion->gpuResourceID(), 2);`, `table_->setTexture(unitExposure->gpuResourceID(), 3);`, and
   `setTexture(` 4, `setAddress(` 2 in total (no second binding of a slot);
   the four texture lines of section B, each 1: `auto *colour = static_cast<MTL::Texture *>(ctx.texture(refs_.color));`,
   `auto *depth = static_cast<MTL::Texture *>(ctx.texture(refs_.depth));`,
   `auto *motion = static_cast<MTL::Texture *>(ctx.texture(refs_.motion));`,
   `auto *unitExposure = static_cast<MTL::Texture *>(ctx.texture(refs_.unitExposure));`, and `ctx.texture(` 4 in total;
   the hand-over `*io.fixtureOut = {refs_.depth, refs_.motion, refs_.unitExposure};` 1 (round-3 finding 08b m1: the
   bind lines pin index ↔ local name, these lines pin local name ↔ graph texture and the order given to the chain);
   `makePostFixtureStage(MetalContext &` 1 (the one check the sites test of ticket 07 keeps for a replaced stub); `addPass(` 0, `newTexture(` 0, `newBuffer(` 0, `"Post ` 0, `stub stage, never present` 0.
   Why the bind lines are counted (round-2 finding 08b m1): CHN-10 judges only the colour capture, at render size = output
   size, so a swapped depth/motion binding, or depth laid out on the output size, passes every other check of 08a and 08b;
   the first device runs that read fixture depth and motion are the gates DOF-1 (key `dof-chart-coc`, ticket 29: the CoC
   of the focus chart is computed from the fixture depth) and MBL-1 (key `motion-blur-bars`, ticket 38: the blur of the
   motion bars uses the fixture motion).

## Steps
### Step 1 — Stub header and rules tests (red)
- **Do:** Write `tests/f17/08b.cmake` (one line: `f17_add_doctest(08b test_post_fixture_rules.cpp)`, the helper of ticket
  02; it registers the ctest `f17_08b_doctest`). Write `post_fixture_rules.h` as a stub: the includes, the `static_assert`,
  the two structs and the three functions of section A with empty behaviour — `postFixturePlan` returns
  `PostFixturePlan{}`, `postFixtureParams` returns `GPUPostFixtureParams{}`, `addPostFixturePass` adds nothing and returns
  `PostFixtureGraph{}`. Write the six cases of section C.
- **Red:** `{TESTS} -tc="F17 08b:*"` builds and reports `test cases: 6 | 0 passed | 6 failed` (red by value: every case has
  a check the empty functions fail — a present plan, the shift flag, one added pass, fixture 3, fixture 1; the sites case
  finds the stub of ticket 07).
- **Green:** the red run above, recorded before any function body is written.
- **Stop if:** `f17_names.h` has no `f17::corrupt::kFixtureShift`, no `f17::pass::kFixture` or no
  `PostFixture::ImpulseSweep` (ticket 03a differs from its contract); or the `static_assert` fails (the enum of ticket 03a
  and the ids of ticket 08a disagree: report both lists; do not add a translation table); or a case passes against the
  stub.

### Step 2 — The portable rules
- **Do:** Write the three function bodies of `post_fixture_rules.h` as in section A.
- **Green:** `{TESTS} -tc="F17 08b:*"` reports 5 passed and 1 failed (the sites case: the stub of ticket 07 is still in
  place).
- **Stop if:** case 3 fails on a description while the table of section A is followed (print the description the graph
  reports: `rg::RenderGraph` stores it differently from what this ticket assumes).

### Step 3 — The stage
- **Do:** Replace the whole content of `src/platform/metal/post_f17_fixture.cpp` as in section B.
- **Green:** `{TESTS} -tc="F17 08b:*"` reports `test cases: 6 | 6 passed`; `{TESTS} -tc="F17 07:*"` still reports
  `2 passed` (the line ticket 07 asks every replacing ticket to rerun: its sites test now sees four stub files and checks
  only the factory definition of this file); the whole `{TESTS}` reports 0 failed; `{SYNTAX}` exits 0; the writer build links;
  `{ARGS}` accepts the `argv` lists of CHN-S4 and CHN-S5 without their first element and refuses their two `control_argv`
  lists with a message that matches `control_expect_regex`; `{PY} tools/f17_check.py plan --only chain-fixture-impulse
  --only chain-fixture-edge --only chain-fixture-focus-chart --only chain-fixture-motion-bars --only
  chain-fixture-gamut-chart --only chain-fixture-impulse-sweep` exits 0 (the six keys of ticket 09f exist).
- **Stop if:** `PostStageIO` has no member `fixtureOut`, `blocks`, `fixture` or `corrupt` (ticket 07 differs from its
  contract: name the missing member, do not edit `post_f17_chain.h`).

### Step 4 — Smoke at merge (orchestrator)
- **Do:** Run the smoke tool of ticket 09b for this ticket (gates CHN-S4 and CHN-S5), then the two `control_argv` lists,
  one at a time under the GPU lock, with the same environment.
- **Green:** both runs end with `EXIT 0`, no log line outside the allowlist, 0 pipeline failures; each log holds its
  `F17 fixture: pass added (…)` line (`expect_regex`: fixture 1 for CHN-S4; fixture 4 with `output 1280x720, render
  960x540` for CHN-S5); the log of CHN-S4 also holds `Linear HDR capture 1280x720 frame 0` and its `impulse.pfm` exists
  (read by the orchestrator: a gate has one `expect_regex`); both controls end with process status 1 and a log line that
  matches their `control_expect_regex`.
- **Stop if:** a log has no `F17 fixture: pass added` line (the fixture pipeline was not final when the graph was built
  and the chain ran on the real scene: report it, CHN-S5 has no capture and so no `waitAllFinal`; do not add frames to
  hide it); or a validation message names `Post fixture` or a texture whose label starts with `Post fixture` (keep the log;
  do not add the message to an allowlist); or CHN-S5 ends with a message of `LinearCapture` or of the temporal scaler about
  a size (the render-sized fixture textures are bound where a backing-sized texture was expected: report the message).

### Step 5 — Fixture images on the device (orchestrator)
- **Do:** Run the `argv` of gate CHN-10 (six keys, each with its control `fixture-shift`: twelve captures of frame 0 at
  1280 × 720, `python3 -I -c "print(12*1280*720*12)"` → `132710400` bytes), then its `control_argv`. The runner takes the
  GPU lock itself (`--wait-lock`); the command is not wrapped in a lock tool (rule R7). The keys keep `--pipeline-sync`
  and capture frame 0: a run that captures a signal with an id of 6 or more waits for every pipeline in each frame before
  the chain is prepared (anchor of ticket 07b), so the pass is present in frame 0 (open item E17).
- **Green:** the runner exits 0 and prints `green` for the six keys (0 differing pixels in each fixture; every
  `fixture-shift` control recorded with `fails_gate` true); the control command exits 1 with
  `CONTROL FAILS chain-fixture-edge fixture-shift`.
- **Stop if:** the runner exits 2 with `needs numpy` (the interpreter of `{NPY}` is not available on the device: report
  it, open item B14); or a key is red with a reason `<n> pixels differ` — keep the capture and report the fixture and the
  first differing pixel; do not compare the capture with the output of `postFixtureColor` compiled from the same header
  and call that a reference. A key that differs only for `gamut-chart` with values one half step away from both admitted
  values means the conversion of the device stores a third rounding: the admitted set of ticket 09f is then wrong, not the
  engine (statement U-7 of the harness lane); report the three values.

## Done when
Writer: ctest `f17_08b_doctest` passes (`{TESTS} -tc="F17 08b:*"` → 6 passed), ctest `f17_07_doctest` still passes
(`{TESTS} -tc="F17 07:*"` → 2 passed), `{SYNTAX}` → exit 0, `{ARGS}` and the `plan` command as in step 3. Orchestrator: CHN-S4 and CHN-S5 green at the merge with their controls ending with status 1; CHN-10
green for the six fixtures with its control failing. No gate of this ticket reads the fixture depth or motion on the device:
the bindings are pinned by case 6 here and case 11 of ticket 08a, and the first device consumers are DOF-1 (key
`dof-chart-coc`, ticket 29, fixture depth of `focus-chart`) and MBL-1 (key `motion-blur-bars`, ticket 38, fixture motion of
`motion-bars`); a failure there with a correct effect kernel points back to these bindings first.

## Out of scope
The fixture functions and the kernel (ticket 08a). The option and the corruption name (ticket 03a). The chain that calls the
stage (ticket 07a) and its insertion (ticket 07b). The named scenes of `--post-scene` (ticket 08c and the fixture tickets).
The Python mirror of the fixtures (ticket 08d) and the runner keys and evaluator of CHN-10 (ticket 09f).

## Cold-read answer key
- Files touched: the four files of `owns`; `post_f17_fixture.cpp` existed as a stub of ticket 07.
- First red test: `F17 08b: the plan is present only with a fixture and a final pipeline` (by value: the stub plan is not
  present).
- Is there a `Post pre-exposure` pass in fixture mode: no; the fixture colour is the pre-exposed input with exposure 1.
- How does a stage read depth: `texture2d<float, access::read>`, `.read(renderPixel).x`, region from the chain block.
- Which index does each texture take in the argument table: 0 colour, 1 depth, 2 motion, 3 unit exposure (buffers: 0 chain
  block, 1 fixture block), the kernel parameters of ticket 08a; case 6 counts the six bind lines, the four texture lines
  and the `*io.fixtureOut` hand-over.
- Command that proves the ticket is written: ctest `f17_08b_doctest` (`{TESTS} -tc="F17 08b:*"` reporting 6 passed), and
  `{SYNTAX}` exiting 0.
- How is CHN-10 run: six runner keys of ticket 09f through `{NPY} tools/f17_check.py run … --wait-lock`.
- Stops: a name missing in `f17_names.h`; the ids disagree; a case green on the stub; a member missing in `PostStageIO`; a
  validation message naming the pass; no numpy on the device; a fixture capture that differs.
