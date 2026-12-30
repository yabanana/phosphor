```json plan-ticket
{
 "id": "45",
 "title": "Display operators on Metal: three explicit compute passes, the 3D look table loaded at construction, the stage that replaces the stub, and the hook of the fused pass",
 "epic": "F17.4",
 "kind": "integration",
 "roadmap": [
  "F17.4"
 ],
 "blocked_by": [
  {
   "id": "44",
   "why": "the stage declares its passes only through addDisplayOpsPasses and takes its plan, kernel names and corruption mask from display_ops_rules.h"
  },
  {
   "id": "42",
   "why": "the kernel post_grade calls the functions of grade_math.h and tests the switch POST_GRADE_HARDWARE_TRILINEAR that header defines"
  },
  {
   "id": "43",
   "why": "the kernels post_chromatic_aberration and post_vignette call the functions of lens_effects_math.h"
  },
  {
   "id": "41",
   "why": "the table file is parsed by parseCubeLut, its size checked by cubeLutEngineSize and its words packed by cubeLutPackRgba16f; this ticket adds no parsing and no half-float conversion"
  },
  {
   "id": "07",
   "why": "it declares PostStage, PostStageIO and the factory makePostDisplayOpsStage(MetalContext &, PipelineCache &, const PostSettings &), creates the stub post_f17_display_ops.cpp that this ticket replaces, and owns the sites test (ctest f17_07_doctest) that step 4 reruns on the replaced file"
  },
  {
   "id": "07b",
   "why": "the smoke gates GRD-S1 and GRD-S2 start the application: the chain must be inserted into the frame, the stage constructed by the host of ticket 07a (which 07b needs and which uploads GPUDisplayOpsParams every frame) and capture signal 28 answered by the chain"
  },
  {
   "id": "04",
   "why": "the kernels read lutEvMin, lutEvMax, chromaticStrength, vignetteStrength, tanHalfFovY and aspect of GPUDisplayOpsParams, and the constructor reads GradeSettings::lutPath"
  },
  {
   "id": "40",
   "why": "the committed smoke table tests/f17/data/identity17.cube is written by its command write-cube"
  },
  {
   "id": "09b",
   "why": "steps 5 and 6 run tools/f17_smoke.py, which judges the two smoke gates and regenerates the pipeline script"
  },
  {
   "id": "09c",
   "why": "step 5 checks the two smoke argv with the launch-argument checker {ARGS}"
  },
  {
   "id": "03a",
   "why": "the smoke argv use --chromatic-aberration, --vignette, --grade-lut and the capture name post-display, which it parses"
  },
  {
   "id": "02",
   "why": "tests/f17/45.cmake calls the helper f17_add_doctest of ticket 02, which registers the ctest f17_45_doctest"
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
 "lane": "grading",
 "owns": [
  "shaders/post_display_ops.metal",
  "src/platform/metal/post_f17_display_ops.cpp",
  "src/platform/metal/post_f17_display_ops.h",
  "src/platform/metal/post_f17_fused.cpp",
  "tests/f17/test_display_ops_sites.cpp",
  "tests/f17/data/identity17.cube",
  "tests/f17/45.cmake"
 ],
 "shares": [
  "src/platform/metal/post_f17_display_ops.cpp"
 ],
 "anchors": [
  {
   "file": "src/platform/metal/opaque_depth_copy.cpp",
   "find": "void OpaqueDepthCopy::encodeCopy(rg::PassContext& ctx, rg::TextureRef source) {",
   "why": "the model of an execution callback: textures from the pass context, argument table, pipeline resolved while encoding, 16x16 dispatch"
  },
  {
   "file": "src/platform/metal/opaque_depth_copy.cpp",
   "find": "pipe::PipelineDesc copyDesc() {",
   "why": "the model of a compute pipeline description for PipelineCache::request"
  },
  {
   "file": "src/platform/metal/known_cost_pass.cpp",
   "find": "const UploadRing::Slice constants = context_.frameUploads().allocate(sizeof(u32));",
   "why": "the existing per-frame upload of one u32 bound by GPU address: the pattern of the corruption word"
  },
  {
   "file": "src/platform/metal/metal_texture_manager.cpp",
   "find": "MTL::Texture* texture = context_.memory().newTexture(desc, MemoryCategory::Textures, \"Material texture\");",
   "why": "the existing creation of a texture through context.memory(), quoted in Contracts"
  },
  {
   "file": "src/platform/metal/metal_texture_manager.cpp",
   "find": "const UploadRing::Slice staging = context_.stagingAllocate(rowBytes * height);",
   "why": "the existing staging allocation of a texture upload, quoted in Contracts"
  },
  {
   "file": "src/platform/metal/metal_texture_manager.cpp",
   "find": "context_.enqueueUpload([staging, rowBytes, width, height, texture](MTL4::ComputeCommandEncoder* enc) {",
   "why": "the existing queued copy from the staging slice into the texture, quoted in Contracts"
  },
  {
   "file": "src/platform/metal/reflection_passes.cpp",
   "find": "MTL::Texture* cube(u32 mips,const char* label){",
   "why": "the existing descriptor of a texture that is not 2D (type, format, three extents, private storage, usage), the pattern for the 3D descriptor"
  },
  {
   "file": "src/platform/metal/reflection_passes.cpp",
   "find": "void uploadFace(u32 face,std::span<const float> rgba){",
   "why": "the existing copyFromBuffer call that passes a bytes-per-image value"
  },
  {
   "file": "src/platform/metal/metal_context.h",
   "find": "void flushUploads();",
   "why": "the blocking flush of the queued uploads (loading time only)"
  },
  {
   "file": "src/platform/metal/pipeline_cache.h",
   "find": "[[nodiscard]] bool isFinal(pipe::PipelineHandle h) const { return registry_.isFinal(h); }",
   "why": "compute pipelines have no fallback object: the stage is present only while its three pipelines are final"
  },
  {
   "file": "cmake/App.cmake",
   "find": "file(GLOB PHOSPHOR_METAL_SHADERS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/shaders/*.metal)",
   "why": "every macOS build compiles every shader of this glob: the writer's build compiles shaders/post_display_ops.metal (rule R9)"
  },
  {
   "file": "tests/f17/test_post_chain_sites.cpp",
   "find": "std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + \"/\" + relative, std::ios::binary);",
   "why": "the existing way a doctest reads a source file to check call sites"
  },
  {
   "file": "src/main.cpp",
   "find": "LOG_ERROR(\"Fatal: %s\", e.what());",
   "why": "an exception thrown while the engine or the stage is constructed ends the application with this line and without EXIT 0"
  },
  {
   "file": "src/platform/metal/pipeline_cache.h",
   "find": "[[nodiscard]] bool harvesting() const { return serializer_ != nullptr; }",
   "why": "while the pipeline script is harvested the stage requests all three pipelines, so the harvest sees every kernel"
  },
  {
   "file": "shaders/post.metal",
   "find": "kernel void post_native(texture2d<float> input [[texture(0)]], texture2d<float, access::write> output [[texture(1)]],",
   "why": "the existing compute kernel that samples with a normalised linear clamp-to-edge sampler: the pattern of the chromatic-aberration kernel"
  }
 ],
 "tests": [
  {
   "id": "F17 45: the shader has three bounds-checked kernels that call the shared functions",
   "level": "L1",
   "mutant": "delete the early return of post_vignette for a thread outside the output: the bounds-check line occurs 2 times instead of 3"
  },
  {
   "id": "F17 45: the look-up form is one switch defined in grade_math.h with both branches in the kernel",
   "level": "L1",
   "mutant": "delete the branch that calls postLutBlend4 from post_grade: the string postLutBlend4( occurs 0 times instead of once (and an eight-read trilinear blend counts lut.read( 8 times instead of 4)"
  },
  {
   "id": "F17 45: the stage allocates only through the engine paths and loads the table in its constructor",
   "level": "L1",
   "mutant": "create the table with context_.device()->newTexture( in place of context_.memory().newTexture(: the forbidden string occurs once instead of never"
  },
  {
   "id": "F17 45: the fused hook is declared once, called once and stubbed in its own file",
   "level": "L1",
   "mutant": "remove the call of addFusedDisplay from PostDisplayOpsStage::addToGraph: the string addFusedDisplay(graph, io) occurs 0 times in post_f17_display_ops.cpp instead of once"
  },
  {
   "id": "F17 45: the committed smoke LUT is the 17-per-axis identity",
   "level": "L1",
   "mutant": "generate tests/f17/data/identity17.cube with --size 33: parseCubeLut reports size 33 instead of 17"
  }
 ],
 "gates": [
  {
   "id": "GRD-S1",
   "level": "L2",
   "metric": "smoke run with chromatic aberration 0.5, vignette 0.5 and the committed 17-per-axis identity table on the real scene, with a linear capture of signal post-display at the last frame, judged by tools/f17_smoke.py: exit marker, API-validation log against the allowlist, pipeline failures",
   "threshold": "EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with --grade-lut tests/f17/data/missing.cube (no such file): the stage constructor throws, the log holds 'Fatal: --grade-lut tests/f17/data/missing.cube: cannot read the file' and the process exits 1",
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
    "--chromatic-aberration",
    "0.5",
    "--vignette",
    "0.5",
    "--grade-lut",
    "tests/f17/data/identity17.cube",
    "--capture-linear",
    "{OUT}/post-display.pfm",
    "--capture-linear-signal",
    "post-display",
    "--capture-linear-frame",
    "3"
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
    "--chromatic-aberration",
    "0.5",
    "--vignette",
    "0.5",
    "--grade-lut",
    "tests/f17/data/missing.cube",
    "--capture-linear",
    "{OUT}/post-display.pfm",
    "--capture-linear-signal",
    "post-display",
    "--capture-linear-frame",
    "3"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "--grade-lut tests/f17/data/missing\\.cube: cannot read the file",
   "timeout": 600
  },
  {
   "id": "GRD-S2",
   "level": "L2",
   "metric": "smoke run with the vignette alone (one pass, one pipeline requested, no table texture created), judged by tools/f17_smoke.py",
   "threshold": "EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with --vignette 2, outside the range 0 to 1 of the option table of ticket 03a: the parser refuses it, the log names --vignette and the process exits 1. This control never reaches the stage: it proves only that the judge of the smoke sees a non-zero exit of this argv; that the stage itself can fail a run is proven by the control of GRD-S1 (the constructor throws)",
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
    "--vignette",
    "0.5"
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
    "--vignette",
    "2"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "--vignette",
   "timeout": 600
  }
 ],
 "state": "reviewed"
}
```

## Objective
The display-operator stage of the chain exists on the device: when an operator is enabled its pass runs its kernel at output
resolution on pre-exposed radiance, the look table is a 3D texture loaded from the `.cube` file when the stage is constructed,
and the stage offers the one hook through which ticket 52 supplies the fused pass. Plumbing only: every formula is a call into
tickets 42 and 43.

## Contracts
- Decisions: D02 (order chromatic aberration → vignette → look table, output resolution, before `Display tone map`), D11 as
  amended 2026-12-13 and 2026-12-17 (RGBA16Float 3D texture from a `.cube` file; the size is read from the file and must be
  17, 33 or 65; the lookup is **tetrahedral, computed in the kernel**: four texel reads chosen by `postLutTetra` and blended
  by `postLutBlend4` of ticket 42, [R126] §7.1 and §8; the shaper clamps each component to its positive floor before the
  logarithm; table values are unconstrained), D12 (an operator at strength 0 is absent), D13 (explicit chain: one pass per
  operator), D18 (RGBA16Float intermediates, pre-exposed).
- Conventions rule R1: the factory is `std::unique_ptr<PostStage> makePostDisplayOpsStage(MetalContext &, PipelineCache &,
  const PostSettings &)`; the stage loads its file in its constructor through `context.memory()`; a file that cannot be read
  or parsed makes the constructor throw `std::runtime_error` with a message that names the file, and the application exits
  with status 1 (last anchor: `Fatal: <message>`, then `EXIT 1`). Rule R6: the fused pass enters through one function,
  `addFusedDisplay(rg::RenderGraph &, const PostStageIO &)`, declared here and implemented by ticket 52 in its own file.
- Rules of the project that bind this ticket: pipelines only through `PipelineCache::request(pipe::PipelineDesc)` and
  resolved with `compute(handle)` while encoding; every texture through `context.memory()`; per-frame data through
  `context.frameUploads()`; loading-time data through `stagingAllocate` / `enqueueUpload` / `flushUploads`; passes and
  barriers only from the graph; a negative control is a parameter word, never a function constant; every kernel returns
  when the thread is outside the destination; `GPU allocations` during measured frames stays 0.

**`src/platform/metal/post_f17_display_ops.h`** (new; includes `platform/metal/post_f17_chain.h`,
`renderer/post/display_ops_rules.h`, `<memory>`, `<string>`, `<vector>`): declares, in `namespace phosphor`,

```
class PostDisplayOpsStage final : public PostStage {
public:
    PostDisplayOpsStage(MetalContext &context, PipelineCache &pipelines, const PostSettings &settings);
    ~PostDisplayOpsStage() override;
    bool present(const PostSettings &settings) const override;
    u64 version() const override;
    rg::TextureRef addToGraph(rg::RenderGraph &graph, const PostStageIO &io) override;
    rg::TextureRef captureSource(u32 signal) const override;

private:
    // The fused hook (conventions rule R6). DEFINED IN src/platform/metal/post_f17_fused.cpp, never in
    // post_f17_display_ops.cpp. Adds the single pass `Post fused display` that replaces the explicit passes of this frame
    // and returns its output; returns an invalid ref when the fused pass cannot run this frame.
    rg::TextureRef addFusedDisplay(rg::RenderGraph &graph, const PostStageIO &io);
    void loadLut(const std::string &path);
    void encode(rg::PassContext &ctx, u32 op);        // op: 0 chromatic aberration, 1 vignette, 2 grade

    MetalContext &context_;
    PipelineCache &pipelines_;
    DisplayOpsPlan plan_;                              // from the settings of the run, fixed at construction
    pipe::PipelineHandle handles_[3];                  // chromatic, vignette, grade; requested only where needed
    bool requested_[3] = {false, false, false};
    MTL4::ArgumentTable *tables_[3] = {nullptr, nullptr, nullptr};
    MTL::Texture *lut_ = nullptr;                      // "Post grade LUT", N x N x N RGBA16Float, or null
    u32 lutSize_ = 0;                                  // N read from the file: 17, 33 or 65; 0 without a table
    const PostFrameBlocks *blocks_ = nullptr;          // io.blocks of the graph being built (the pointer, never an address)
    u32 corrupt_ = 0;                                  // displayOpsCorruptMask(io.corrupt)
    u32 width_ = 0, height_ = 0;                       // output size of the graph being built
    rg::TextureRef input_;                             // io.color of the graph being built: the input of the first present operator
    DisplayOpsRefs refs_;
    // State of the fused hook. Ticket 45 never reads fusedState_; it only counts fusedPipelines_ in version().
    std::shared_ptr<void> fusedState_;                 // whatever the fused implementation allocates (type-erased deleter)
    std::vector<pipe::PipelineHandle> fusedPipelines_; // every pipeline the fused implementation requested
};
```

The private members are the contract between this file and the file of ticket 52: `addFusedDisplay` is a member, so it may
read `context_`, `pipelines_`, `plan_`, `lut_`, `lutSize_` and own `fusedState_` and `fusedPipelines_`; it must not touch the
other members.

**`src/platform/metal/post_f17_fused.cpp`** (new, a stub that ticket 52 replaces: ticket 52 lists it in `owns` and `shares`):
includes `platform/metal/post_f17_display_ops.h` and defines only
`rg::TextureRef PostDisplayOpsStage::addFusedDisplay(rg::RenderGraph &, const PostStageIO &) { return {}; }` (an invalid ref:
with the stub `--post-chain fused` runs the explicit passes).

**Protocol of the hook** (what ticket 52 may rely on):
1. `addToGraph` calls `addFusedDisplay(graph, io)` exactly when `io.fused` is true, before it declares any pass.
2. A valid returned ref is the stage output of this graph: `addToGraph` returns it and adds no explicit pass. An invalid ref
   means "not this frame": `addToGraph` adds the explicit passes as if `io.fused` were false. The chain is never empty.
3. The hook may request pipelines on its first call (`pipelines_.request`) and must push every handle it requested into
   `fusedPipelines_`. A requested pipeline becomes visible at the next `PipelineCache::beginFrame()`, so the first fused
   graph is built at the earliest one frame after the first call; until then the hook returns an invalid ref.
4. `version()` changes whenever the size of `fusedPipelines_` or the number of its final handles changes, so the chain
   rebuilds the graph when the fused pipeline becomes final, without ticket 52 editing a file of this ticket.
5. `present(settings)` does not depend on the hook: in fused mode the stage is still present only when the explicit
   pipelines of its plan are final (the explicit passes are the fallback of rule 2).
6. Capture signal 28 `post-display` is answered by the chain from the stage output (ticket 06), fused or not.

**`src/platform/metal/post_f17_display_ops.cpp`** replaces the stub of ticket 07 (hence `owns` and `shares`). It defines the
factory and every member of the class except `addFusedDisplay`.

What the replaced file keeps for the sites test of ticket 07 (its section C, "What a replacing ticket keeps and reruns",
and section D, case 2; rule R9). That test (`tests/f17/test_post_stage_stub_sites.cpp` in the `owns` of ticket 07) is not
edited by this ticket (rule R8) and makes ONE check on a replaced file: the text
`makePostDisplayOpsStage(MetalContext &` (it starts at the name and stops after the first ampersand) occurs exactly
once. So:
- the factory definition is written on one line, exactly
  `std::unique_ptr<PostStage> makePostDisplayOpsStage(MetalContext &context, PipelineCache &pipelines, const PostSettings &settings) {`
  with the body `return std::make_unique<PostDisplayOpsStage>(context, pipelines, settings);`, outside any anonymous
  namespace, and the file holds no second text `makePostDisplayOpsStage(MetalContext &` (not in a comment either);
- the first line of the file is `// F17 ticket 45: display-operator stage, three explicit compute passes.` and the text
  `stub stage, never present` occurs nowhere in the file (while it does, ticket 07's test applies its stub checks, among
  them `addPass(` 0 and `request(` 0, to a real stage);
- includes, in this order: `"platform/metal/post_f17_display_ops.h"` (which includes `platform/metal/post_f17_chain.h`:
  the factory declaration is reached through it), `"core/log.h"`, `"platform/metal/gpu_memory.h"`,
  `"platform/metal/metal_context.h"`, `"platform/metal/pipeline_cache.h"`, `"renderer/post/cube_lut.h"`,
  `"rendergraph/pass_context.h"`, then `<cstring>`, `<fstream>`, `<iterator>`, `<stdexcept>`, `<string>`, `<vector>`
  (the list of the first anchor's file plus the parser and the file stream; add a header only when the compiler names a
  missing declaration);
- the refusal of an unreadable file stays (rule R8: the stub threw `--grade-lut: cannot read <path>`): the message of
  `loadLut` below, `--grade-lut <path>: cannot read the file`, still contains the path as it was given on the command
  line, which is what the control of ticket 07b's smoke CHN-S1 matches.
 The chain constructs the stage only when
`postStageRequested(settings, POST_STAGE_DISPLAY_OPS)` (ticket 07), so with every operator off nothing below exists.
- Constructor: `plan_ = displayOpsPlan(settings.grade, settings.lensEffects)`. For each operator `i` of the plan, and for
  all three when `pipelines.harvesting()` (anchor in `pipeline_cache.h`): `handles_[i] = pipelines.request(desc)` with a
  description built like the anchor `pipe::PipelineDesc copyDesc() {` (`d.kind = pipe::PipelineKind::Compute; d.label =
  <kernel name>; d.functions = {<kernel name>, "", ""};`) for `kDisplayOpsChromaticKernel`, `kDisplayOpsVignetteKernel`,
  `kDisplayOpsGradeKernel` of ticket 44, `requested_[i] = true`, and one `MTL4::ArgumentTable` created with the calls of
  `OpaqueDepthCopy::setConsumers` in the first anchor file: `setMaxBufferBindCount(2)`, and `setMaxTextureBindCount(2)` for
  chromatic aberration and vignette, `setMaxTextureBindCount(3)` for the grade. Then, when
  `!settings.grade.lutPath.empty()`: `loadLut(settings.grade.lutPath)`. Nothing is allocated after the constructor.
- `present(settings)`: `plan_.any()` and every pipeline of the plan is final (`PipelineCache::isFinal(handles_[i])` for each
  operator of `plan_`). The argument is not read: the settings of a run never change after start-up (ticket 44, rule 2).
- `version()`: `(every pipeline of the plan is final ? 1 : 0) | (u64(fusedPipelines_.size()) << 8) | (u64(<number of
  handles of fusedPipelines_ that are final>) << 24)`.
- `addToGraph(graph, io)`: stores `io.blocks` (the pointer) in `blocks_`, `io.color` in `input_`, `io.outputWidth` and
  `io.outputHeight` in `width_` and `height_`, and `displayOpsCorruptMask(io.corrupt)` in `corrupt_`; when `io.fused`: `rg::TextureRef fused = addFusedDisplay(graph, io); if
  (fused.valid()) return fused;`; then calls `addDisplayOpsPasses(graph, plan_, io.color, io.outputWidth, io.outputHeight,
  {chromatic, vignette, grade})` with three callbacks `[this](rg::PassContext &ctx) { encode(ctx, <op>); }`; keeps the
  returned `DisplayOpsRefs` in `refs_`; returns its `output`. The input of a pass is the output of the previous present
  operator, or `io.color` for the first one.
- `encode(ctx, op)` (model: the first anchor): the input texture (`input_`, the stored `io.color`, for the first present
  operator of `plan_`, otherwise the ref of the previous present operator in `refs_`: for the vignette `refs_.chromatic`
  when the plan has chromatic aberration, for the grade `refs_.vignette` when the plan has the vignette, else
  `refs_.chromatic` when it has chromatic aberration) and the output texture `static_cast<MTL::Texture *>(ctx.texture(ref))` and
  `pipelines_.compute(handles_[op])`; when one of them is null throw
  `std::runtime_error("F17 display operators: a texture or pipeline is missing")`; the corruption word
  `const UploadRing::Slice word = context_.frameUploads().allocate(sizeof(u32));` written with `corrupt_` (third anchor);
  `table->setAddress(blocks_->displayOps, 0)` (read through the stored pointer now, while encoding: ticket 07),
  `table->setAddress(word.gpu, 1)`, `table->setTexture(input->gpuResourceID(), 0)`,
  `table->setTexture(output->gpuResourceID(), 1)`, and for the grade `table->setTexture(lut_->gpuResourceID(), 2)`; then
  `setComputePipelineState`, `setArgumentTable` and exactly one
  `dispatchThreadgroups(MTL::Size::Make((width_ + 15) / 16, (height_ + 15) / 16, 1), MTL::Size::Make(16, 16, 1))`.
- `captureSource(signal)`: an invalid ref for every signal. Signal 28 `post-display` is an after-stage point answered by
  the chain (`postCapturePoint(28)` of ticket 06); the stage owns no signal.
- Destructor: `context_.waitIdle()`, releases the tables that exist and, when `lut_` exists,
  `context_.memory().release(lut_, MemoryCategory::Textures)`. `fusedState_` is released by its own deleter.

**The table texture** is a persistent resource outside the graph (`rg::TextureDesc` has no 3D type: its `depth` is the layer
count of a 2D array). `loadLut(path)`:
1. read the file into a `std::string` (`std::ifstream` in binary mode); a file that cannot be opened → `reason` =
   `cannot read the file`;
2. `parseCubeLut(text, lut, error)` (ticket 41) → on failure `reason` = the parser's `error`; then require
   `cubeLutEngineSize(lut.size)` (`reason` = `size must be 17, 33 or 65`) and `lut.unitDomain()` (`reason` =
   `domain must be 0..1`). Every failure throws `std::runtime_error("--grade-lut " + path + ": " + reason)`; the application
   prints it after `Fatal: ` and exits 1;
3. descriptor, following the pattern of the anchor `MTL::Texture* cube(`: `MTL::TextureDescriptor::alloc()->init()`,
   `setTextureType(MTL::TextureType3D)`, `setPixelFormat(MTL::PixelFormatRGBA16Float)`, `setWidth(N)`, `setHeight(N)`,
   `setDepth(N)`, `setStorageMode(MTL::StorageModePrivate)`, `setUsage(MTL::TextureUsageShaderRead)`;
4. creation, the call of the fourth anchor with this descriptor, category and label:
   `context_.memory().newTexture(d, MemoryCategory::Textures, "Post grade LUT")`, then `d->release()`; `lutSize_ = N`;
5. upload through the staging path, the calls of the fifth and sixth anchors with three-dimensional sizes:
   `cubeLutPackRgba16f(lut, words)`; `rowBytes = N * 8`, `imageBytes = rowBytes * N`, `bytes = imageBytes * N`;
   `const UploadRing::Slice staging = context_.stagingAllocate(bytes);` `std::memcpy(staging.cpu, words.data(), bytes);`
   `context_.enqueueUpload([staging, rowBytes, imageBytes, N, texture](MTL4::ComputeCommandEncoder* enc) {
   enc->copyFromBuffer(staging.buffer, staging.offset, rowBytes, imageBytes, MTL::Size::Make(N, N, N), texture, 0, 0,
   MTL::Origin::Make(0, 0, 0)); });` `context_.flushUploads();`
   Byte counts for N = 17, 33, 65, computed by
   `python3 -c "print([n**3*8 for n in (17,33,65)], [n*8 for n in (17,33,65)], [n*n*8 for n in (17,33,65)])"` →
   `[39304, 287496, 2197000] [136, 264, 520] [2312, 8712, 33800]`.

What is verified and what is not about the 3D texture (open item G11). Verified by reading on 2026-12-13: the Metal SDK
header `MTLTexture.h` declares `MTLTextureType3D = 7`, and `MTL4ComputeCommandEncoder.h` declares the nine-argument
`copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:`
whose `sourceBytesPerImage` is "the number of bytes between each 2D image of a 3D texture"; the engine already calls that
overload through metal-cpp (anchor `void uploadFace(`). **Not verified** (the engine has no 3D texture:
`rg -n "TextureType3D|texture3d" src shaders bench` finds nothing): the metal-cpp spelling `MTL::TextureType3D` (step 4
reads it in the metal-cpp headers of the writer build), and on the device the creation of a private 3D RGBA16Float texture
through `context.memory()`, its upload and `texture3d<float>::read(uint3)` in a compute kernel (gate GRD-S1 is the first run
that executes them; the hardware filter of a 3D texture is not used at all).

**`shaders/post_display_ops.metal`**: the first lines of ticket 05, in this order: `#include <metal_stdlib>`,
`#include "renderer/post/post_prelude.h"`, `#include "renderer/post/post_common_math.h"`, then the file's own headers
`"renderer/post/post_chain_layout.h"`, `"renderer/post/grade_math.h"`, `"renderer/post/lens_effects_math.h"`; then
`using namespace metal; using namespace phosphor;`.
One sampler at file scope: `constexpr sampler kDisplayOpsLinear(filter::linear, address::clamp_to_edge);` (normalised
coordinates, the form `post_native` uses: last anchor). The file defines no `POST_GRADE_HARDWARE_TRILINEAR`: the switch is
the one of `grade_math.h` (ticket 42, value 0). Three kernels, each with `uint2 pixel [[thread_position_in_grid]]`,
`constant GPUDisplayOpsParams &p [[buffer(0)]]`, `constant uint &corrupt [[buffer(1)]]`, the input at `[[texture(0)]]`,
`texture2d<float, access::write> output [[texture(1)]]`, and as first statement
`if (pixel.x >= output.get_width() || pixel.y >= output.get_height()) return;`. In `post_chromatic_aberration` and
`post_vignette` only, `size = float2(output.get_width(), output.get_height())` (pixels) and `centre = float2(pixel) + 0.5f`
(the pixel centre, in pixels, origin top-left). `post_grade` declares neither: it uses no coordinate, and an unused local is
a `-Wunused-variable` diagnostic under the `-Wall` of `PHOSPHOR_METAL_FLAGS` (`cmake/App.cmake` line 127), which step 3
treats as a stop.
- `post_chromatic_aberration` (input `texture2d<float>`): `c = input.read(pixel)`;
  `r = input.sample(kDisplayOpsLinear, postChromaticCoord(centre, size, postChromaticScale(0u, p.chromaticStrength, corrupt)) / size).r`;
  `b` the same with channel `2u` and `.b`; write `float4(r, c.g, b, c.a)`. `postChromaticCoord` returns pixels; dividing by
  `size` gives the normalised coordinate at which a linear clamp-to-edge sampler returns the bilinear value ticket 43
  defines.
- `post_vignette` (input `texture2d<float, access::read>`): `c = input.read(pixel)`;
  `k = postVignetteFactor(postVignetteCos4(centre, size, p.tanHalfFovY, p.aspect, corrupt), p.vignetteStrength)`; write
  `float4(c.rgb * k, c.a)`.
- `post_grade` (input `texture2d<float, access::read>`, `texture3d<float> lut [[texture(2)]]`): `c = input.read(pixel)`;
  `n = uint(lut.get_width())` (the table size comes from the texture, never from a parameter block: rule R1);
  `u = postGradeShape3(c.rgb, p.lutEvMin, p.lutEvMax, corrupt)`; then
  `#if POST_GRADE_HARDWARE_TRILINEAR == 0` (the computed tetrahedral form, the one that ships):
  `cx = postLutCell(postLutPosition(u.x, n, corrupt), n)` and the same for `cy`, `cz`;
  `i0 = uint3(uint(cx.x), uint(cy.x), uint(cz.x))`; `PostLutTetra t = postLutTetra(float3(cx.y, cy.y, cz.y));`
  `v = postLutBlend4(lut.read(i0).rgb, lut.read(i0 + uint3(t.offset1)).rgb, lut.read(i0 + uint3(t.offset2)).rgb,
  lut.read(i0 + uint3(1, 1, 1)).rgb, t.weight)` (four reads: the lower corner, the two corners of the tetrahedron, the
  upper corner; `uint3(float3)` converts the 0/1 offsets exactly);
  `#else` (the hardware trilinear candidate, compiled only if spike S1 of ticket P09 ever turns the switch):
  `v = lut.sample(kDisplayOpsLinear, float3(postLutCoord(postLutPosition(u.x, n, corrupt), n),
  postLutCoord(postLutPosition(u.y, n, corrupt), n), postLutCoord(postLutPosition(u.z, n, corrupt), n))).rgb`; `#endif`;
  write `float4(postGradeUnshape3(v, p.lutEvMin, p.lutEvMax), c.a)`.

**`tests/f17/data/identity17.cube`**: the output of
`{NPY} tools/f17_reference_grade.py write-cube --kind identity --size 17 --out tests/f17/data/identity17.cube` (ticket 40),
committed unchanged. It holds four header lines and 17³ table lines:
`python3 -c "print(17**3, 17**3+4, [k/16 for k in (0,1,8,16)])"` → `4913 4917 [0.0, 0.0625, 0.5, 1.0]`. Every entry is a
multiple of 1/16, exact in decimal text, in a half float and in a float. Besides the smoke it is the table of the device key
`grade-identity-17` of ticket 48 (gate GRD-1).

**Source-sites test** (`tests/f17/test_display_ops_sites.cpp`; it reads files as at the anchor in
`tests/test_decal_sites.cpp`, through a helper that returns an empty string and fails one `CHECK` when a file cannot be
opened, never throws; `count` = non-overlapping occurrences):
1. shader: `kernel void ` occurs 3 times; `kernel void post_chromatic_aberration(`, `kernel void post_vignette(`,
   `kernel void post_grade(` once each; the bounds-check statement of Contracts 3 times; `postChromaticScale(` and
   `postChromaticCoord(` twice each; `postVignetteCos4(`, `postVignetteFactor(`, `postGradeShape3(`, `postGradeUnshape3(`
   once each; none of `0.2126`, `0.18`, `log2(`, `exp2(`, `pow(`, `coord::pixel` (no formula is typed in the shader).
2. `src/renderer/post/grade_math.h`: exactly one line starts with `#define POST_GRADE_HARDWARE_TRILINEAR ` and the rest of
   that line starts with `0`. Shader: `#define POST_GRADE_HARDWARE_TRILINEAR` never; `#if POST_GRADE_HARDWARE_TRILINEAR`
   once; `postLutTetra(` once; `postLutBlend4(` once; `postLutBlend8(` never; `lut.sample(` once; `lut.read(` 4 times.
3. `post_f17_display_ops.cpp`: `memory().newTexture(`, `stagingAllocate(`, `enqueueUpload(`, `flushUploads(`,
   `memory().release(`, `addDisplayOpsPasses(`, `displayOpsCorruptMask(`, `parseCubeLut(`, `cubeLutEngineSize(`,
   `cubeLutPackRgba16f(`, `loadLut(settings.grade.lutPath)` once each; `kDisplayOpsChromaticKernel`,
   `kDisplayOpsVignetteKernel`, `kDisplayOpsGradeKernel` at least once each; `dispatchThreadgroups(` once; none of
   `device()->newTexture(`, `newBuffer(`, `MTL4::Compiler`, `newComputePipelineState`, `addPass(`,
   `stub stage, never present`; `makePostDisplayOpsStage(MetalContext &` once (the one check
   ticket 07's sites test makes on this file) and `rg::TextureRef input_;` once in `post_f17_display_ops.h`; and the offset of
   `loadLut(settings.grade.lutPath)` is smaller than the offset of `PostDisplayOpsStage::present(` (the table is loaded by
   the constructor, which the file defines first).
4. hook: `post_f17_display_ops.h` holds `rg::TextureRef addFusedDisplay(rg::RenderGraph &graph, const PostStageIO &io);`
   once, `std::shared_ptr<void> fusedState_;` once and `std::vector<pipe::PipelineHandle> fusedPipelines_;` once;
   `post_f17_display_ops.cpp` holds `addFusedDisplay(graph, io)` once and never `PostDisplayOpsStage::addFusedDisplay(`;
   `post_f17_fused.cpp` holds `PostDisplayOpsStage::addFusedDisplay(` once.
5. data: `parseCubeLut` of the text of `tests/f17/data/identity17.cube` returns true with `size == 17` and
   `unitDomain()`; for (r, g, b) in (0, 0, 0), (1, 0, 0), (0, 8, 0), (16, 16, 16), (3, 5, 7) the three floats at
   `3 * cubeLutIndex(17, r, g, b)` equal `r / 16.0f`, `g / 16.0f`, `b / 16.0f` exactly.

**Pipeline archive.** The three new pipeline descriptions make `shaders/pipelines.mtl4-json` stale: the unit test
`pipelines script` is red from step 4 until the harvest of the smoke run of step 6 (ticket 09b), as map.md declares.

## Steps
### Step 1 — Sites test first
- **Do:** Write `tests/f17/test_display_ops_sites.cpp` with the five cases of the JSON block and `tests/f17/45.cmake`
  (one line: `f17_add_doctest(45 test_display_ops_sites.cpp)`).
- **Red:** the writer build succeeds and `{TESTS} -tc="F17 45:*"` reports `test cases: 5 | 0 passed | 5 failed`: case 1
  cannot open `shaders/post_display_ops.metal`; case 2 counts 0 `postLutBlend4(` in the missing shader; case 3 counts 0
  `memory().newTexture(` in the stub of ticket 07; case 4 cannot open `post_f17_display_ops.h`; case 5 cannot open the
  table.
- **Green:** after step 4.
- **Stop if:** `PHOSPHOR_SOURCE_DIR` is not defined for the F17 test sources; or
  `src/platform/metal/post_f17_display_ops.cpp` does not exist (the stub of ticket 07 is not in the base); or
  `src/renderer/post/grade_math.h` has no line `#define POST_GRADE_HARDWARE_TRILINEAR 0` (ticket 42 is not merged).

### Step 2 — The smoke table
- **Do:** Run the `write-cube` command of Contracts and commit `tests/f17/data/identity17.cube`.
- **Green:** `{TESTS} -tc="F17 45: the committed smoke LUT*"` reports 1 passed.
- **Stop if:** `parseCubeLut` of ticket 41 refuses a line that `write-cube` of ticket 40 wrote (the two grammars disagree:
  quote the error message and the line; change neither tool here).

### Step 3 — The three kernels
- **Do:** Write `shaders/post_display_ops.metal` as in Contracts.
- **Green:** case 1 passes and the shader checks of case 2 hold; and the writer build rebuilds the shader library without
  an error or a warning that names `post_display_ops.metal`, `grade_math.h` or `lens_effects_math.h` (rule R9: on macOS
  every build compiles every `shaders/*.metal`, anchor in `cmake/App.cmake`, so the kernels are compiled here, by the
  writer; what stays unverified until step 6 is their execution on the device).
- **Stop if:** the Metal compiler rejects `texture3d<float>::read(uint3)`, `lut.get_width()` or the normalised sampler in
  a compute kernel, or a construct of one of the two shared headers (their probes `f17_42_msl_grade_math` and
  `f17_43_msl_lens_effects_math` passed, so the difference is in how this file includes or calls them): report the
  diagnostic in full, change no formula; or a kernel needs arithmetic that `grade_math.h` or `lens_effects_math.h` does not provide (add it in ticket 42
  or 43, never in the shader); or `GPUDisplayOpsParams` of `renderer/post/post_chain_layout.h` lacks one of `lutEvMin`,
  `lutEvMax`, `chromaticStrength`, `vignetteStrength`, `tanHalfFovY`, `aspect`.

### Step 4 — The header, the stage and the stub of the fused hook
- **Do:** Read `src/platform/metal/post_f17_chain.h` and the metal-cpp headers of the writer build for
  `MTL::TextureType3D` and for the `copyFromBuffer` overload of `MTL4::ComputeCommandEncoder` that takes a bytes-per-image
  argument. Write `post_f17_display_ops.h` and `post_f17_fused.cpp`, and replace the stub
  `src/platform/metal/post_f17_display_ops.cpp`, as in Contracts.
- **Green:** `{TESTS} -tc="F17 45:*"` → `test cases: 5 | 5 passed | 0 failed`; `{SYNTAX}` passes; and the line of ticket
  07 for a replaced stub holds: the file contains the text `makePostDisplayOpsStage(MetalContext &` exactly once — its factory definition,
  with the return type and the three parameter types of ticket 07 section A — and no longer contains the
  text `stub stage, never present`; `{TESTS} -tc="F17 07:*"` still reports `2 passed` (ctest `f17_07_doctest`), with one
  stub file fewer in its line ending in `MESSAGE: stub files: <n>`.
- **Stop if:** `{TESTS} -tc="F17 07:*"` turns red on the replaced file (quote the failing check: the test of ticket 07
  is not edited here; if it pins something a real stage cannot keep, that is a defect of ticket 07 to report);
  `post_f17_chain.h` declares the factory without the `const PostSettings &` parameter (ticket 07 differs from
  conventions rule R1: report its signature, do not add a parameter there); a member of `PostStageIO` named in Contracts
  (`color`, `outputWidth`, `outputHeight`, `blocks`, `corrupt`, `fused`) is missing; the metal-cpp headers have no
  `MTL::TextureType3D` or no `copyFromBuffer` overload with the nine arguments of Contracts.

### Step 5 — Argument check
- **Do:** Run `{PY} tools/f17_smoke.py plan --ticket 45 --argv-json {OUT}/45.json`, then `{ARGS} {OUT}/45.json`.
- **Green:** the checker prints `ACCEPT GRD-S1` and `ACCEPT GRD-S2` and exits 0.
- **Stop if:** an entry is `REFUSED` (quote the message).

### Step 6 — Smoke on the device
- **Do:** Orchestrator at merge: `{PY} tools/f17_smoke.py run --ticket 45 --wait-lock` (it also regenerates the pipeline
  script).
- **Green:** `pass GRD-S1`, `pass GRD-S2`, `SMOKE PASS`. The controls of the two gates run with their manifest rows (ticket
  00b): the control of GRD-S1 prints `Fatal: --grade-lut tests/f17/data/missing.cube: cannot read the file` and exits 1.
- **Stop if:** the validation layer reports a message that names one of the three passes or
  the texture `Post grade LUT` (quote it in full: a missing barrier, a wrong format or a wrong copy layout); the log prints
  `GPU allocations` above 0 for the measured frames (the table was created after loading).

## Done when
1. `{TESTS} -tc="F17 45:*"` → `test cases: 5 | 5 passed | 0 failed`; ctest `f17_45_doctest` passes (writer, L1).
2. `{TESTS} -tc="F17 07:*"` → `2 passed`; ctest `f17_07_doctest` passes on the replaced stage file (writer, L1; rule R9).
3. `{SYNTAX}` → exit 0; the writer build compiled `shaders/post_display_ops.metal` into the shader library without a
   diagnostic that names it or the two shared headers; and the `{ARGS}` command of step 5 → exit 0 with two `ACCEPT`
   lines (writer, L0).
4. Orchestrator, L2: `SMOKE PASS` for ticket 45 (gates `GRD-S1`, `GRD-S2`). The kernels are compiled by the writer and
   executed for the first time here.

## Out of scope
Any formula (tickets 42, 43). The presence rules (ticket 44). Grain inside `post_fs` (ticket 46). Option parsing (ticket
03a). The numeric gates GRD-1 … GRD-5, LNS-1, LNS-2 (tickets 49, 49b), which also check that the three pass names appear in
the report. The body of `addFusedDisplay`, the fused kernel and its pipelines (tickets 51, 52). Changing the lookup switch
(ticket 42 owns it). The archive inventory (ticket 92).

## Cold-read answer key
- Files touched: the seven files of `owns` (one of them the stub created by ticket 07; one of them a stub this ticket
  creates for ticket 52).
- First red test: `F17 45: the shader has three bounds-checked kernels that call the shared functions`; it builds and fails
  by value because the shader file cannot be opened (the red run reports 5 failed cases of 5).
- Command that proves the ticket is written: `{TESTS} -tc="F17 45:*"` reporting 5 passed, `{TESTS} -tc="F17 07:*"`
  reporting 2 passed, then `{SYNTAX}` and `{ARGS}`; the ctests are `f17_45_doctest` and `f17_07_doctest`.
- What ticket 07's sites test still checks in the replaced file: one thing, the factory definition up to
  `(MetalContext &`, exactly once; this ticket does not edit that test.
- Who compiles the shader first: the writer's own build (every macOS build compiles every `shaders/*.metal`); the two
  shared headers were compiled as MSL before, by the probes of tickets 42 and 43.
- Where the first operator's input comes from while encoding: the member `input_`, stored by `addToGraph` from `io.color`.
- How the table path reaches the stage: `--grade-lut` → `PostSettings::grade.lutPath` (ticket 03a) → the factory argument →
  the constructor calls `loadLut`.
- Where the table size comes from: the file (`CubeLut::size`, checked with `cubeLutEngineSize`); the kernel reads
  `lut.get_width()`.
- Which lookup `post_grade` computes: the tetrahedral one of ticket 42 (`postLutTetra`, four `lut.read(`, `postLutBlend4`),
  D11 as amended 2026-12-17; `lut.sample(` sits only in the `#else` branch of the switch, which is 0.
- Where does the corruption mask come from: `io.corrupt` → `displayOpsCorruptMask` → one `u32` uploaded per pass and frame,
  bound as buffer 1.
- Who answers capture signal 28: the chain (after-stage point), not the stage.
- What `--post-chain fused` does with this ticket alone: the stub hook returns an invalid ref, so the explicit passes run.
- Stops: `PHOSPHOR_SOURCE_DIR`, the stub or the switch missing; the two `.cube` grammars disagree; arithmetic missing from
  the shared headers; the factory without settings; a `PostStageIO` member missing; `MTL::TextureType3D` or the
  nine-argument `copyFromBuffer` missing; ticket 07's sites test red on the replaced file; a compiler diagnostic in step
  3; an option refused; a validation diagnostic; allocations in measured frames.
