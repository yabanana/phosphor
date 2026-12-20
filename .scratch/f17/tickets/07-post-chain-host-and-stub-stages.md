```json plan-ticket
{
 "id": "07",
 "title": "Contract: the stage interface of the chain (PostStage, PostStageIO, PostChain declaration) and five stub stages",
 "epic": "F17.0",
 "kind": "contract",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "06",
   "why": "the header names PostChainRequest, PostChainExtent, PostFrameFacts, PostChainPlan and PostReconstruction of post_chain_rules.h"
  },
  {
   "id": "04",
   "why": "the factories take const PostSettings & and PostFrameBlocks names the five blocks of post_chain_layout.h"
  },
  {
   "id": "03a",
   "why": "PostStageIO uses PostFixture and PostDebugView of f17_names.h, and the debug-view contract names f17::pass::kDebugView"
  },
  {
   "id": "02",
   "why": "the five stub files are built through its glob src/platform/metal/post_f17_*.cpp and the test through tests/f17/07.cmake"
  }
 ],
 "needs": [],
 "decisions": [
  "D01",
  "D10",
  "D13",
  "D18"
 ],
 "lane": "foundation",
 "owns": [
  "src/platform/metal/post_f17_chain.h",
  "src/platform/metal/post_f17_dof.cpp",
  "src/platform/metal/post_f17_motion_blur.cpp",
  "src/platform/metal/post_f17_bloom.cpp",
  "src/platform/metal/post_f17_display_ops.cpp",
  "src/platform/metal/post_f17_fixture.cpp",
  "tests/f17/test_post_stage_stub_sites.cpp",
  "tests/f17/07.cmake"
 ],
 "anchors": [
  {
   "file": "shaders/atmosphere.metal",
   "find": "kernel void atmosphere_apply(",
   "why": "an existing kernel that reads the Depth32Float scene depth through texture2d<float, access::read>, the form every stage uses for depth"
  },
  {
   "file": "src/renderer/temporal_layout.h",
   "find": "PHOSPHOR_STATIC_ASSERT(sizeof(GPUTemporalParams) == 192",
   "why": "the block whose GPU address PostFrameBlocks::temporalParams carries (unjittered current and previous view-projection matrices)"
  },
  {
   "file": "src/platform/metal/metal_context.h",
   "find": "[[nodiscard]] UploadRing::Slice stagingAllocate(u64 size, u64 alignment = 256);",
   "why": "the loading-time upload path a stage constructor uses for its file (stagingAllocate, enqueueUpload, flushUploads)"
  },
  {
   "file": "tests/test_decal_sites.cpp",
   "find": "std::string readSource(const std::string& relative) {",
   "why": "how a doctest reads a source file of the repository through PHOSPHOR_SOURCE_DIR"
  }
 ],
 "tests": [
  {
   "id": "F17 07: the interface header declares the stage contract of rule R1",
   "level": "L1",
   "mutant": "declare makePostBloomStage(MetalContext &, PipelineCache &) without the settings: the count of its three-parameter declaration in post_f17_chain.h is 0 instead of 1"
  },
  {
   "id": "F17 07: each stub file defines its own factory once and is never present",
   "level": "L1",
   "mutant": "return true from present() in post_f17_dof.cpp: the count of 'return false;' in that file is 0 instead of 1"
  },
  {
   "id": "SYNTAX 07: the {SYNTAX} command of step 3 over the interface and the five stubs (a command, not a doctest case)",
   "level": "L0",
   "mutant": "declare PostStage::addToGraph with rg::FrameGraph &: {SYNTAX} stops with an error that names FrameGraph, a type that does not exist; the same mutant also fails doctest case 1 of section D (count of rg::FrameGraph 1 instead of 0, and of the declaration virtual rg::TextureRef addToGraph(rg::RenderGraph &graph, const PostStageIO &io) = 0; 0 instead of 1)"
  }
 ],
 "gates": [],
 "state": "frozen"
}
```

## Objective
One header declares everything a stage of the F17 chain implements and receives, and five stub files provide stages that are
never present, so that every effect ticket replaces exactly one file and reads an interface that no longer changes.

## Contracts
Rules R1, R3 and R6 of `.scratch/f17/conventions.md` are applied literally. Decisions: D01 (colour at output size, depth and
motion at render size, one mapping), D10 as amended (a stage that needs the sky motion reads the frame's
`GPUTemporalParams`), D13 (the host forwards `fused`), D18 as amended (the chain input is pre-exposed RGBA16Float).

Split of the draft (rule R6, open item E16): this ticket owns the interface header and the five stubs (eight files; the five
stubs are files of one mechanical kind). The implementation of `PostChain`, the pre-exposure kernel and their test are ticket
07a. The header declares `PostChain` completely (public and private part) so that ticket 07a adds only a `.cpp`.

### A. `src/platform/metal/post_f17_chain.h`
Includes `core/types.h`, `core/launch_options.h`, `renderer/f17_names.h`, `renderer/post/post_settings.h`,
`renderer/post/post_chain_rules.h`, `rendergraph/render_graph.h`, `platform/metal/pipeline_cache.h`, `<Metal/Metal.hpp>`,
`<array>`, `<memory>`, `<string>`, `<string_view>`. `namespace phosphor`; forward declaration `class MetalContext;`.

```
inline constexpr u32 kPostDebugViewQuery = 0xF17D;   // not a capture id: PostStage::captureSource(kPostDebugViewQuery)

struct PostFrameBlocks {                 // GPU addresses of this frame's blocks; all 0 while the chain is inactive
    MTL::GPUAddress chain = 0;           // GPUPostChainParams (ticket 04)
    MTL::GPUAddress lens = 0;            // GPULensParams
    MTL::GPUAddress bloom = 0;           // GPUBloomParams
    MTL::GPUAddress motionBlur = 0;      // GPUMotionBlurParams
    MTL::GPUAddress displayOps = 0;      // GPUDisplayOpsParams
    u64 temporalParams = 0;              // GPU address of the frame's GPUTemporalParams (192 bytes, second anchor); 0 = the
                                         // frame has none: a stage that needs it treats 0 as "history invalid" (rule R1)
};
struct PostFixtureOutputs { rg::TextureRef depth, motion, unitExposure; };

struct PostStageIO {
    rg::TextureRef color;                // the HDR input of the stage: RGBA16Float, outputWidth x outputHeight, pre-exposed
    rg::TextureRef depth;                // reverse-Z depth, d = nearPlane / z, 0 at infinity; valid region renderWidth x
                                         // renderHeight at the top-left (the texture may be larger)
    rg::TextureRef motion;               // "Motion pixels": current -> previous, render pixels, +Y down, without jitter;
                                         // same valid region
    rg::TextureRef exposure;             // 1x1 R16Float: the multiplier that turned scene radiance into `color`
    u32 outputWidth = 0, outputHeight = 0, renderWidth = 0, renderHeight = 0;
    const PostFrameBlocks *blocks = nullptr;    // lives as long as the chain; read it only while encoding
    const PostSettings *settings = nullptr;     // the settings of the run; lives as long as the chain
    PostFixture fixture = PostFixture::None;
    bool fused = false;                         // --post-chain fused
    std::string_view corrupt;                   // empty, or a name of f17::corrupt::kCorruptions; lives as long as the chain
    PostDebugView debugView = PostDebugView::None;   // the view asked of the stages (f17EffectiveDebugView, ticket 03a)
    u32 debugViewLevel = 0;                     // the <n> of bloom-level:<n>
    PostFixtureOutputs *fixtureOut = nullptr;   // non-null only in the call to the fixture stage
};

class PostStage {
public:
    virtual ~PostStage() = default;
    virtual bool present(const PostSettings &settings) const = 0;      // false: the stage adds no pass
    virtual u64 version() const = 0;                                   // changes when its passes or resources change
    virtual rg::TextureRef addToGraph(rg::RenderGraph &graph, const PostStageIO &io) = 0;   // returns the stage output
    virtual rg::TextureRef captureSource(u32 signal) const = 0;        // invalid ref when the signal is not this stage's
};
std::unique_ptr<PostStage> makePostDofStage(MetalContext &, PipelineCache &, const PostSettings &);
std::unique_ptr<PostStage> makePostMotionBlurStage(MetalContext &, PipelineCache &, const PostSettings &);
std::unique_ptr<PostStage> makePostBloomStage(MetalContext &, PipelineCache &, const PostSettings &);
std::unique_ptr<PostStage> makePostDisplayOpsStage(MetalContext &, PipelineCache &, const PostSettings &);
std::unique_ptr<PostStage> makePostFixtureStage(MetalContext &, PipelineCache &, const PostSettings &);

class PostChain {
public:
    struct Config {
        PostChainRequest request;                       // ticket 06
        PostDebugView debugView = PostDebugView::None;  // f17EffectiveDebugView(options)
        u32 debugViewLevel = 0;
        bool debugViewOnScreen = false;                 // options.debugPostView != None: the view replaces the chain output
        std::string corrupt;                            // options.debugPostCorrupt
    };
    struct Frame {
        PostChainExtent extent;
        PostFrameFacts facts;
        PostReconstruction reconstruction = PostReconstruction::Native;
        u64 temporalParams = 0;                         // copied into PostFrameBlocks::temporalParams
    };
    struct Output { rg::TextureRef color, displayExposure; };   // both invalid: the chain added nothing

    static Config configFromOptions(const LaunchOptions &options);
    PostChain(MetalContext &context, PipelineCache &pipelines, Config config);
    ~PostChain();
    PostChain(const PostChain &) = delete;
    PostChain &operator=(const PostChain &) = delete;

    void prepareFrame(const Frame &frame);     // every frame, after the frame has begun and before the graph key is formed
    [[nodiscard]] u64 version() const { return version_; }
    Output addToGraph(rg::RenderGraph &graph, rg::TextureRef reconstructed, rg::TextureRef depth, rg::TextureRef motion,
                      rg::TextureRef exposure);
    [[nodiscard]] rg::TextureRef captureSource(u32 signal) const;   // of the last addToGraph
    [[nodiscard]] const PostChainPlan &plan() const { return plan_; }
    [[nodiscard]] bool stagePresent(u32 stage) const;               // the stage is in plan().stages
    [[nodiscard]] u32 passCount() const { return passCount_; }      // passes the last addToGraph added

private:
    void encodePreExposure(rg::PassContext &ctx, rg::TextureRef source, rg::TextureRef exposure);
    MetalContext &context_;
    PipelineCache &pipelines_;
    Config config_;
    pipe::PipelineHandle preExposure_{};
    MTL4::ArgumentTable *table_ = nullptr;
    std::unique_ptr<PostStage> fixtureStage_;
    std::array<std::unique_ptr<PostStage>, 4> stages_;     // index = POST_STAGE_* of ticket 06; null = not requested
    PostChainPlan plan_;
    std::array<u64, 5> stageVersions_{};
    u64 version_ = 1;
    PostFrameBlocks frameBlocks_;
    rg::TextureRef preExposed_, unitExposure_;
    std::array<rg::TextureRef, 5> slots_;                  // slot 0 = chain input, slot k = output of the k-th present stage
    u32 passCount_ = 0;
};
```

### B. Contracts of a stage (what every effect ticket may rely on and must respect)
1. **Construction (rule R1).** The chain calls a factory only for a stage the run requests (`postStageRequested` of ticket 06;
   the fixture factory only with `--post-fixture` other than `none`), once, before the first frame, with the settings of the
   run. A stage that needs a file (`settings.bloom.dirtPath`, `settings.grade.lutPath`) opens and uploads it in its
   constructor through `context.memory()` and the loading-time path of the third anchor (`stagingAllocate`,
   `enqueueUpload`, `flushUploads`). A file that cannot be read or parsed makes the constructor throw `std::runtime_error`
   with a message that contains the path; the application then ends with a non-zero status (ticket 07b proves it).
2. **Presence.** `addToGraph` is called only when `present(settings)` returned true in the `prepareFrame` of the same frame.
   It returns a valid texture of the format and size of `io.color`. `present` is false until every pipeline the stage needs is
   final (`PipelineCache::isFinal`). A stage whose set of passes or resources changes increments `version()`.
3. **Guides.** A stage reads depth and motion in MSL as `texture2d<float, access::read>` at integer render pixels
   (`.read(pixel).x` for depth, `.read(pixel).xy` for motion), never as `depth2d` and never through a sampler. The scene depth
   is Depth32Float, the fixture depth is R32Float (ticket 08b); the kernel at the first anchor reads the Depth32Float scene
   depth this way. The render pixel of an output pixel is `postOutputToRender` (ticket 05) with
   `GPUPostChainParams::renderToOutputX`, `renderToOutputY`, clamped to `[0, renderWidth − 1] × [0, renderHeight − 1]`.
4. **Jitter (open item F1).** The raster jitter of the frame is `GPUPostChainParams::jitterX`, `jitterY` of the block at
   `io.blocks->chain`: render pixels, +right and +down, 0 without jitter (and 0 in a fixture frame, ticket 06). Sign and
   meaning, stated here once for tickets 04, 06, 07a and every stage (read in the source: `GPUTemporalParams::jitter` is
   "raster displacement in pixels (+right, +down)", and `applyRasterJitter` of `src/renderer/history_registry.cpp` adds
   `(2x / width) · w` to clip x and subtracts `(2y / height) · w` from clip y): the whole raster is DISPLACED by +jitter, so
   a surface whose unjittered render position is `u` is drawn at `u + (jitterX, jitterY)`. Therefore the texel of render
   pixel `p` (depth, or any jittered render-size target) holds the scene at the unjittered position
   `p + 0.5 − (jitterX, jitterY)`; and a stage that looks up the unjittered position `u` reads the texel that contains
   `u + (jitterX, jitterY)` (it ADDS the jitter: ticket 25). The motion texture is without jitter.
5. **Temporal block (open item M2).** `io.blocks->temporalParams` is the GPU address of the frame's `GPUTemporalParams`
   (`currentViewProjection` and `previousViewProjection` are the unjittered matrices) or 0. A stage binds it only when it is
   not 0 and otherwise behaves as with `historyValid == 0`.
6. **Blocks are read while encoding.** The graph is declared only when its key changes, the addresses change every frame: a
   stage dereferences `io.blocks` inside its execution callback, never in `addToGraph`. The focus distance of the frame is
   `GPULensParams::focusDistance` of that block (a focus script changes it per frame); a stage never reads
   `settings->lens.focusDistance` for the frame's value.
7. **Exposure.** `io.exposure` is information (a stage that needs scene-referred radiance divides by it). No stage multiplies
   by it.
8. **Corruption.** `io.corrupt` is empty or one name of the closed list of ticket 03a whose stage is on (the launcher refuses
   every other case). A stage maps the names of ITS kernel ticket to its own flag bits and ignores every other name.
9. **Fused chain.** `io.fused` matters to the display-operator stage only: it then adds `Post fused display` in place of its
   up to three explicit passes (`postDisplayPassCount` of ticket 06; tickets 45 and 52).
10. **Debug view (rule R3; open items B8, M4, E12).** The owner of a view is `postDebugViewStage(io.debugView)` of ticket 06
    (`coc`, `dof-near`, `dof-far`: depth of field; `blur-vector`, `blur-tiles`: motion blur; `bloom-level`: bloom, level
    `io.debugViewLevel`). When `io.debugView` is a view the stage owns, the stage adds, after its other passes, exactly one
    more pass named `f17::pass::kDebugView` ("Post debug view") that writes the view into a texture it creates in that pass:
    RGBA16Float, `io.outputWidth × io.outputHeight`, alpha 1; which channel holds which quantity and unit is stated by the
    stage's ticket. The pass changes neither the stage output nor any other texture. A stage ignores a view it does not own.
    `captureSource(25)`, `captureSource(26)` and `captureSource(27)` return that view texture when the stage added the pass
    for the view of that signal (`coc`, `blur-vector`, `blur-tiles`) in the last `addToGraph`, otherwise an invalid ref;
    `captureSource(kPostDebugViewQuery)` returns it for whichever view the stage added, otherwise an invalid ref. The view
    request is fixed for a run; the pass exists only in frames where the stage is present, and a change of presence reaches the
    graph key through `PostChainPlan` (ticket 07a, section A, `prepareFrame` item 2, written in its step 3: `++version_` when the
    plan or a stage version changes). A stage need not change `version()` for the view pass; its `version()` must not depend
    on state that `addToGraph` sets (ticket 24).
11. **Fixture stage.** It additionally fills `*io.fixtureOut` with three valid textures: depth (R32Float, render size), motion
    (RG16Float, render size) and a 1×1 R16Float texture holding 1.0; its return value is the fixture colour (RGBA16Float,
    output size). For that call `io.color` is the reconstructed HDR and `io.exposure` the real exposure texture (unused by
    the fixture).

**A rule for the portable graph tests of the stage tickets** (it is not a twelfth contract of the interface and is not part
of the comment block of step 2; tickets 12, 23, 33, 44, 52 and every ticket that feeds `PostStageIO` refs to a declaration
function in a doctest follow it): a texture a test hands to a pass as an INPUT is imported with
`rg::ImportContentsDefined` (alone, or or-ed with `rg::ImportPerFrame`), or is the output of a producer pass the test adds
first. Read in `src/rendergraph/render_graph.cpp`, `RenderGraph::addRead`: `if (version == 0 && !(r.imported &&
(r.importFlags & ImportContentsDefined)))` stores the error `… read before anything wrote it` and does NOT record the read,
and `rg::compile` then returns that error; `ImportContentsDefined = 1u << 0`, `ImportOutput = 1u << 1` and
`ImportPerFrame = 1u << 2` are separate bits (`src/rendergraph/render_graph.h`). In the engine the refs of `PostStageIO`
are versions that an earlier pass of the frame has written (the reconstruction, the visibility passes, the `Exposure`
pass), so a stage never reads version 0 there; a test has no such producer. Every such test also checks
`graph.errors().empty()` after the declaration, so a refused read is seen where it happens.

### C. The five stub files
Each of `post_f17_dof.cpp`, `post_f17_motion_blur.cpp`, `post_f17_bloom.cpp`, `post_f17_display_ops.cpp`,
`post_f17_fixture.cpp` includes `platform/metal/post_f17_chain.h` and defines, in an anonymous namespace inside
`namespace phosphor`, one `final` class deriving from `PostStage` with `present` returning `false` (written `return false;`),
`version` returning `0`, `addToGraph` returning `io.color`, `captureSource` returning `rg::TextureRef{}`; and outside the
anonymous namespace its factory (`makePostDofStage`, `makePostMotionBlurStage`, `makePostBloomStage`,
`makePostDisplayOpsStage`, `makePostFixtureStage` in this order of files), with the three parameters of section A unnamed (except `settings` in the two factories named below),
returning `std::make_unique` of that class. The first line of each file is the comment
`// F17 ticket 07: stub stage, never present. The integration ticket of this stage replaces this file.`
Two stubs honour the file part of contract B.1 already, so that the exit status of a missing file is proven on the device at
the merge of ticket 07b (the control of its smoke CHN-S1) and stays proven when the stub is replaced. Their factory names
its third parameter `settings`, includes `<fstream>`, `<stdexcept>` and `<string>`, and starts with one statement:
- `post_f17_bloom.cpp`: `if (!settings.bloom.dirtPath.empty() && !std::ifstream(settings.bloom.dirtPath, std::ios::binary))
  throw std::runtime_error("--bloom-dirt: cannot read " + settings.bloom.dirtPath);`
- `post_f17_display_ops.cpp`: `if (!settings.grade.lutPath.empty() && !std::ifstream(settings.grade.lutPath,
  std::ios::binary)) throw std::runtime_error("--grade-lut: cannot read " + settings.grade.lutPath);`
The stage that replaces such a stub keeps the refusal: its message still contains the path as it was given on the command
line.
The tickets that replace them (each lists its file in `owns` and `shares`): 24 (`post_f17_dof.cpp`), 34
(`post_f17_motion_blur.cpp`), 13 (`post_f17_bloom.cpp`), 45 (`post_f17_display_ops.cpp`), 08b (`post_f17_fixture.cpp`).
**What a replacing ticket keeps and reruns** (the five tickets copy this line into the green of the step that replaces
the stub; conventions rule R9): the file contains the text `makePost<N>Stage(MetalContext &` exactly once — its factory
definition, with the return type and the three parameter types of section A; parameter names are free
(`MetalContext &context, PipelineCache &pipelines, const PostSettings &settings`), and the file may include
`platform/metal/post_f17_chain.h` directly or through its own header — and no longer contains the text
`stub stage, never present`; after the replacement `{TESTS} -tc="F17 07:*"` still reports `2 passed` (ctest
`f17_07_doctest`), and its line ending in `MESSAGE: stub files: <n>` shows `n` one smaller than before the replacement
(5 at the merge of this ticket, 4 after the first replacement, 0 after the fifth). None of them edits
`test_post_stage_stub_sites.cpp`.

### D. Source-sites test (`tests/f17/test_post_stage_stub_sites.cpp`)
Reads files as at the last anchor (`std::string(PHOSPHOR_SOURCE_DIR) + "/" + relative`) and counts non-overlapping occurrences
of literal strings. Both cases first `REQUIRE` that every file was read (its text is not empty). The local `readSource` of
this test returns the empty string for a file that cannot be opened (no `REQUIRE(in.good())` inside it, unlike the helper of
the anchor), so the `REQUIRE` that fails in the red run is the case's own. The test file holds exactly these two doctest cases;
the third entry of the JSON `tests`, `SYNTAX 07: …`, is the `{SYNTAX}` command of step 3, not a doctest case, and
`{TESTS} -tc="F17 07:*"` matches 2 cases.
1. header — in `src/platform/metal/post_f17_chain.h`: `class PostStage {` 1;
   `virtual rg::TextureRef addToGraph(rg::RenderGraph &graph, const PostStageIO &io) = 0;` 1;
   `virtual rg::TextureRef captureSource(u32 signal) const = 0;` 1; `u64 temporalParams = 0;` 2 (the frame blocks and
   `PostChain::Frame`); for each of the five names `<N>` in `Dof`, `MotionBlur`, `Bloom`, `DisplayOps`, `Fixture`:
   `std::unique_ptr<PostStage> makePost<N>Stage(MetalContext &, PipelineCache &, const PostSettings &);` 1;
   `PostFixtureOutputs *fixtureOut = nullptr;` 1; `bool debugViewOnScreen = false;` 1; `rg::FrameGraph` 0.
2. stubs — for each of the five files with its own name `<N>`, ONE check is made whatever the file holds:
   `makePost<N>Stage(MetalContext &` occurs exactly 1 time (the text starts at the name and stops after the first
   ampersand, so it matches a factory with unnamed parameters, `(MetalContext &, PipelineCache &, …`, and one that names
   them, `(MetalContext &context, PipelineCache &pipelines, …`, as every real stage must to hand them to its class; it
   does not depend on where the return type is written, nor on which header the file includes).
   Every other check is made only for a file whose text still contains `stub stage, never present`:
   `#include "platform/metal/post_f17_chain.h"` 1 (a real stage may reach that header through its own header instead);
   `return false;` 1; `addPass(` 0; `request(` 0; for each of the four OTHER names `<M>`: `makePost<M>Stage(` 0;
   `throw std::runtime_error(` once in `post_f17_bloom.cpp` (with `"--bloom-dirt: cannot read "` once) and once in
   `post_f17_display_ops.cpp` (with `"--grade-lut: cannot read "` once), and 0 times in the three other stubs.
   A stub is replaced later by its integration ticket and this case stays green then without being edited: the one
   always-on check holds for any file that defines its factory once with `MetalContext &` as the first parameter type
   (review finding 07 B1: the earlier form pinned the unnamed parameters and the direct include, which a real stage does
   not keep). At the merge of this ticket all five files hold the stub comment, so all five are checked in full. The case
   counts those files in `n` and prints it with `MESSAGE("stub files: " << n);` after its checks — `MESSAGE`, not `INFO`:
   doctest shows an `INFO` text only when an assertion of its scope fails (`DOCTEST_INFO` is a context scope), while
   `MESSAGE` is logged at once in a passing run without `-s` (`DOCTEST_MESSAGE` → `DOCTEST_ADD_MESSAGE_AT(…, is_warn, …)`,
   printed by `ConsoleReporter::log_message`; precedent: `MESSAGE("PAR-2: " << …)` in `tests/test_particle_resim.cpp`).
   The console prints it as `<path>/tests/f17/test_post_stage_stub_sites.cpp:<line>: MESSAGE: stub files: <n>`.

## Steps
### Step 1 — Sites test (red)
- **Do:** Write `tests/f17/07.cmake` with the one line `f17_add_doctest(07 test_post_stage_stub_sites.cpp)` (helper of ticket 02;
  ctest `f17_07_doctest`) and the test of section D.
- **Red:** `{TESTS} -tc="F17 07:*"` builds and reports `test cases: 2 | 0 passed | 2 failed` (both `REQUIRE` fail: the files
  do not exist, the text read is empty).
- **Green:** the red run above, recorded before any file of sections A and C exists.
- **Stop if:** the run passes: the test does not read from `PHOSPHOR_SOURCE_DIR`.

### Step 2 — The interface header
- **Do:** Write `src/platform/metal/post_f17_chain.h` exactly as in section A, with the eleven contracts of section B as a
  comment block above `class PostStage` (one line per contract, each ending with the ticket that relies on it). The block
  is exactly these eleven lines, in this order, directly above the class:
  ```
  // B1 construction: once per requested stage before frame 1; an unreadable file throws with its path (tickets 07b, 13, 45)
  // B2 presence: addToGraph only after present() was true; output has the format and size of io.color (ticket 07a)
  // B3 guides: depth and motion are texture2d<float, access::read>, read at integer render pixels (tickets 24, 34)
  // B4 jitter: GPUPostChainParams::jitterX, jitterY, render pixels, +right +down; the raster moves by it (ticket 25)
  // B5 temporal block: io.blocks->temporalParams is the GPUTemporalParams address, 0 = history invalid (ticket 34)
  // B6 blocks: dereference io.blocks only in the execution callback; focus distance from GPULensParams (ticket 24)
  // B7 exposure: io.exposure is information; divide by it for scene radiance, never multiply (ticket 07a)
  // B8 corruption: map only the names of the stage's own kernel ticket, ignore every other name (tickets 13, 24, 34, 45)
  // B9 fused chain: io.fused matters to the display-operator stage only (tickets 45, 52)
  // B10 debug view: the owner adds a last pass f17::pass::kDebugView, RGBA16Float, output size, alpha 1 (tickets 13, 24, 34)
  // B11 fixture stage: fills *io.fixtureOut with depth, motion and a 1x1 texture holding 1.0 (ticket 08b)
  ```
  The block contains none of the literals that case 1 of section D counts (`class PostStage {`, `u64 temporalParams = 0;`,
  `bool debugViewOnScreen = false;`, `rg::FrameGraph`, the two `virtual` declarations, `PostFixtureOutputs *fixtureOut =
  nullptr;`, the five factory declarations): a comment that held one would change its count. Checked over the eleven lines
  above with `python3 -I` counting each of those literals with `str.count`: total 0.
- **Green:** `{TESTS} -tc="F17 07: the interface header*"` reports 1 passed; `{TESTS} -tc="F17 06:*"` still reports 17 passed
  (the header of ticket 06 was not changed).
- **Stop if:** `post_chain_rules.h` lacks one of `PostChainRequest`, `PostChainExtent`, `PostFrameFacts`, `PostChainPlan`,
  `PostReconstruction` (ticket 06 differs from its contract: name the missing type).

### Step 3 — The five stubs
- **Do:** Write the five files of section C.
- **Green:** `{TESTS} -tc="F17 07:*"` reports `test cases: 2 | 2 passed | 0 failed` and prints a line ending in
  `MESSAGE: stub files: 5` (all five stubs checked in full), and
  `rg -c "stub stage, never present" src/platform/metal` lists the five stub files with the count 1 each (no stub check was
  skipped); `{SYNTAX}` exits 0 (it type-checks every
  `src/platform/metal/*.cpp`, these five included); the application of the writer build links:
  `tools/f16_build.sh f16-writer --target phosphor` exits 0 (`phosphor` is the application target, `add_executable(phosphor`
  in `cmake/App.cmake`, which also adds the `post_f17_*.cpp` glob of ticket 02 to it; `tools/f16_build.sh` passes the extra
  arguments to `cmake --build --preset f16-writer`). No one calls the factories yet, each is defined once.
- **Stop if:** `{SYNTAX}` reports an error inside `post_f17_chain.h` that is caused by a type of `<Metal/Metal.hpp>` missing
  from the stubs of the syntax check (`MTL::GPUAddress`, `MTL4::ArgumentTable`): report the type; do not replace it by
  another type. Or the link reports a duplicate `makePost…Stage` symbol (a stub is built twice: the glob of ticket 02 and
  an explicit list both name it; report it, do not edit a build file).

## Done when
ctest `f17_07_doctest` passes (it runs `{TESTS} -tc="F17 07:*"`: 2 cases, 0 failed); `{TESTS} -tc="F17 07:*"` run directly
(or `ctest -V -R f17_07_doctest`; plain ctest shows no output for a passing test) prints a line ending in
`MESSAGE: stub files: 5`; `{SYNTAX}` exits 0; the application of
the writer build links (`tools/f16_build.sh f16-writer --target phosphor` exits 0). Writer, levels L0 and L1. No device run belongs to this ticket: nothing constructs a stage before
ticket 07b.

## Out of scope
The implementation of `PostChain` and the pre-exposure kernel (ticket 07a). Constructing the chain, the graph key, the capture
wiring and the report (ticket 07b). The fixture pass (tickets 08a, 08b). Every effect pass and every view encoding (the stage
tickets 13, 24, 34, 45). The registry of corruption names (ticket 03a).

## Cold-read answer key
- Files touched: the eight files of `owns`.
- First red test: `F17 07: the interface header declares the stage contract of rule R1` (the file read is empty, the
  `REQUIRE` fails); the red run reports 2 failed of 2.
- What a factory receives: the context, the pipeline cache and the settings of the run (with the two file paths).
- Where a stage finds the jitter: `GPUPostChainParams::jitterX`, `jitterY` at `io.blocks->chain`; the temporal block:
  `io.blocks->temporalParams`, 0 = none.
- Which pass shows a debug view and who adds it: `Post debug view`, added by the stage that owns the requested view.
- What a stub does when asked for a pass: nothing; `present` is false, so `planPostChain` never lists it.
- What the sites test still checks in a file that replaced a stub: one thing, the text `makePost<N>Stage(MetalContext &`
  exactly once (named parameters and an indirect include of the chain header both pass); tickets 08b, 13, 24, 34 and 45 rerun `{TESTS} -tc="F17 07:*"` after replacing their stub.
- How a replacing ticket sees its effect: the line ending in `MESSAGE: stub files: <n>` (printed by `MESSAGE`, so it appears
  in a passing run) shows one file fewer: 5 at this ticket, then 4, 3, 2, 1, 0.
- Command that proves the ticket is written: ctest `f17_07_doctest` passing with 2 cases, `{SYNTAX}` exiting 0, and
  `tools/f16_build.sh f16-writer --target phosphor` exiting 0 (the application links).
- Stops: missing type of ticket 06; a Metal type missing from the syntax-check stubs; duplicate factory symbol.
