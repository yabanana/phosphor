```json plan-ticket
{
 "id": "07b",
 "title": "Insertion and identity: the one hook before Display tone map, the graph key member, engine construction, capture and report wiring",
 "epic": "F17.0",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "07a",
   "why": "the engine constructs the PostChain that ticket 07a implements (post_f17_chain.cpp); without it the application does not link"
  },
  {
   "id": "07",
   "why": "the interface header post_f17_chain.h (PostChain::Config, Frame, Output) and the stub stages, two of which throw for an unreadable file (gate CHN-S1's control)"
  },
  {
   "id": "06",
   "why": "PostFrameFacts (jitter, exposure, focus distance), PostChainExtent, PostReconstruction and the POST_STAGE_* indices the engine fills and reads"
  },
  {
   "id": "01",
   "why": "gate CHN-1 compares the captures of this commit with the frozen baselines and binaries of ticket 01"
  },
  {
   "id": "03a",
   "why": "the engine reads LaunchOptions::fovYDegrees, f17ChainRequested, f17FocusDistanceAtFrame, the capture ids of f17_names.h and relies on the refusals that keep an F17 capture signal from an absent producer"
  },
  {
   "id": "03b",
   "why": "the engine calls fillF17ReportState and fills the runtime fields of PostReport"
  },
  {
   "id": "09f",
   "why": "the argv of gates CHN-1, CHN-2 and CHN-3 are the commands and runner keys ticket 09f owns (tools/f17_chain_check.py identity, keys chain-absent and chain-exposure-*)"
  },
  {
   "id": "02",
   "why": "07b.cmake registers its test through the helper f17_add_doctest that ticket 02 adds"
  },
  {
   "id": "09b",
   "why": "tools/f17_smoke.py runs the gates CHN-S1, CHN-S2 and CHN-S3 at the merge of this ticket and starts the targeted update of ticket 92b (row chain)"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [
  "D01",
  "D03",
  "D14",
  "D18",
  "D19"
 ],
 "lane": "foundation",
 "owns": [
  "src/app/engine.cpp",
  "src/app/engine.h",
  "src/platform/metal/post_processor.cpp",
  "src/platform/metal/post_processor.h",
  "tests/f17/test_post_chain_hook_sites.cpp",
  "tests/f17/07b.cmake"
 ],
 "anchors": [
  {
   "file": "src/platform/metal/post_processor.cpp",
   "find": "[this](PassContext &ctx) { encodeUpscale(ctx); });",
   "why": "the end of the reconstruction statement: the hook is the next statement"
  },
  {
   "file": "src/platform/metal/post_processor.cpp",
   "find": "\"Display tone map\", PassType::Raster,",
   "why": "the display pass: the hook is before it, and its two bindings change"
  },
  {
   "file": "src/platform/metal/post_processor.cpp",
   "find": "b.read(output_, Usage::ShaderRead, StageFragment);",
   "why": "the declared read of the display pass that becomes the read of the chain output"
  },
  {
   "file": "src/platform/metal/post_processor.cpp",
   "find": "t->setTexture(static_cast<MTL::Texture*>(ctx.texture(output_))->gpuResourceID(), 0);",
   "why": "the HDR binding of the display pass"
  },
  {
   "file": "src/platform/metal/post_processor.cpp",
   "find": "t->setTexture(views_[view_].exposure->gpuResourceID(), 1);",
   "why": "the exposure binding of the display pass, replaced by the unit exposure when the chain ran (D18)"
  },
  {
   "file": "src/platform/metal/post_processor.h",
   "find": "rg::TextureRef input_, depth_, motion_, reactive_, output_, exposure_;",
   "why": "where the three new members are declared"
  },
  {
   "file": "src/platform/metal/post_processor.h",
   "find": "[[nodiscard]] rg::TextureRef exposureInput()const{return input_;}",
   "why": "the public part where setChain is declared"
  },
  {
   "file": "src/platform/metal/post_processor.h",
   "find": "[[nodiscard]] float manualExposure() const { return params_.manualExposure; }",
   "why": "the manual exposure factor the engine copies into PostFrameFacts::exposure when automatic exposure is off"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "post_->prewarm(context_->width(), context_->height());",
   "why": "the construction of the post processor, inside Engine::Engine: the chain is constructed right after it"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "post_.reset();",
   "why": "the teardown order: the chain is released right before the post processor"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "std::make_unique<Camera>(glm::radians(60.0f)",
   "why": "the one place the vertical field of view of the engine camera is set: --fov-y is applied here"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "const GraphKey key{width,",
   "why": "the statement that forms the graph key in Engine::frame: the chain is prepared directly BEFORE it (the draft's anchor prepareF16Transparency(renderWidth, renderHeight); no longer occurs: the call gained a third argument)"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "GPUTemporalParams temporal{};",
   "why": "the temporal parameters of the frame (jitter, deltaTime, historyValid), filled before the key is formed and copied into the chain's frame facts"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "transparency_ ? transparency_->version() : 0};",
   "why": "the end of the graph key initialiser, where the new entry is appended"
  },
  {
   "file": "src/app/engine.h",
   "find": "u64 transparencyResources = 0;",
   "why": "the last member of GraphKey, after which the new member is appended"
  },
  {
   "file": "src/app/engine.h",
   "find": "std::unique_ptr<PostProcessor> post_;",
   "why": "where the chain member is declared"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "if(linearCapture_)linearCapture_->addToGraph(frameGraph_,",
   "why": "the existing capture source selection, which must skip the F17 signals"
  },
  {
   "file": "src/app/engine.cpp",
   "find": ": visibility_->addPresent(frameGraph_, drawableRef_);",
   "why": "the end of the statement that declares the post passes: the F17 capture source is added right after it"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "linearCapture_->prepareFrame(frame.slot,frame.index,renderWidth,renderHeight,metadata);",
   "why": "the capture extent of the frame, which is the output size for an F17 signal"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "linearCapture_->reserve(reserveWidth, reserveHeight);",
   "why": "the readback buffers reserved before the main loop (rule O7): the output size for an F17 signal"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "if(linearCapture_&&options_.captureLinearSignal>=6)pipelines_->waitAllFinal();",
   "why": "a run that captures a signal with an id of 6 or more waits for every pipeline in each frame, before the chain is prepared: an F17 capture never meets a stage whose pipelines are still compiling"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "displayEDR_ = display.edr;",
   "why": "where the display headroom of the frame is read from the screen: the forced headroom of --debug-display-headroom is applied on the next line"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "fillF16ReportState(options_, facts, report);",
   "why": "where the report state is filled: the F17 call follows it"
  },
  {
   "file": "src/main.cpp",
   "find": "} catch (const std::exception& e) {",
   "why": "an exception thrown while the engine is constructed or runs ends the process with EXIT 1: the proof by source that a stage constructor that throws gives a non-zero exit status"
  },
  {
   "file": "src/main.cpp",
   "find": "LOG_ERROR(\"Fatal: %s\", e.what());",
   "why": "the log line the control of CHN-S1 reads: Fatal: followed by the message, which names the file"
  },
  {
   "file": "src/platform/metal/post_processor.cpp",
   "find": "std::printf(\"EXPOSURE view %u | target %.6f reference %.6f adapted %.6f | histogram %s | %s\\n\", view_,",
   "why": "the line gate CHN-3 reads, printed every frame under --debug-visibility"
  },
  {
   "file": "tests/test_decal_sites.cpp",
   "find": "std::string readSource(const std::string& relative) {",
   "why": "how a doctest reads a source file through PHOSPHOR_SOURCE_DIR"
  }
 ],
 "tests": [
  {
   "id": "F17 07b: the chain hook sits between the reconstruction and the display pass",
   "level": "L1",
   "mutant": "insert the hook after the display pass: the position of 'chain_->addToGraph(' is larger than that of the display pass name instead of smaller"
  },
  {
   "id": "F17 07b: the graph key ends with the chain version",
   "level": "L1",
   "mutant": "append the member to the struct but not to the initialiser: engine.cpp still holds 'transparency_ ? transparency_->version() : 0};' once instead of never"
  },
  {
   "id": "F17 07b: the engine constructs, prepares and releases the chain once",
   "level": "L1",
   "mutant": "call postChain_->prepareFrame after the key is formed: its position is larger than that of 'const GraphKey key{width,' instead of smaller"
  },
  {
   "id": "F17 07b: a stage constructor that throws ends the process with a non-zero status",
   "level": "L1",
   "mutant": "construct the chain lazily in Engine::frame inside a try block that logs and continues: 'std::make_unique<PostChain>(' lies after 'Engine::~Engine() {' instead of before it"
  },
  {
   "id": "F17 07b: Metal syntax check of the engine and post processor edits",
   "level": "L0",
   "mutant": "call post_->setChain in engine.cpp without declaring it in post_processor.h: the check stops with an error that names setChain"
  }
 ],
 "gates": [
  {
   "id": "CHN-S1",
   "level": "L2",
   "metric": "smoke run with --post and every F17 option at its default, judged by tools/f17_smoke.py: exit marker, API-validation log against the allowlist, pipeline failures",
   "threshold": "EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with --grade-lut naming a file that does not exist: the display-operator stage throws in its constructor (rule R1), the log holds the line 'Fatal: ' with the path and the process ends with status 1 (open item B14: the exit status of a stage constructor that throws)",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync"],
   "expect_exit": 0,
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--grade-lut", "build/f17-absent/none.cube"],
   "control_expect_exit": 1,
   "control_expect_regex": "Fatal: .*build/f17-absent/none\\.cube",
   "timeout": 600
  },
  {
   "id": "CHN-S2",
   "level": "L2",
   "metric": "smoke run with --debug-post-corrupt identity-offset (the chain host, the Post pre-exposure pass and the unit exposure in Display tone map execute; no stage is present), judged by tools/f17_smoke.py",
   "threshold": "EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with the corruption name not-a-corruption, which is not in the closed list of ticket 03a (rule R3): the launcher refuses it, the log names --debug-post-corrupt and the name, and the process ends with status 1",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--debug-post-corrupt", "identity-offset"],
   "expect_exit": 0,
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--debug-post-corrupt", "not-a-corruption"],
   "control_expect_exit": 1,
   "control_expect_regex": "--debug-post-corrupt.*not-a-corruption",
   "timeout": 600
  },
  {
   "id": "CHN-S3",
   "level": "L2",
   "metric": "smoke run with --fov-y 30 and a linear capture of signal post-input (id 21) at the output size, judged by tools/f17_smoke.py",
   "threshold": "EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with the capture signal post-dof (id 22) while --dof is off: ticket 03a refuses a signal whose stage is absent (rule R3), the log names --capture-linear-signal and the process ends with status 1 (never a black capture)",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--debug-post-corrupt", "identity-offset", "--fov-y", "30", "--capture-linear", "{OUT}/post-input.pfm", "--capture-linear-frame", "3", "--capture-linear-signal", "post-input"],
   "expect_exit": 0,
   "expect_regex": "Linear HDR capture 1280x720 frame 3",
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--debug-post-corrupt", "identity-offset", "--fov-y", "30", "--capture-linear", "{OUT}/post-dof.pfm", "--capture-linear-frame", "3", "--capture-linear-signal", "post-dof"],
   "control_expect_exit": 1,
   "control_expect_regex": "--capture-linear-signal",
   "timeout": 600
  },
  {
   "id": "CHN-1",
   "level": "L3",
   "metric": "with every F17 option at its default: pixels that differ from the baselines of ticket 01 in the eight captures of tools/visual_check.sh and in the five cases of tools/f16_exact.sh (.pfm by sha256, .png by image_diff), native and forced Apple9; computed by the command identity of tools/f17_chain_check.py (ticket 09f)",
   "threshold": "0 px in every capture, 0 different .pfm files (the command exits 0)",
   "threshold_value": 0,
   "control": "the command identity with --control: the case sponza-d2 of tools/f16_exact.sh (the one --post case of the baseline) run with --debug-post-corrupt identity-offset: its .png must differ (image_diff exit 1) and its .pfm must stay equal (the .pfm is the scene radiance captured before the chain, which identity-offset cannot reach; ticket 09f); the command prints CONTROL FAILS sponza-d2 and exits 1",
   "argv": ["{PY}", "tools/f17_chain_check.py", "identity", "--binary", "{APP}", "--out", "build/f17-check/CHN-1", "--wait-lock"],
   "expect_exit": 0,
   "control_argv": ["{PY}", "tools/f17_chain_check.py", "identity", "--binary", "{APP}", "--out", "build/f17-check/CHN-1-control", "--control", "--wait-lock"],
   "control_expect_exit": 1,
   "control_expect_regex": "CONTROL FAILS sponza-d2",
   "timeout": 7200
  },
  {
   "id": "CHN-2",
   "level": "L3",
   "metric": "with --post and every F17 option at its default (runner key chain-absent of ticket 09f): occurrences of the string 'Post ' in the Graphviz dump of --dump-graph, the value of post.passes in the report, and the dump compared byte by byte with the dump of the baseline binary of ticket 01 for the same argv",
   "threshold": "0 occurrences, post.passes equal to 0, post.pre_exposed false, the two dumps identical",
   "threshold_value": 0,
   "control": "the runner control identity-offset of the key (the same argv with --debug-post-corrupt identity-offset): the dump holds the pass label 'Post pre-exposure', post.passes is 1 and the dump differs from the baseline dump, so the evaluator fails on the control folder",
   "argv": ["{PY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/CHN-2", "--only", "chain-absent", "--wait-lock"],
   "expect_exit": 0,
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/CHN-2", "--key", "chain-absent", "--control", "identity-offset"],
   "control_expect_exit": 1,
   "timeout": 600
  },
  {
   "id": "CHN-3",
   "level": "L3",
   "metric": "automatic exposure with an effect switched on (--bloom on): the in-engine exposure check of --debug-visibility on every frame, and the EXPOSURE lines of the run compared as text with those of the same run without the effect (D03); runner keys chain-exposure-plain, chain-exposure-repeat (the A/A row) and chain-exposure-bloom of ticket 09f",
   "threshold": "every EXPOSURE line ends with PASS, each run ends with EXIT 0, and the EXPOSURE lines of the three runs are textually identical (0 differing lines)",
   "threshold_value": 0,
   "control": "the runner control exposure-corrupt of key chain-exposure-bloom (the same argv with the existing fault --debug-exposure-corrupt, which adds max(1, 0.1 x target) to the exposure target): the EXPOSURE lines end with FAIL and the run exits 1; and the evaluator's own control one-character, which changes one digit of one line and must be seen as a difference",
   "argv": ["{PY}", "tools/f17_check.py", "run", "--binary", "{APP}", "--out", "build/f17-check/CHN-3", "--only", "chain-exposure-plain", "--only", "chain-exposure-repeat", "--only", "chain-exposure-bloom", "--wait-lock"],
   "expect_exit": 0,
   "control_argv": ["{PY}", "tools/f17_check.py", "control", "--out", "build/f17-check/CHN-3", "--key", "chain-exposure-bloom", "--control", "exposure-corrupt"],
   "control_expect_exit": 1,
   "timeout": 1800
  }
 ],
 "state": "reviewed"
}
```

## Objective
The chain of tickets 07 and 07a enters the frame at exactly one place, between the reconstruction and `Display tone map`;
with every F17 option at its default nothing is constructed, no pass is added and every image equals the baseline of
ticket 01.

## Contracts
Decisions: D01 (one position after reconstruction, the same for native, temporal and denoised reconstruction, because all
three reach the statement before `Display tone map`), D03 (the `Exposure` passes and their inputs are not touched: metering
reads the scene before the chain), D14 (owner: all off means no object, no pass, no pipeline, report object `post` with
`passes` 0), D18 as amended (when the chain ran, `Display tone map` is given the 1×1 unit exposure, so the exposure is
applied once; `shaders/post.metal` is not touched), D19 (owner: three smoke runs at the merge of this ticket). Rules R1, R3
and R6 of `.scratch/f17/conventions.md`: the graph-key member of the chain is added here (rule R1, open item E9).

### A. `PostProcessor` (`src/platform/metal/post_processor.h`, `.cpp`)
- Header: forward declaration `class PostChain;` in `namespace phosphor`; public, after the anchor `exposureInput`:
  `void setChain(PostChain *chain) { chain_ = chain; } // F17 ticket 07b: not owned; null = no chain`; private, after the
  anchor `rg::TextureRef input_, depth_, …`: `PostChain *chain_ = nullptr;` and
  `rg::TextureRef displayInput_, displayExposure_; // F17: what Display tone map reads`.
- `.cpp`: `#include "platform/metal/post_f17_chain.h"`. In `PostProcessor::addToGraph`, **the next statement after** the one
  that ends at the first anchor (`… encodeUpscale(ctx); });`) and before `g.addPass(` of `"Display tone map"`:
  ```
  // F17 ticket 07b: the one place the post chain enters the frame (D01). Without a chain, or while it adds nothing,
  // the display pass reads exactly what it read before.
  displayInput_ = output_;
  displayExposure_ = {};
  if (chain_) {
      const PostChain::Output chained = chain_->addToGraph(g, output_, depth_, motion_, exposure_);
      if (chained.color.valid()) {
          displayInput_ = chained.color;
          displayExposure_ = chained.displayExposure;
      }
  }
  ```
  At that point `output_` is the reconstructed HDR of all three paths (the external one assigns `output_ = reconstructed`, the
  other two write it in the `Temporal reconstruction` pass); `depth_` and `motion_` are `scene.depth()` and `scene.motion()`;
  `exposure_` is the imported 1×1 `Exposure` texture.
- In the setup of `Display tone map`: the anchor `b.read(output_, Usage::ShaderRead, StageFragment);` becomes
  `b.read(displayInput_, Usage::ShaderRead, StageFragment);`; the read of `exposure_` stays; one line is added after it:
  `if (displayExposure_.valid()) b.read(displayExposure_, Usage::ShaderRead, StageFragment);`.
- In its execution: `ctx.texture(output_)` of the fourth anchor becomes `ctx.texture(displayInput_)`; the fifth anchor becomes
  `t->setTexture(displayExposure_.valid() ? static_cast<MTL::Texture*>(ctx.texture(displayExposure_))->gpuResourceID() :
  views_[view_].exposure->gpuResourceID(), 1);`.
- Nothing else in the two files changes. `shaders/post.metal` is not touched: `post_fs` computes
  `postMap(value * exposure.read(uint2(0)).x, …)`, and the unit exposure makes that factor 1.0 (open item G7). Known limit,
  reported (open item E18): the sharpening branch of `post_fs` divides by `max(…, 0.01f)` before that multiply, so with
  `sharpening > 0` a chain-active frame is sharpened on pre-exposed values; no gate of this ticket compares a chain-active
  image with a chain-absent one.
- **Later edits of these two files (open item G5).** Ticket 46 edits the display part of `post_processor.cpp` after this
  ticket (grain in `post_fs`, `GPUPostParams` 64 → 80 bytes). It must list `src/platform/metal/post_processor.cpp` in its
  `owns` and `shares`, be blocked by this ticket, and keep the six strings case 1 of section C counts; it moves none of
  them. This ticket does not read or pin the size of `GPUPostParams`.

### B. Engine (`src/app/engine.h`, `src/app/engine.cpp`)
1. `engine.h`: forward declaration `class PostChain;`; member `std::unique_ptr<PostChain> postChain_; // F17 ticket 07b`
   on the line after the anchor `std::unique_ptr<PostProcessor> post_;`; in `GraphKey`, on the line after the anchor
   `u64 transparencyResources = 0; …`: `u64 postChainResources = 0; // F17 ticket 07b (D14): PostChain::version(); 0 without
   a chain`. It is the last member, directly before `bool operator==(const GraphKey&) const = default;`. No test, tool or
   plan file names a `GraphKey` member (`rg -n "GraphKey" tests tools` finds only one sentence of a battery record), so no pin
   moves.
2. `engine.cpp` includes: `core/launch_options_f17.h`, `renderer/f17_names.h`, `renderer/post/post_chain_rules.h`,
   `platform/metal/post_f17_chain.h`, `diagnostics/f17_report_state.h`.
3. Field of view: at the anchor `std::make_unique<Camera>(glm::radians(60.0f)` the first argument becomes
   `glm::radians(options_.fovYDegrees)`. The default 60 gives the same value (the same function on the same `float`; gate
   CHN-1 is the device proof). The other literals of 60 degrees are not touched (open item E14): `scene_viewer.cpp` (the
   corpus rig derives its distance from its own constant; ticket 03a refuses `--fov-y` with `--corpus-rig`), the default of
   the camera component in `src/scene/components.h`, and `src/renderer/offline_reference.h`, whose value the engine already
   overwrites from `camera_->getFovY()`.
4. Construction, on the line after the anchor `post_->prewarm(…);` (inside the `if (options_.post)` block of the
   constructor `Engine::Engine`):
   ```
   if (f17ChainRequested(options_)) { // F17 ticket 07b (D14): nothing is constructed when nothing is requested
       postChain_ = std::make_unique<PostChain>(*context_, *pipelines_, PostChain::configFromOptions(options_));
       post_->setChain(postChain_.get());
   }
   ```
   No `try` surrounds it: a stage constructor that throws `std::runtime_error` (rule R1: a file that cannot be read or
   parsed) leaves `Engine::Engine`, is caught by the `catch (const std::exception& e)` of `src/main.cpp` (anchors), logged
   as `Fatal: <message>` and the process prints `EXIT 1` and returns 1.
   Teardown: `postChain_.reset(); // F17 ticket 07b: before post_, pipelines_ and context_` on the line before the anchor
   `post_.reset();`.
5. Per frame, directly BEFORE the statement that starts at the anchor `const GraphKey key{width,` (in `Engine::frame`, after
   the two calls `prepareF16Glass(…)` and `prepareF16Transparency(…)`; `frame`, `width`, `height`, `renderWidth`,
   `renderHeight` and `temporal` are in scope there):
   ```
   if (postChain_) { // F17 ticket 07b: the plan and the parameter blocks of this frame, before the key reads the version
       PostChain::Frame pf;
       pf.extent = {width, height, renderWidth, renderHeight};
       pf.facts.frameIndex = frame.index;
       pf.facts.deltaTime = temporal.deltaTime;            // the frame time the motion vectors of this frame span
       pf.facts.historyValid = temporal.historyValid != 0;
       pf.facts.nearPlane = camera_->getNear();
       pf.facts.fovYRadians = camera_->getFovY();
       pf.facts.jitterX = temporal.jitter[0];              // rule R1: render pixels, +right, +down; 0 without jitter
       pf.facts.jitterY = temporal.jitter[1];
       pf.facts.exposure = options_.autoExposure ? 0.0f : post_->manualExposure();   // ticket 04: 0 = read the texture
       const u64 focusStep = options_.postReference == PostReference::None
                                 ? presentedFrames_ : presentedFrames_ / options_.postReferenceSamples;
       pf.facts.focusDistance = f17FocusDistanceAtFrame(options_, focusStep);         // --lens-focus-script (rule R5)
       pf.reconstruction = (denoised_ || denoisedFixture_) ? PostReconstruction::Denoised
                           : options_.temporalUpscale ? PostReconstruction::Temporal : PostReconstruction::Native;
       pf.temporalParams = visibility_ ? visibility_->temporalAddress() : 0;          // rule R1 (open item M2)
       postChain_->prepareFrame(pf);
   }
   ```
   `temporal.jitter` is zero-initialised at the anchor `GPUTemporalParams temporal{};` and set only when the temporal
   reconstruction is ready, so the two facts are 0 in a frame without jitter. The focus step is the presented frame counted
   from the first frame of the run, and the group `presentedFrames_ / n` under `--post-reference` (ordinary frame `F` and
   reference group `F` then have the same focus distance: ticket 09e, section C). `postReferenceSamples` is at least 2
   whenever a reference is selected (ticket 03a).
6. Graph key: the anchor `transparency_ ? transparency_->version() : 0};` becomes
   `transparency_ ? transparency_->version() : 0,` followed on the next line by
   `postChain_ ? postChain_->version() : 0}; // F17 ticket 07b: postChainResources`.
7. Capture (rule R3: every F17 capture source is an output-sized RGBA16Float texture; no F17 signal is scalar, so the
   existing expression `captureSignalIsScalarF16(options_.captureLinearSignal)` is NOT edited). The capture pass of an F17
   signal can only be declared after the post passes, so:
   - the anchor `if(linearCapture_)linearCapture_->addToGraph(frameGraph_,` gets the extra condition
     `if(linearCapture_&&!f17::captureSignalIsF17(options_.captureLinearSignal))…`;
   - on the line after the statement that ends at the anchor `: visibility_->addPresent(frameGraph_, drawableRef_);`:
     ```
     if (linearCapture_ && f17::captureSignalIsF17(options_.captureLinearSignal)) { // F17 ticket 07b
         const rg::TextureRef source = postChain_ ? postChain_->captureSource(options_.captureLinearSignal) : rg::TextureRef{};
         if (!source.valid() && linearCapture_->active())
             throw std::runtime_error(std::string("linear capture signal ") + f17CaptureSignalName(options_.captureLinearSignal) +
                                      " has no producer in this frame (the F17 chain or its stage is absent)");
         linearCapture_->addToGraph(frameGraph_, source);
     }
     ```
     (`LinearCapture::addToGraph` returns without reading the source while the capture is not active.) The exception leaves
     `Engine::run` and ends the process with `EXIT 1` as in item 4: a capture is never black because its producer is
     missing. `PostChain::captureSource` returns an invalid reference for a stage that is absent (ticket 07a); for the
     signals 25, 26 and 27 it returns the view texture of the pass `Post debug view`, which the owning stage adds because
     `PostChain::configFromOptions` asks for the view of `f17EffectiveDebugView(options)` (open items M4, E12);
   - at the anchor `linearCapture_->prepareFrame(frame.slot,frame.index,renderWidth,renderHeight,metadata);` the two size
     arguments become `f17Capture ? width : renderWidth` and `f17Capture ? height : renderHeight`, with
     `const bool f17Capture = f17::captureSignalIsF17(options_.captureLinearSignal);` on the line before;
   - at the anchor `linearCapture_->reserve(reserveWidth, reserveHeight);` (the reservation before the main loop, rule O7):
     the statement that holds it becomes
     ```
     if (f17::captureSignalIsF17(options_.captureLinearSignal)) linearCapture_->reserve(context_->width(), context_->height()); // F17 ticket 07b: output size
     else if (reserveWidth <= MAX_RENDER_DIMENSION && reserveHeight <= MAX_RENDER_DIMENSION) linearCapture_->reserve(reserveWidth, reserveHeight);
     ```
   A run that captures an F17 signal waits for every pipeline in each frame before the chain is prepared (the anchor
   `if(linearCapture_&&options_.captureLinearSignal>=6)pipelines_->waitAllFinal();` is above item 5 in `Engine::frame`), so
   a requested stage is present in the frame of the capture.
8. Report, on the line after the anchor `fillF16ReportState(options_, facts, report);`:
   ```
   if (post_) { // F17 tickets 03b / 07b: the post object exists for every --post run
       fillF17ReportState(options_, report.post);
       u32 postPasses = 0;
       for (const rg::PassNode &pass : frameGraph_.passes())
           if (pass.name.rfind("Post ", 0) == 0) ++postPasses;
       report.post.passes = postPasses;                       // DECLARED passes named "Post ...", culled ones included
       report.post.preExposed = postChain_ && postChain_->plan().active;
       report.post.fixturePresent = postChain_ && postChain_->plan().fixturePass;
       report.post.dofPresent = postChain_ && postChain_->stagePresent(POST_STAGE_DOF);
       report.post.motionBlurPresent = postChain_ && postChain_->stagePresent(POST_STAGE_MOTION_BLUR);
       report.post.bloomPresent = postChain_ && postChain_->stagePresent(POST_STAGE_BLOOM);
       report.post.displayPresent = postChain_ && postChain_->stagePresent(POST_STAGE_DISPLAY_OPS);
   }
   ```
   `post.passes` is the number of passes DECLARED in the frame graph whose name starts with `Post `, including a pass the
   graph compiler culls in that frame (`RenderGraph::passes()` holds every declared pass; liveness is a result of the
   compile). Example: with `--capture-linear-signal post-coc` and no `--debug-post-view`, `Post debug view` is declared in
   every frame, counted in every frame, and live only in the capture frame. A gate that needs executed passes reads the
   pass timings, not this number (review finding 07b m1).
9. This ticket prints nothing on standard output: `tools/visual_check.sh` counts every line outside its allowed prefixes as a
   failure. It adds no log line either, so it owns no file under `tools/f17_log_allowlist/`.
10. Forced display headroom (ticket 03a, row 35; request of the grading lane, open item G13), on the line after the anchor
    `displayEDR_ = display.edr;`, inside the same block:
    `if (displayEDR_ && options_.debugDisplayHeadroom >= 1.0f) displayHeadroom_ = options_.debugDisplayHeadroom; // F17 ticket 07b: test seam of GRD-4 / GRD-5`.
    Only the number changes: `displayEDR_` stays what `configureDisplayOutput` found, so a layer that is not EDR is never
    reported as EDR. The report's `rendering.display_headroom_last` then shows the forced value.
11. Not here: the line `benchParams.postScene = options_.postScene;` and the scene's run parameters are added to this file
    by ticket 08c (`--post-scene`), the three sub-frame hooks by ticket 09e; both list `src/app/engine.cpp` in `owns` and
    `shares` and are blocked by this ticket.

### C. Source-sites test (`tests/f17/test_post_chain_hook_sites.cpp`)
It reads `src/platform/metal/post_processor.cpp`, `src/app/engine.h`, `src/app/engine.cpp` and `src/main.cpp` through
`PHOSPHOR_SOURCE_DIR` (as the last anchor does), `REQUIRE`s each text to be non-empty, and uses two helpers:
`count(text, needle)` (non-overlapping occurrences) and `at(text, needle)` (the offset of the first occurrence; the case
fails when there is none).
1. hook — in `post_processor.cpp`: `count("chain_->addToGraph(") == 1`;
   `at("encodeUpscale(ctx); });") < at("chain_->addToGraph(") < at("\"Display tone map\", PassType::Raster,")`;
   `count("b.read(displayInput_, Usage::ShaderRead, StageFragment);") == 1`; `count("ctx.texture(displayInput_)") == 1`;
   `count("ctx.texture(output_))->gpuResourceID(), 0)") == 0`; `count("ctx.texture(displayExposure_)") == 1`.
2. key — in `engine.h`: `at("u64 transparencyResources = 0;") < at("u64 postChainResources = 0;") <
   at("bool operator==(const GraphKey&) const = default;")` and the text between the last two offsets holds exactly one
   `" = 0;"` (its own). In `engine.cpp`: `count("postChain_ ? postChain_->version() : 0};") == 1` and
   `count("transparency_ ? transparency_->version() : 0};") == 0`.
3. engine — in `engine.cpp`: `count("post_->setChain(postChain_.get());") == 1`;
   `count("postChain_->prepareFrame(") == 1` with `at("GPUTemporalParams temporal{};") < at("postChain_->prepareFrame(") <
   at("const GraphKey key{width,")`; `count("pf.facts.jitterX = temporal.jitter[0];") == 1`;
   `count("pf.temporalParams = ") == 1`; `count("postChain_.reset();") == 1` with
   `at("postChain_.reset();") < at("post_.reset();")`; `count("glm::radians(options_.fovYDegrees)") == 1`;
   `count("std::make_unique<Camera>(glm::radians(60.0f)") == 0`; `count("fillF17ReportState(") == 1`;
   `count("f17::captureSignalIsF17(options_.captureLinearSignal)") == 4`;
   `count("displayHeadroom_ = options_.debugDisplayHeadroom;") == 1` with
   `at("displayEDR_ = display.edr;") < at("displayHeadroom_ = options_.debugDisplayHeadroom;")`.
4. exit status — in `engine.cpp`: `count("std::make_unique<PostChain>(") == 1` with
   `at("Engine::Engine(int argc, char* argv[])") < at("std::make_unique<PostChain>(") < at("Engine::~Engine() {")` (the chain
   is constructed in the constructor of the engine); in `src/main.cpp`: `count("} catch (const std::exception& e) {") == 1`,
   `at("phosphor::Engine engine(argc, argv);") < at("} catch (const std::exception& e) {") <
   at("LOG_ERROR(\"Fatal: %s\", e.what());") < at("std::printf(\"EXIT %d\\n\", result);")`, and the text between the offsets
   of `LOG_ERROR("Fatal: %s", e.what());` and `std::printf("EXIT %d\n", result);` holds `result = EXIT_FAILURE;` at least
   once. On the base of this ticket only the first check of this case fails (no chain is constructed yet); the three
   `main.cpp` checks pin today's behaviour so that a later change of the exception path fails here.

### D. Device commands (orchestrator only)
The three L3 gates are the commands of their gate objects; ticket 09f owns what they run. Stated once, so that ticket 09f
copies them (its step 2 stops when they differ):
- `BASE` = the `argv` of CHN-S1 without its first element.
- `EXPOSURE` = `["--scene", "procedural", "--bench", "2", "--post", "--upscaler", "native", "--auto-exposure",
  "--debug-visibility", "--resolution", "640x360", "--frames", "8", "--warmup", "0", "--fixed-timestep", "--no-ui",
  "--no-vsync", "--offscreen", "--pipeline-sync"]`; the key `chain-exposure-bloom` appends `"--bloom", "on"`.
- **CHN-1.** `tools/f17_chain_check.py identity` holds the GPU lock in-process (one `with gpu_lock.hold(…)` around all its
  children, ticket 09f) and starts `tools/visual_check.sh` and `tools/f16_exact.sh` directly — never through
  `tools/gpu_lock.py`, which would wait for the file the command already holds — for the native and the forced-Apple9 family,
  and compares with the folders of ticket 01. It needs the baseline folders and binaries of ticket 01 in `build/`.
- **CHN-2.** Before the first run the orchestrator runs once
  `{PY} tools/f17_chain_check.py baseline-dump --binary build/f17-base/phosphor` (ticket 09f; it leaves
  `build/f17-chain-baseline/graph.dot`, the dump of the baseline binary for `BASE`, and exits 1 when two runs of that binary
  give different dumps).
- **CHN-3.** Three keys: the plain run, its repetition (the A/A row) and the run with `--bloom on`. At the merge of this
  ticket the bloom stage is the stub of ticket 07 (the chain consists of `Post pre-exposure` only); the gate runs again from
  the manifest at the final tip, where `--bloom on` runs the real bloom.
- The commands take the GPU lock themselves (`--wait-lock`; the identity command with its one in-process
  `gpu_lock.hold`): they are never wrapped in `tools/gpu_lock.py` or `tools/heavy_lock.py`, and the identity command
  starts its two F16 shell scripts directly (rule R11, "Locks", which replaces the lock sentence of R7: the gate command is
  `tools/f17_chain_check.py`, not an F16 shell tool, so the `python3 -I tools/gpu_lock.py` wrapper R11 prescribes for a gate
  that calls `tools/visual_check.sh` itself does not apply; the command's own hold covers the scripts).

## Steps
### Step 1 — Sites test (red)
- **Do:** Write `tests/f17/07b.cmake` (one line: `f17_add_doctest(07b test_post_chain_hook_sites.cpp)`, the helper of ticket
  02; it registers the ctest `f17_07b_doctest`) and the four cases of section C.
- **Red:** `{TESTS} -tc="F17 07b:*"` builds and reports `test cases: 4 | 0 passed | 4 failed` (red by value: the first
  failing check of each case names a string of this ticket that the file does not hold yet).
- **Green:** the red run above, recorded before any source edit.
- **Stop if:** a case fails on one of the **existing** strings (`encodeUpscale(ctx); });`, `const GraphKey key{width,`,
  `GPUTemporalParams temporal{};`, `post_.reset();`, `Engine::~Engine() {`, the three strings of `src/main.cpp`): the base is
  not the one this ticket anchors to.

### Step 2 — The hook in `PostProcessor`
- **Do:** Apply section A.
- **Green:** `{TESTS} -tc="F17 07b: the chain hook*"` reports 1 passed; `{SYNTAX}` exits 0.
- **Stop if:** an anchor of `post_processor.cpp` occurs zero or several times, or `PostProcessor::addToGraph` has a second
  call of `g.addPass` that reads `output_` after the reconstruction (a consumer this ticket does not know: report it).

### Step 3 — Construction, field of view, per-frame preparation, graph key
- **Do:** Apply items 1 to 6 and item 10 of section B.
- **Green:** `{TESTS} -tc="F17 07b:*"` reports 3 passed and 1 failed (the engine case still misses `fillF17ReportState(` and
  the four uses of `captureSignalIsF17`); `{SYNTAX}` exits 0; the writer build links.
- **Stop if:** `temporal`, `frame`, `width` or `renderWidth` is not in scope directly before `const GraphKey key{width,`
  (print the enclosing function); or `visibility_->temporalAddress()` is not declared in
  `src/platform/metal/visibility_renderer.h` (print the accessors of the temporal block found there); or the compiler
  reports an incomplete type for `std::unique_ptr<PostChain>` in `engine.h` (then include
  `platform/metal/post_f17_chain.h` there instead of the forward declaration and say so in the hand-off).

### Step 4 — Capture and report
- **Do:** Apply items 7 and 8 of section B.
- **Green:** `{TESTS} -tc="F17 07b:*"` reports `test cases: 4 | 4 passed`; `{TESTS} -tc="F17 06:*"` still reports 17 passed
  and `{TESTS} -tc="F17 07a:*"` 3 passed; `{SYNTAX}` exits 0; the whole `{TESTS}` reports 0 failed. `{ARGS}` accepts four
  argv lists without their first element — the `argv` of CHN-S1, CHN-S2 and CHN-S3 and the `control_argv` of CHN-S1 (the
  launcher does not open the file) — and refuses the `control_argv` of CHN-S2 and of CHN-S3 with a message that matches
  their `control_expect_regex`.
- **Stop if:** `{ARGS}` refuses one of the four lists or accepts one of the two others (print its message: an option of the
  list is not accepted in this combination, or a refusal of ticket 03a is missing; do not change the list, report it).

### Step 5 — Smoke at merge (orchestrator)
- **Do:** Run the smoke tool of ticket 09b for this ticket (the three gates CHN-S1, CHN-S2, CHN-S3). Then run the three
  `control_argv` lists, one at a time under the GPU lock, with the same environment as the smoke.
- **Green:** each smoke run ends with `EXIT 0`, has no log line outside the allowlist and 0 pipeline failures; the log of
  CHN-S3 holds `Linear HDR capture 1280x720 frame 3` and its `post-input.pfm` exists. Each control ends with process status 1
  and its last `EXIT` line is `EXIT 1`; the log of the control of CHN-S1 holds a line that matches
  `Fatal: .*build/f17-absent/none\.cube` (at this merge the message comes from the stub of ticket 07; at the final tip from
  the display-operator stage that replaced it), the other two match their `control_expect_regex`.
- **Stop if:** CHN-S2 reports a validation message that names `Post pre-exposure`, `Display tone map` or a texture whose
  label starts with `Post ` (an access of the declaration of ticket 07a or the unit-exposure binding is wrong: keep the log,
  do not add the message to an allowlist); or the control of CHN-S1 ends with `EXIT 0` (the stage did not refuse the missing
  file: report which ticket owns `post_f17_display_ops.cpp` at that commit).

### Step 6 — Identity and metering gates (orchestrator)
- **Do:** Run `baseline-dump` once (section D), then the `argv` of CHN-1, CHN-2 and CHN-3, each followed by its
  `control_argv`.
- **Green:** CHN-1 exits 0 (its last line reports `0 different` and `visual check pass`; the exit status is what the gate
  judges) and its control exits 1 with `CONTROL FAILS sponza-d2`; CHN-2 and CHN-3 exit 0 with every key `green` and
  their control commands exit 1.
- **Stop if:** (CHN-1) a capture differs: first rerun it with the field of view restored to the literal `glm::radians(60.0f)`
  to separate item 3 from the hook, and report which of the two it is. (CHN-2) `baseline-dump` exits 1: the dump is not a
  stable reference; report the differing lines, do not compare by hand. (CHN-3) the key `chain-exposure-repeat` is red: the
  A/A pair differs and the comparison cannot be made on this argv; or `chain-exposure-plain` prints `FAIL`: the argv, not
  the chain, is wrong. Report either without changing a threshold. A runner exit of 3 (a control that does not fail) is
  reported with the key and the control name.

## Done when
Writer: ctest `f17_07b_doctest` passes (`{TESTS} -tc="F17 07b:*"` → 4 passed), `{SYNTAX}` → exit 0, `{ARGS}` as in step 4.
Orchestrator, on the device: the smokes CHN-S1, CHN-S2, CHN-S3 green at the merge and their three controls ending with
status 1; the gates CHN-1, CHN-2, CHN-3 green with their controls failing.

## Out of scope
The full corpora at the final tip (gate CHN-4 of ticket 90). Each effect switched on alone (CHN-5). The fixture pass
(tickets 08a, 08b). The scene host and `--post-scene` (ticket 08c) and the sub-frame reference (ticket 09e), which edit
`src/app/engine.cpp` after this ticket. Any change to `shaders/post.metal` (ticket 46). The runner keys and the identity
command (ticket 09f).

## Cold-read answer key
- Files touched: the six files of `owns`.
- First red test: `F17 07b: the chain hook sits between the reconstruction and the display pass` (by value: the count of
  `chain_->addToGraph(` is 0).
- Where is the hook: in `PostProcessor::addToGraph`, the statement after the reconstruction, before `Display tone map`.
- Where is the chain prepared: directly before `const GraphKey key{width,` in `Engine::frame`.
- Where is the key member: last in `GraphKey`, after `transparencyResources`; last in the initialiser of `Engine::frame`.
- Who applies `--fov-y`: this ticket, at the camera construction.
- Why the unit exposure: the chain input is already multiplied by the exposure (D18).
- What proves the exit status of a missing file: case 4 of the sites test (source) and the control of CHN-S1 (device).
- Command that proves the ticket is written: ctest `f17_07b_doctest` (`{TESTS} -tc="F17 07b:*"` reporting 4 passed).
- Stops: an anchor is missing or repeated; a variable out of scope; a refused or wrongly accepted argv; a validation message
  naming an F17 pass; a missing file that does not end the run; a capture that differs; an unstable dump; an unstable A/A
  exposure pair.
