```json plan-ticket
{
 "id": "46",
 "title": "Display kernel: seeded grain after the tone curve inside post_fs, and the display parameter block grows from 64 to 80 bytes (rule R2)",
 "epic": "F17.4",
 "kind": "integration",
 "roadmap": [
  "F17.4"
 ],
 "blocked_by": [
  {
   "id": "07b",
   "why": "it owns post_processor.cpp, post_processor.h and engine.cpp, which this ticket edits after it (owns and shares), and it binds the unit exposure in Display tone map: the reason post_fs keeps its one multiply (D18 as amended)"
  },
  {
   "id": "09e",
   "why": "it also owns src/app/engine.cpp: this ticket edits that file after it, so that the anchor po.views = options_.temporalViews; is read on the final text"
  },
  {
   "id": "43",
   "why": "post_fs calls postGrainHash, postGrainValue and postGrainApply of lens_effects_math.h, and the engine maps the control name with postLensCorruptMask"
  },
  {
   "id": "04",
   "why": "the engine reads LensEffectSettings::grainStrength and grainSeed of PostSettings"
  },
  {
   "id": "03a",
   "why": "it adds LaunchOptions::postSettings and debugPostCorrupt, parses --grain and --grain-seed and owns the corruption name grain-unseeded"
  },
  {
   "id": "09b",
   "why": "step 5 runs tools/f17_smoke.py, which judges gate LNS-S1"
  },
  {
   "id": "09c",
   "why": "step 5 checks the argv of the gates with the launch-argument checker {ARGS}"
  },
  {
   "id": "02",
   "why": "tests/f17/46.cmake calls the helper f17_add_doctest of ticket 02, which registers the ctest f17_46_doctest"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [
  "D02",
  "D12",
  "D18"
 ],
 "lane": "grading",
 "owns": [
  "shaders/post.metal",
  "src/renderer/post_layout.h",
  "src/renderer/post/display_kernel_rules.h",
  "src/platform/metal/post_processor.cpp",
  "src/platform/metal/post_processor.h",
  "src/app/engine.cpp",
  "tests/f17/test_display_kernel.cpp",
  "tests/f17/46.cmake"
 ],
 "shares": [
  "src/platform/metal/post_processor.cpp",
  "src/platform/metal/post_processor.h",
  "src/app/engine.cpp"
 ],
 "anchors": [
  {
   "file": "shaders/post.metal",
   "find": "return half4(half3(postMap(value * exposure.read(uint2(0)).x, p.tonemap, p.whitePoint, p.headroom)), 1.0h);",
   "why": "the last statement of post_fs: the only statement of the fragment this ticket replaces"
  },
  {
   "file": "shaders/post.metal",
   "find": "#ifdef PHOSPHOR_HOT_RELOAD_PROBE",
   "why": "the hot-reload probe hook, which must stay the first statement of post_fs"
  },
  {
   "file": "shaders/post.metal",
   "find": "#include \"renderer/post_layout.h\"",
   "why": "where the include of renderer/post/lens_effects_math.h is added"
  },
  {
   "file": "shaders/post.metal",
   "find": "static float3 acesFit(float3 v) {",
   "why": "start of the tone-curve region whose bytes must not change"
  },
  {
   "file": "shaders/post.metal",
   "find": "struct PostVertex {",
   "why": "end (exclusive) of the tone-curve region whose bytes must not change"
  },
  {
   "file": "src/renderer/post_layout.h",
   "find": "PHOSPHOR_STATIC_ASSERT(sizeof(GPUPostParams) == 64, \"post parameters\");",
   "why": "the only pin of the block size: it moves from 64 to 80"
  },
  {
   "file": "src/renderer/post_layout.h",
   "find": "float headroom, minExposure, maxExposure, whitePoint;",
   "why": "the last line of fields, after which the four new fields are appended"
  },
  {
   "file": "src/platform/metal/post_processor.cpp",
   "find": "options_.whitePoint};",
   "why": "the end of the positional initialiser of params_ in PostProcessor::prepareFrame"
  },
  {
   "file": "src/platform/metal/post_processor.cpp",
   "find": "const auto p = context_.frameUploads().allocate(sizeof(params_));",
   "why": "the upload of the block: the fill helper is called immediately before this line"
  },
  {
   "file": "src/platform/metal/post_processor.h",
   "find": "float sharpening = 0, whitePoint = 4, debugMotionScale = 1;",
   "why": "the last line of PostProcessor::Options, after which the three grain members are added"
  },
  {
   "file": "src/app/engine.cpp",
   "find": "po.views = options_.temporalViews;",
   "why": "the last assignment of the post options: the three grain assignments follow it"
  },
  {
   "file": "tests/f17/test_post_chain_sites.cpp",
   "find": "std::ifstream in(std::string(PHOSPHOR_SOURCE_DIR) + \"/\" + relative, std::ios::binary);",
   "why": "the existing way a doctest reads a source file to check call sites"
  },
  {
   "file": "tools/f7_f8_check.py",
   "find": "run('post-curves',['--bench','1','--frames','1','--resolution','320x180','--debug-post-curves'],",
   "why": "the existing curve check whose command gate LNS-R1 repeats"
  },
  {
   "file": "tools/f16_battery/15a2.json",
   "find": "\"id\": \"15a2.d1\"",
   "why": "the existing hot-reload step on the post path whose argv gate LNS-R2 repeats with the Debug binary"
  },
  {
   "file": "cmake/App.cmake",
   "find": "file(GLOB PHOSPHOR_METAL_SHADERS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/shaders/*.metal)",
   "why": "every macOS build compiles every shader of this glob, into phosphor.metallib and into the probe library: the writer's build compiles the edit of post.metal (rule R9)"
  },
  {
   "file": "tools/hot_reload_check.sh",
   "find": "hot-reload-probe.metallib",
   "why": "the probe library of a Debug build, and the script whose negative control (reload of the normal library) is the control of LNS-R2"
  }
 ],
 "tests": [
  {
   "id": "F17 46: post parameters are 80 bytes and the new fields follow whitePoint",
   "level": "L1",
   "mutant": "declare grainStrength before displayFlags: offsetof(GPUPostParams, displayFlags) becomes 68 instead of 64"
  },
  {
   "id": "F17 46: sixteen initialisers leave the display fields zero",
   "level": "L1",
   "mutant": "give displayFlags the default member initialiser 1u: a block built from sixteen values has displayFlags 1 instead of 0"
  },
  {
   "id": "F17 46: no grain leaves the display flags zero",
   "level": "L1",
   "mutant": "set POST_DISPLAY_GRAIN when grainStrength >= 0 in place of > 0: default inputs give displayFlags 1 instead of 0"
  },
  {
   "id": "F17 46: grain sets its bit and its three parameters and touches nothing else",
   "level": "L1",
   "mutant": "write in.grainSeed into params.grainFrame: with seed 7 and frame 30 grainFrame is 7 instead of 30"
  },
  {
   "id": "F17 46: the unseeded control sets its bit only together with grain",
   "level": "L1",
   "mutant": "set POST_DISPLAY_GRAIN_UNSEEDED without testing the strength: strength 0 with the control gives displayFlags 2 instead of 0"
  },
  {
   "id": "F17 46: the probe hook is the first statement of post_fs",
   "level": "L1",
   "mutant": "move the #ifdef PHOSPHOR_HOT_RELOAD_PROBE block below the sampler declaration of post_fs: the first line of the body is the sampler line instead of the #ifdef"
  },
  {
   "id": "F17 46: the tone-curve region is unchanged",
   "level": "L1",
   "mutant": "type 2.5f for 2.51f in acesFit: the FNV-1a digest of the region differs from the pinned 0x4f0cbfa96235af19"
  },
  {
   "id": "F17 46: post_fs multiplies by the exposure once and adds grain after postMap",
   "level": "L1",
   "mutant": "apply postGrainApply to value before postMap: the offset of postGrainApply( is smaller than that of postMap( instead of larger"
  },
  {
   "id": "F17 46: the engine forwards the grain options and the block is filled before its upload",
   "level": "L1",
   "mutant": "call postFillDisplayKernel after the upload line of prepareFrame: its offset is larger than that of the allocate line instead of smaller"
  }
 ],
 "gates": [
  {
   "id": "LNS-S1",
   "level": "L2",
   "metric": "smoke run with --grain 0.5 --grain-seed 1 on the real scene (no chain: grain alone constructs none), judged by tools/f17_smoke.py: exit marker, API-validation log against the allowlist, pipeline failures",
   "threshold": "EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with --grain 2, outside the range 0 to 1 of the option table of ticket 03a: the parser refuses it, the log names --grain and the process exits 1",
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
    "--grain",
    "0.5",
    "--grain-seed",
    "1"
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
    "--grain",
    "2",
    "--grain-seed",
    "1"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "--grain",
   "timeout": 600
  },
  {
   "id": "LNS-R1",
   "level": "L3",
   "metric": "the existing curve check --debug-post-curves (576 samples of the three tone curves at headrooms 1, 2 and 8 through post_curve_probe) after the parameter block grew to 80 bytes",
   "threshold": "exit 0 and a line matching POST-CURVES.*PASS",
   "control": "the same argv with --debug-post-curves-corrupt: exit 1 and a line matching POST-CURVES.*FAIL",
   "argv": [
    "{APP}",
    "--offscreen",
    "--no-ui",
    "--no-vsync",
    "--fixed-timestep",
    "--warmup",
    "0",
    "--bench",
    "1",
    "--frames",
    "1",
    "--resolution",
    "320x180",
    "--debug-post-curves"
   ],
   "expect_exit": 0,
   "expect_regex": "POST-CURVES.*PASS",
   "control_argv": [
    "{APP}",
    "--offscreen",
    "--no-ui",
    "--no-vsync",
    "--fixed-timestep",
    "--warmup",
    "0",
    "--bench",
    "1",
    "--frames",
    "1",
    "--resolution",
    "320x180",
    "--debug-post-curves",
    "--debug-post-curves-corrupt"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "POST-CURVES.*FAIL",
   "timeout": 600
  },
  {
   "id": "LNS-R2",
   "level": "L3",
   "metric": "the existing hot-reload probe on the post path with grain on: the argv of step 15a2.d1 of tools/f16_battery/15a2.json run with the Debug application, --grain 0.5 --grain-seed 1 and the probe library, whose post_fs returns magenta from its first statement",
   "threshold": "exit 0 and a line matching 'HOT-RELOAD reloads 1 .*PASS'",
   "control": "the same argv reloading the normal library {DEBUG_DIR}/shaders/phosphor.metallib (the negative control of tools/hot_reload_check.sh): no probe pixel appears, the line is HOT-RELOAD ... FAIL and the process exits 1",
   "argv": [
    "{APP_DEBUG}",
    "--scene",
    "procedural",
    "--bench",
    "2",
    "--material-scenario",
    "lit-shadow-alpha1",
    "--render-path",
    "visibility",
    "--geometry-path",
    "mesh",
    "--rt",
    "on",
    "--shadows",
    "csm",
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
    "--transparency",
    "on",
    "--resolution",
    "1280x720",
    "--frames",
    "6",
    "--warmup",
    "0",
    "--fixed-timestep",
    "--no-ui",
    "--no-vsync",
    "--no-gpu-timing",
    "--no-pipeline-archive",
    "--grain",
    "0.5",
    "--grain-seed",
    "1",
    "--debug-hot-reload",
    "{DEBUG_DIR}/shaders/hot-reload-probe.metallib",
    "--capture",
    "{OUT}/reload.png"
   ],
   "expect_exit": 0,
   "expect_regex": "HOT-RELOAD reloads 1 .*PASS",
   "control_argv": [
    "{APP_DEBUG}",
    "--scene",
    "procedural",
    "--bench",
    "2",
    "--material-scenario",
    "lit-shadow-alpha1",
    "--render-path",
    "visibility",
    "--geometry-path",
    "mesh",
    "--rt",
    "on",
    "--shadows",
    "csm",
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
    "--transparency",
    "on",
    "--resolution",
    "1280x720",
    "--frames",
    "6",
    "--warmup",
    "0",
    "--fixed-timestep",
    "--no-ui",
    "--no-vsync",
    "--no-gpu-timing",
    "--no-pipeline-archive",
    "--grain",
    "0.5",
    "--grain-seed",
    "1",
    "--debug-hot-reload",
    "{DEBUG_DIR}/shaders/phosphor.metallib",
    "--capture",
    "{OUT}/reload-control.png"
   ],
   "control_expect_exit": 1,
   "control_expect_regex": "HOT-RELOAD .*FAIL",
   "timeout": 1200
  }
 ],
 "state": "reviewed"
}
```

## Objective
The existing display fragment `post_fs` adds seeded grain after the tone curve when the grain strength is above 0, in both
chain modes and with or without a chain; with grain 0 it executes today's arithmetic and the frame is identical (0 px). The
exposure stays applied exactly once.

## Contracts
- Decision D12 as amended 2026-12-13 and 2026-12-17: grain is additive after the tone curve, off by default, absent at
  strength 0, and has no pass; its amplitude is `postGrainAmplitude` of ticket 43, `L · (1 − 0.8 · sqrt(L))` with the
  response constant `POST_GRAIN_RESPONSE` = 0.8 of [R134]. Decision D02: the tone curve and the
  sharpening stay where they are; this ticket changes neither.
- **Conventions rule R2 (the only F17 ticket that edits these three places).** This ticket is the only F17 ticket that edits
  `src/renderer/post_layout.h`, `shaders/post.metal` and the display part of `src/platform/metal/post_processor.cpp`
  (the initialiser and upload of `params_` in `prepareFrame`). The grain parameters live only in `GPUPostParams`:
  `GPUDisplayOpsParams` of ticket 04 has no grain field. `post_processor.cpp`, `post_processor.h` and `src/app/engine.cpp`
  were last written by ticket 07b (`engine.cpp` also by ticket 09e): they are in `owns` and `shares`, and this ticket is
  blocked by both.
- **Literals this ticket moves** (every anchor string that changes, with its new text):

  | File | Old text (an anchor of this ticket) | New text |
  |---|---|---|
  | `src/renderer/post_layout.h` | `PHOSPHOR_STATIC_ASSERT(sizeof(GPUPostParams) == 64, "post parameters");` | `PHOSPHOR_STATIC_ASSERT(sizeof(GPUPostParams) == 80, "post parameters");` |
  | `src/platform/metal/post_processor.cpp` | `options_.whitePoint};` | `options_.whitePoint, 0u, 0.0f, 0u, 0u};` |
  | `shaders/post.metal` | `return half4(half3(postMap(value * exposure.read(uint2(0)).x, p.tonemap, p.whitePoint, p.headroom)), 1.0h);` | the eight lines of "Shader" below, ending with `return half4(half3(mapped), 1.0h);` |

  No anchor string of another ticket changes. Checked on 2026-12-13 against the `anchors` of every ticket that names one of
  the five edited files: ticket 04 (`struct GPUPostParams {`, `#define PHOSPHOR_STATIC_ASSERT(cond, msg)
  static_assert(cond, msg)`), ticket 07a (`const auto p = context_.frameUploads().allocate(sizeof(params_));`,
  `pipe::PipelineDesc kernel(const char *name) {`: the host of the chain is ticket 07a's since rule R8), tickets 07b, 09a, 09c, 09e, 35, 01 and 03b (their strings in
  `post_processor.cpp`, `post_processor.h` and `engine.cpp` are lines this ticket does not touch: it only inserts lines
  after its own anchors), and tickets 40 and 47b (`static float3 acesFit(float3 v) {`, the highlight line of
  the tone-curve region, which stays byte for byte by test 7, and the declaration line of `post_capture_fs`, which this
  ticket does not touch). Re-checked on 2026-12-18 over the `anchors` of all 96 tickets (the script is in the round-2 note
  of this lane, `.scratch/f17/reviews/round2/grading.md`); the five tickets the first check missed anchor only lines this
  ticket does not edit: ticket 03c (`u32 scaledRenderExtent(u32 base, float scale) {` in `engine.cpp`), ticket 08c
  (`benchParams.materialOverridesPath = options_.materialOverridesPath;` and `activeBench_->update(dt, *ecs_);` in
  `engine.cpp`), ticket 09f (the capture-signal selection line in `engine.cpp`), ticket 90b (the `resizeEvery` line in
  `engine.cpp`) and ticket 93b (the pass names `"Temporal reconstruction"` and `"Display tone map"` in
  `post_processor.cpp`); ticket 45 anchors the `kernel void post_native(` line of `shaders/post.metal` and ticket 53 the
  line `out << reportToJson(report);` of `engine.cpp`, both untouched. No
  ticket other than this one anchors one of the three old texts of the table. A ticket written after this one that anchors
  one of the three old texts of the table must use the new text.
- **Decision D18 as amended — no flag in `post_fs`.** When the chain ran, ticket 07b binds the 1×1 "Post unit exposure"
  texture (value 1.0) as texture 1 of `Display tone map`, so the existing statement `value * exposure.read(uint2(0)).x`
  multiplies by 1.0, which is exact in binary floating point. `post_fs` keeps its single multiply and is not told whether
  the chain ran. Test 8 pins that the multiply occurs exactly once.
- **Layout.** `GPUPostParams` (anchors in `src/renderer/post_layout.h`) has 16 four-byte fields, no padding and no spare
  bit pattern that could carry a strength and a seed: the pin moves. Append, after `whitePoint`, the line
  `u32 displayFlags; float grainStrength; u32 grainSeed, grainFrame;` and change the assert to
  `PHOSPHOR_STATIC_ASSERT(sizeof(GPUPostParams) == 80, "post parameters");`. Sizes and offsets computed by
  `python3 -c "print(16*4, 20*4, [64+4*i for i in range(4)])"` → `64 80 [64, 68, 72, 76]`. The static assert is the only pin
  of the size: `rg -n GPUPostParams src shaders tests tools bench` finds no test that names the struct. Every other kernel of
  `shaders/post.metal` binds the block as `constant GPUPostParams &p [[buffer(1)]]` and reads only the first 64 bytes.
  In the same header, after the struct (the macro is defined in `renderer/gpu_types.h`):

  ```
  PHOSPHOR_GPU_CONSTANT u32 POST_DISPLAY_GRAIN          = 1u << 0;  // post_fs adds grain after the tone curve
  PHOSPHOR_GPU_CONSTANT u32 POST_DISPLAY_GRAIN_UNSEEDED = 1u << 1;  // negative control grain-unseeded
  ```

  `grainStrength` has no unit (range [0, 1]); `grainSeed` and `grainFrame` are plain 32-bit words.
- **Fill helper.** New file `src/renderer/post/display_kernel_rules.h`: C++ only, header-only, portable, `namespace
  phosphor`; includes `renderer/post_layout.h`.

  ```
  struct DisplayKernelInputs {
      float grainStrength = 0.0f;   // LensEffectSettings::grainStrength, [0, 1]
      u32   grainSeed     = 0;      // LensEffectSettings::grainSeed
      u32   frameIndex    = 0;      // static_cast<u32>(frame) of PostProcessor::prepareFrame
      bool  unseeded      = false;  // --debug-post-corrupt grain-unseeded
  };
  inline void postFillDisplayKernel(GPUPostParams &params, const DisplayKernelInputs &in);
  ```

  With `on = in.grainStrength > 0.0f`: `params.displayFlags = (on ? POST_DISPLAY_GRAIN : 0u) | (on && in.unseeded ?
  POST_DISPLAY_GRAIN_UNSEEDED : 0u)`; `params.grainStrength = in.grainStrength`; `params.grainSeed = in.grainSeed`;
  `params.grainFrame = in.frameIndex`. No other field is touched.
- **Host.** `PostProcessor::Options` (anchor in `post_processor.h`) gains, on the line after the anchor,
  `float grainStrength = 0; u32 grainSeed = 0; bool grainUnseeded = false; // F17 ticket 46`. In `src/app/engine.cpp`, on
  the lines after the anchor `po.views = options_.temporalViews;`:

  ```
  po.grainStrength = options_.postSettings.lensEffects.grainStrength; // F17 ticket 46: grain has no pass and no chain
  po.grainSeed = options_.postSettings.lensEffects.grainSeed;
  po.grainUnseeded = (postLensCorruptMask(options_.debugPostCorrupt) & POST_CORRUPT_GRAIN_UNSEEDED) != 0u;
  ```

  with `#include "renderer/post/lens_effects_math.h"` among the includes of `engine.cpp`. In
  `PostProcessor::prepareFrame` (anchors in `post_processor.cpp`): extend the positional initialiser of `params_` with four
  explicit values, so that its last line reads `options_.whitePoint, 0u, 0.0f, 0u, 0u};` (no missing-initialiser warning), then,
  immediately before the upload line of the anchor, call
  `postFillDisplayKernel(params_, {options_.grainStrength, options_.grainSeed, static_cast<u32>(frame), options_.grainUnseeded});`
  with `#include "renderer/post/display_kernel_rules.h"`. `frame` is the argument of `prepareFrame`: the engine passes
  `frame.index`, the same index ticket 07b gives the chain as `PostFrameFacts::frameIndex`.
- **Shader.** In `shaders/post.metal`: add `#include "renderer/post/lens_effects_math.h"` on the line after the include of
  `renderer/post_layout.h` (today line 2), so that it becomes line 3, BEFORE `using namespace metal;`: the position in
  which the probe of ticket 43 (`f17_43_msl_lens_effects_math`) compiled the header, and the reason the prelude of ticket
  05 spells its macros `metal::…`. Rule R9: every macOS build compiles `shaders/post.metal` twice, into
  `phosphor.metallib` and, with `-DPHOSPHOR_HOT_RELOAD_PROBE=1`, into `hot-reload-probe.metallib` (anchor in
  `cmake/App.cmake`), so the writer's own build compiles this edit. In `post_fs` replace only the last statement (first anchor) by:

  ```
  float3 mapped = postMap(value * exposure.read(uint2(0)).x, p.tonemap, p.whitePoint, p.headroom);
  if ((p.displayFlags & POST_DISPLAY_GRAIN) != 0u) {
      const uint2 pixel = uint2(in.position.xy);
      const uint corrupt = (p.displayFlags & POST_DISPLAY_GRAIN_UNSEEDED) != 0u ? POST_CORRUPT_GRAIN_UNSEEDED : 0u;
      const float grain = postGrainValue(postGrainHash(pixel.x, pixel.y, p.grainFrame, p.grainSeed, corrupt));
      mapped = postGrainApply(mapped, grain, p.grainStrength, p.headroom);
  }
  return half4(half3(mapped), 1.0h);
  ```

  `in.position.xy` is the pixel centre (x + 0.5, y + 0.5) of the display target in pixels, origin top-left, so `pixel` is the
  integer pixel index that ticket 43 hashes. `mapped` is display-linear (1.0 = reference white; up to `p.headroom` in EDR).
  The probe hook stays the first statement of `post_fs`; the region from `static float3 acesFit(float3 v) {` up to (not
  including) `struct PostVertex {` (the three tone curves and `postMap`) is not edited; `post_curve_probe` is not edited.
- **Grain in EDR** (from ticket 43, item 8): the amplitude is `strength · t · (1 − 0.8 · sqrt(t))` with `t = clamp(display
  luminance, 0, 1)` and the result is clamped to `[0, p.headroom]`; a pixel below reference white receives the same grain in
  SDR and in EDR, a pixel at or above reference white receives the amplitude of white, `0.2 · strength` (ticket 43 computes
  `0.19999999999999996` at strength 1).
- **Identity.** With `displayFlags == 0` the fragment executes one multiply of `value` by the exposure texel and `postMap`,
  the operations of today's statement. That the frame is identical (0 px) is measured by gate CHN-1 (declared by ticket 07b,
  command `tools/f17_chain_check.py identity` of ticket 09f, which compares the eight `visual_check` captures and the five
  `f16_exact` cases, one of them with `--post`, with the baselines of ticket 01): the battery runs it on the tip, which
  contains this ticket. This ticket declares no second identity gate.
- Pinned digest of the tone-curve region on the tree this ticket was drafted on (64-bit FNV-1a over the bytes of the
  region, offset basis `0xcbf29ce484222325`, prime `0x100000001b3`), computed by
  `python3 -c "import functools; t=open('shaders/post.metal',encoding='utf-8').read(); a=t.index('static float3 acesFit(float3 v) {'); b=t.index('struct PostVertex {'); print(hex(functools.reduce(lambda h,c:((h^c)*0x100000001b3)&0xffffffffffffffff, t[a:b].encode(), 0xcbf29ce484222325)), b-a)"`
  → `0x4f0cbfa96235af19 1905`; the digest of the one byte `a` by the same expression is `0xaf63dc4c8601ec8c` (the self-check of
  the test's hash function). The F16 closure may still change the file (`needs: f16-merge`): the command is run again on the
  merged base when the ticket is frozen and the test pins that value.

**Gates of this ticket.** LNS-S1 (L2, smoke at merge). LNS-R1 and LNS-R2 (L3, run from the manifest by the battery; each has
its `argv` and its control in the JSON block). LNS-R2 runs the Debug application (`{APP_DEBUG}`, conventions rule R4) because
hot reload is compiled in Debug only (the header comment of the anchor file `tools/hot_reload_check.sh`: "Debug: hot
reload is compiled in Debug only"; the probe library itself is built in every configuration); its argv is the argv of step
`15a2.d1` (anchor) plus `--grain 0.5 --grain-seed 1`, so that the reloaded fragment is the one with the grain branch. The
two library paths start with the placeholder `{DEBUG_DIR}` of conventions rule R11 (the Debug build folder,
`build/f17-debug`): `{DEBUG_DIR}/shaders/hot-reload-probe.metallib` in the argv and `{DEBUG_DIR}/shaders/phosphor.metallib`
in the control, resolved by the runner like every other placeholder; no build folder is typed literally. The
argv holds no `--pipeline-sync` (the engine refuses a reload under it) and no `--offscreen` (step `15a2.d1` has none).
`HOT-RELOAD` prints `PASS` only when exactly one reload happened and the capture holds probe pixels; reloading the normal
library is the failing control.

## Steps
### Step 1 — Layout, stub helper and every test
- **Do:** Edit `src/renderer/post_layout.h` as in Contracts (four fields, the assert at 80, the two flag constants). Extend
  the positional initialiser of `params_` in `PostProcessor::prepareFrame` so that it ends with
  `options_.whitePoint, 0u, 0.0f, 0u, 0u};`. Write `src/renderer/post/display_kernel_rules.h` with `DisplayKernelInputs` as
  in Contracts and `postFillDisplayKernel` as a stub with an empty body. Write `tests/f17/46.cmake` (one line:
  `f17_add_doctest(46 test_display_kernel.cpp)`) and `tests/f17/test_display_kernel.cpp` with the nine cases of the JSON
  block:
  (1) `sizeof(GPUPostParams) == 80` and `offsetof` of `displayFlags`, `grainStrength`, `grainSeed`, `grainFrame` equal to
  64, 68, 72, 76;
  (2) `GPUPostParams p = {1u, 2u, 3u, 4u, 0u, 0u, 0u, 0u, 0.0f, 1.0f, 3.0f, 0.0f, 1.0f, 0.0f, 0.0f, 4.0f};` has
  `displayFlags == 0`, `grainStrength == 0.0f`, `grainSeed == 0`, `grainFrame == 0`. The sixteen values for twenty fields
  are the point of the case (an initialiser written before this ticket still compiles and leaves the grain off), and the
  test target is built with `-Wextra` (`PHOSPHOR_WARNINGS`, `CMakeLists.txt` line 48, applied to `phosphor_tests` in
  `tests/CMakeLists.txt` line 112), which reports the four missing members under `-Wmissing-field-initializers`; so the
  declaration alone is enclosed in `#pragma clang diagnostic push`, `#pragma clang diagnostic ignored
  "-Wmissing-field-initializers"` and `#pragma clang diagnostic pop` (the form `tests/test_transparency_lit.cpp` line 447
  already uses), and the writer build of step 1 has no warning from this file;
  (3) a block pre-filled with `displayFlags = 3u` and default `DisplayKernelInputs` ends with `displayFlags == 0` and
  `grainStrength == 0.0f`;
  (4) `grainStrength = 0.5f`, `grainSeed = 7`, `frameIndex = 30` give `displayFlags == 1`, `grainStrength == 0.5f`,
  `grainSeed == 7`, `grainFrame == 30`, and `whitePoint`, `headroom`, `tonemap` keep the values 4.0f, 1.0f, 2u they had
  before the call;
  (5) `unseeded = true` with strength 0.5 gives `displayFlags == 3`, with strength 0 gives 0 on a block pre-filled with
  `displayFlags = 3u`;
  the four source cases read files as at the anchor in `tests/test_decal_sites.cpp` (a helper that returns an empty string
  and fails one `CHECK` when a file cannot be opened); the body of `post_fs` is the text from `fragment half4 post_fs(` to
  the next line that is exactly `}`:
  (6) the line after the FIRST line of that body that ends with `{` (the third line of the signature; later lines such
  as `if (p.sharpening > 0) {` also end with `{` and are not meant) is `#ifdef PHOSPHOR_HOT_RELOAD_PROBE`, followed by
  `    return half4(1, 0, 1, 1);` and `#endif`;
  (7) a local 64-bit FNV-1a function gives `0xaf63dc4c8601ec8c` for the one byte `a` and the pinned digest for the region
  of Contracts;
  (8) in the body, `exposure.read(uint2(0)).x` occurs exactly once, and the offsets of `postMap(`, `POST_DISPLAY_GRAIN`,
  `postGrainApply(` and `return half4(half3(mapped), 1.0h);` are strictly increasing (a string that is not found fails the
  case);
  (9) `src/app/engine.cpp` holds each of the three assignment texts of Contracts up to their `=` sign
  (`po.grainStrength =`, `po.grainSeed =`, `po.grainUnseeded =`) exactly once; in
  `src/platform/metal/post_processor.cpp`, `options_.whitePoint, 0u, 0.0f, 0u, 0u};` and `postFillDisplayKernel(` occur once
  each, and the offsets of that initialiser end, of `postFillDisplayKernel(` and of
  `const auto p = context_.frameUploads().allocate(sizeof(params_));` are strictly increasing.
- **Red:** the writer build succeeds and `{TESTS} -tc="F17 46:*"` reports `test cases: 9 | 4 passed | 5 failed`: cases 1
  and 2 (facts of the layout) and cases 6 and 7 (invariants of the unedited shader) pass; case 3 fails by value
  (`displayFlags` is still 3), case 4 (`displayFlags` 0 where 1 is expected), case 5 (0 where 3 is expected), case 8
  (`postGrainApply(` not found) and case 9 (`po.grainStrength =` found 0 times).
- **Green:** after step 4.
- **Stop if:** another file than `src/renderer/post_layout.h` asserts or assumes 64 bytes for `GPUPostParams` (search
  `GPUPostParams` and `sizeof(params_)` under `src`, `shaders`, `tests`, `tools`, `bench`: report every hit that is not the
  static assert, the kernels of `shaders/post.metal` and the member and upload of `PostProcessor`); or case 7 fails on the
  unedited shader (the base differs from the tree the digest was computed on: report the new digest, do not edit the
  region); or the red count is not 4 passed and 5 failed (name the case that differs).

### Step 2 — The fill helper
- **Do:** Implement `postFillDisplayKernel` as in Contracts.
- **Green:** `{TESTS} -tc="F17 46:*"` reports `test cases: 9 | 7 passed | 2 failed` (cases 8 and 9 remain).
- **Stop if:** `GPUPostParams` of the base already has a field named `displayFlags` or `grainStrength` (another ticket
  edited the layout against rule R2: report it).

### Step 3 — The fragment
- **Do:** Edit `shaders/post.metal` as in Contracts: one include, and the last statement of `post_fs`.
- **Green:** cases 6, 7 and 8 pass (`9 | 8 passed | 1 failed`); `{SYNTAX}` passes; and the writer build rebuilds
  `phosphor.metallib` and `hot-reload-probe.metallib` without an error or a warning that names `post.metal` or
  `lens_effects_math.h` (rule R9: the compile is the writer's; what waits for the smoke of step 5 is the execution).
- **Stop if:** the Metal compiler reports an error or a warning in `post_fs`, or in `lens_effects_math.h` as included
  here (quote it in full; when it is in the header the fix belongs to ticket 43, whose probe then missed a construct:
  say which); or `shaders/post.metal` or a header it includes already defines a function named `postLuminance`, `postHash32`
  or one starting with `postGrain` (a name clash with the included headers); or ticket 07b did not leave
  `exposure.read(uint2(0)).x` as the only exposure read of `post_fs` (the D18 contract of this ticket no longer holds:
  report what `post_fs` does).

### Step 4 — The host lines
- **Do:** Edit `PostProcessor::Options`, `engine.cpp` and the call in `PostProcessor::prepareFrame` as in Contracts.
- **Green:** `{SYNTAX}` passes; `{TESTS} -tc="F17 46:*"` reports `test cases: 9 | 9 passed | 0 failed`.
- **Stop if:** an anchor of the three host files occurs zero or several times after tickets 07b and 09e (print the lines
  found); or `LaunchOptions` has no `postSettings.lensEffects.grainStrength`, `grainSeed` or no `debugPostCorrupt`
  (tickets 03a and 04 differ: name the missing member).

### Step 5 — Argument check and smoke (L2)
- **Do:** Writer: `{PY} tools/f17_smoke.py plan --ticket 46 --argv-json {OUT}/46.json`, then `{ARGS} {OUT}/46.json`.
  Orchestrator at merge: `{PY} tools/f17_smoke.py run --ticket 46 --wait-lock`.
- **Green:** `ACCEPT LNS-S1`; `pass LNS-S1`, `SMOKE PASS`.
- **Stop if:** an entry is `REFUSED` (quote the message); or the smoke log holds a validation message that names
  `Display tone map` or `post_fs`, or a pipeline failure (quote it in full).

### Step 6 — Curve check and probe (orchestrator, L3, from the manifest)
- **Do:** The battery runs the manifest rows of LNS-R1 and LNS-R2 (ticket 00b), each followed by its control.
- **Green:** LNS-R1: exit 0 with `POST-CURVES.*PASS`, the control exits 1 with `POST-CURVES.*FAIL`; LNS-R2: exit 0 with
  `HOT-RELOAD reloads 1 .*PASS`, the control exits 1 with `HOT-RELOAD .*FAIL`.
- **Stop if:** LNS-R1 fails (the grown block changed what `post_curve_probe` reads); LNS-R2 prints `HOT-RELOAD ... FAIL`
  with the probe library (the reload failed, or `post_fs` of the probe library was not used, or the Debug build has no
  `{DEBUG_DIR}/shaders/hot-reload-probe.metallib`: report which, with the `HOT-RELOAD` line. The position of the
  hook is not what this run shows: `-DPHOSPHOR_HOT_RELOAD_PROBE` makes `post_fs` return the probe colour wherever the
  hook stands; that it stays the first statement is pinned by case 6); the control of LNS-R2 exits 0 (the check cannot
  fail: the gate proves nothing).

## Done when
1. `{TESTS} -tc="F17 46:*"` → `test cases: 9 | 9 passed | 0 failed`; ctest `f17_46_doctest` passes (writer, L1).
2. `{SYNTAX}` → exit 0; `{ARGS}` accepts `LNS-S1` (writer, L0).
3. The writer build compiled `shaders/post.metal` into `phosphor.metallib` and `hot-reload-probe.metallib` without a
   diagnostic that names it or `lens_effects_math.h` (writer, L0; rule R9).
4. Orchestrator, L2: `SMOKE PASS` for ticket 46 (gate `LNS-S1`): the first execution of the edited fragment.
5. Orchestrator, L3 (battery): `LNS-R1` and `LNS-R2` green with their controls failing; gate CHN-1 of ticket 07b green on
   the tip (0 differing pixels with grain 0).

## Out of scope
The pre-exposure pass, the unit exposure and its binding (tickets 06, 07, 07b). The three display-operator passes (tickets
44, 45). The grain gates LNS-3 and LNS-5 and their runner keys (tickets 48, 49b). The identity command (ticket 09f). The
fused display kernel (epic F17.5). Any change of a tone curve, of the sharpening or of `post_curve_probe`. The sharpening
contrast floor `0.01f`, which is compared with pre-exposed values when the chain ran (ticket 07b reports it).

## Cold-read answer key
- Files touched: the eight files of `owns`; three of them were last written by tickets 07b and 09e.
- First red test: `F17 46: no grain leaves the display flags zero`; it builds and fails by value because the stub of
  `postFillDisplayKernel` leaves `displayFlags` at 3 (the red run reports 4 passed and 5 failed of 9).
- Commands that prove the ticket is written: `{TESTS} -tc="F17 46:*"` (9 passed), `{SYNTAX}`, `{ARGS}`; the ctest is
  `f17_46_doctest`.
- Why no exposure flag: ticket 07b binds a texture holding 1.0 when the chain ran; the single multiply stays.
- How grain reaches `post_fs` without a chain: `LaunchOptions::postSettings.lensEffects` → `PostProcessor::Options` →
  `postFillDisplayKernel` → the four new words of `GPUPostParams`.
- Which literals move: the size assert (64 → 80), the end of the `params_` initialiser, the last statement of `post_fs`.
- Who proves the identity with grain 0: gate CHN-1 on the tip.
- Stops: another pin of 64 bytes; the digest differs on the base; a red count other than 4/5; a layout field already
  present; a name clash in `post.metal`; a second exposure read; an anchor of a host file moved; a launch option member
  missing; a compiler error; the curve check or the probe fails; the probe control cannot fail.
