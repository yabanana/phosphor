```json plan-ticket
{
 "id": "06",
 "title": "Portable chain rules: the plan of the F17 chain, its capture points, the pre-exposure pass and the parameter blocks",
 "epic": "F17.0",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "04",
   "why": "the plan reads PostSettings and the block filler writes the five GPU blocks of post_chain_layout.h"
  },
  {
   "id": "03a",
   "why": "it uses the pass name, the capture ids, the enums and the corruption name of f17_names.h, and a test cross-checks f17ChainRequested of the launcher"
  },
  {
   "id": "05",
   "why": "post_chain_math.h is written with the prelude (POST_FN, post_f3, POST_CLAMP) and calls postPreExpose and postIsNaN; it follows the namespace rule, the include lines and the MSL probe form that ticket 05 states"
  },
  {
   "id": "02",
   "why": "its two test files are registered through tests/f17/06.cmake with the helper f17_add_doctest"
  }
 ],
 "needs": [],
 "decisions": [
  "D01",
  "D02",
  "D09",
  "D13",
  "D14",
  "D18"
 ],
 "lane": "foundation",
 "owns": [
  "src/renderer/post/post_chain_rules.h",
  "src/renderer/post/post_chain_math.h",
  "tests/f17/msl/06_post_chain_math.metal",
  "tests/f17/test_post_chain_rules.cpp",
  "tests/f17/test_post_chain_math.cpp",
  "tests/f17/06.cmake"
 ],
 "anchors": [
  {
   "file": "src/renderer/opaque_depth_copy_rules.h",
   "find": "copied = b.createTexture(\"Opaque depth copy\", {rg::Format::R32Float, width, height});",
   "why": "the model of a portable pass declaration: a function that adds a pass to rg::RenderGraph with an execution callback supplied by the Metal side"
  },
  {
   "file": "src/renderer/gpu_types.h",
   "find": "#define PHOSPHOR_GPU_CONSTANT constant",
   "why": "the macro for a constant shared by C++ and MSL, used for the two flag bits"
  },
  {
   "file": "src/renderer/temporal_layout.h",
   "find": "float jitter[2]; // raster displacement in pixels (+right, +down)",
   "why": "the value PostFrameFacts::jitterX, jitterY carry unchanged (rule R1)"
  },
  {
   "file": "tests/f16/23.cmake",
   "find": "add_test(NAME f16_23_msl_math",
   "why": "the existing ctest that compiles a shared header as MSL with -fsyntax-only -Wall -Werror (no GPU): the form that the helper f17_add_msl of ticket 02 wraps, used for this ticket's MSL probe"
  }
 ],
 "tests": [
  {
   "id": "F17 06: every effect off gives the inactive plan",
   "level": "L1",
   "mutant": "count grain as a display operator in postStageRequested: with grainStrength 0.5 alone the plan is active"
  },
  {
   "id": "F17 06: stages appear in the order DoF, motion blur, bloom, display operators",
   "level": "L1",
   "mutant": "append bloom before motion blur: with all four on the stage list is {0, 2, 1, 3} instead of {0, 1, 2, 3}"
  },
  {
   "id": "F17 06: a requested stage that is not ready is absent",
   "level": "L1",
   "mutant": "ignore PostChainReady::stage: bloom requested and not ready gives stageCount 1 instead of 0"
  },
  {
   "id": "F17 06: the fixture pass replaces the pre-exposure pass",
   "level": "L1",
   "mutant": "keep preExposurePass true when the fixture pass is present: both flags are true"
  },
  {
   "id": "F17 06: a reference mode activates the chain input without a stage",
   "level": "L1",
   "mutant": "leave reference out of postChainRequested: with PostReference::Lens alone the plan is inactive"
  },
  {
   "id": "F17 06: the plan does not depend on the reconstruction mode",
   "level": "L1",
   "mutant": "skip the pre-exposure pass when the reconstruction is Denoised: preExposurePass is false for that mode only"
  },
  {
   "id": "F17 06: colour is output-sized RGBA16Float, guides are render-sized",
   "level": "L1",
   "mutant": "take the colour size from the render size: colorWidth is 2560 instead of 3840"
  },
  {
   "id": "F17 06: the fused chain replaces the three display passes by one and changes nothing else",
   "level": "L1",
   "mutant": "return 3 from postDisplayPassCount whenever fused is set: chromatic aberration, vignette and a look table under --post-chain fused give 3 passes instead of 1"
  },
  {
   "id": "F17 06: a debug view belongs to exactly one stage",
   "level": "L1",
   "mutant": "map PostDebugView::BlurTiles to the depth-of-field stage: postDebugViewStage(BlurTiles) is 0 instead of 1"
  },
  {
   "id": "F17 06: capture signals map to their points of the chain",
   "level": "L1",
   "mutant": "map signal 24 to the motion-blur position: postCapturePoint(24).stage is 1 instead of 2"
  },
  {
   "id": "F17 06: the pre-exposure pass declaration",
   "level": "L1",
   "mutant": "create \"Post pre-exposed HDR\" with the format of the source: RGBA32Float instead of RGBA16Float"
  },
  {
   "id": "F17 06: parameter blocks from settings and frame facts",
   "level": "L1",
   "mutant": "compute cocScalePx from the render height: 3.107242 instead of 4.660863"
  },
  {
   "id": "F17 06: the chain request agrees with the launcher's predicate",
   "level": "L1",
   "mutant": "drop the vignette term from postStageRequested: {--vignette, 0.5} gives false while f17ChainRequested gives true"
  },
  {
   "id": "F17 06: pre-exposure of an in-range value is the plain product",
   "level": "L1",
   "mutant": "clamp at 1 instead of 65504: (2, 4, 8) with exposure 0.5 gives (1, 1, 1) instead of (1, 2, 4)"
  },
  {
   "id": "F17 06: pre-exposed radiance is clamped to the finite half range",
   "level": "L1",
   "mutant": "remove the upper clamp: 1000000 with exposure 0.25 gives 250000 instead of 65504"
  },
  {
   "id": "F17 06: a NaN channel is written as 0",
   "level": "L1",
   "mutant": "write a NaN channel through (postIsNaN(c) ? c : POST_CLAMP(c, 0.0f, POST_HALF_MAX)): the NaN channel stays NaN (the check value.x == 0.0f fails) while the other two channels are (1, 2); removing the postIsNaN test is NOT caught on the CPU (section A, step 3)"
  },
  {
   "id": "F17 06: the identity-offset control adds 1/255 to every channel",
   "level": "L1",
   "mutant": "ignore POST_CHAIN_FLAG_IDENTITY_OFFSET: 0.5 with exposure 0.125 gives 0.0625 instead of 0.06642157"
  },
  {
   "id": "f17_06_msl_math",
   "level": "L0",
   "mutant": "declare POST_CHAIN_FLAG_PRE_EXPOSED outside namespace phosphor: the Metal compiler stops with an error that names u32"
  }
 ],
 "gates": [],
 "state": "merged"
}
```

## Objective
Everything the F17 chain decides without a GPU is one portable header tested on the CPU: which passes exist, in which order,
with which sizes and formats, which capture id reads which point, how the pre-exposure pass is declared, and what the five
parameter blocks contain.

## Contracts
Decisions: D01 (the chain runs on the reconstructed HDR at output size; depth and motion stay at render size), D02 (order depth
of field → motion blur → bloom → display operators), D09 (tile size), D13 (explicit and fused chain), D14 (nothing requested:
no pass; status `owner`), D18 as amended (intermediates are RGBA16Float and pre-exposed; the pre-exposure write clamps each
component to [0, 65504] and writes 0 for a NaN — both proposals until the value-range study of D18 is done). Rules R1, R2, R3
and R6 of `.scratch/f17/conventions.md`. Rule kept from F16: a pass exists only when it is requested AND its pipelines are
final, and the Metal side only supplies execution callbacks (model: the first anchor).

### A. `src/renderer/post/post_chain_math.h` (compiled as C++ and as MSL)
Includes `renderer/gpu_types.h`, `renderer/post/post_prelude.h`, `renderer/post/post_common_math.h`. Everything below is
inside `namespace phosphor { … }` in BOTH languages (the namespace rule of ticket 05: the MSL `u32` exists only inside that
namespace, and the header is compiled before the using-directives of the `.metal` file that includes it).
- `PHOSPHOR_GPU_CONSTANT u32 POST_CHAIN_FLAG_PRE_EXPOSED = 1u << 0;` — bit 0 of `GPUPostChainParams::flags` (ticket 04).
- `PHOSPHOR_GPU_CONSTANT u32 POST_CHAIN_FLAG_IDENTITY_OFFSET = 1u << 8;` — the negative control `identity-offset`
  (`f17::corrupt::kIdentityOffset`), a parameter flag, never a function constant.
- `PHOSPHOR_GPU_CONSTANT float POST_HALF_MAX = 65504.0f;` — the largest finite half float, computed by
  `python3 -I -c "print((2-2**-10)*2**15)"` → `65504.0`.
- `PHOSPHOR_GPU_CONSTANT float POST_IDENTITY_OFFSET = 1.0f / 255.0f;`
- `POST_FN post_f3 postChainPreExposed(post_f3 radiance, float exposure, u32 flags)`:
  1. `v = postPreExpose(radiance, exposure)` (ticket 05);
  2. when `flags & POST_CHAIN_FLAG_IDENTITY_OFFSET` is not zero, `POST_IDENTITY_OFFSET` is added to each of `v.x`, `v.y`, `v.z`;
  3. each channel `c` becomes `postIsNaN(c) ? 0.0f : POST_CLAMP(c, 0.0f, POST_HALF_MAX)` (the NaN test comes first: a clamp
     of a NaN is undefined under fast math).
  In C++ the NaN test is redundant: `POST_CLAMP` is `std::fmin(std::fmax(x, lo), hi)` (`post_prelude.h`) and IEEE `fmax`
  returns the non-NaN operand, so a NaN channel already becomes 0 without it, whatever produced the NaN. Model of the C++ path with IEEE `fmax`/`fmin` (Python has no `math.fmax`), for the NaN case
  (NaN, 4, 8) × 0.25 with the step as written, without the NaN test, with a NaN written through and with a NaN written as
  `POST_HALF_MAX`, then every channel of radiance {NaN, −NaN, ±infinity, 0, 1} × exposure {0, 0.25, NaN, +infinity} ×
  offset {0, 1/255} without the NaN test against the step as written:
  `python3 -I -c "n=float('nan'); i=float('inf'); mx=lambda a,b: b if a!=a else a if b!=b else max(a,b); mn=lambda a,b: b if a!=a else a if b!=b else min(a,b); cl=lambda c: mn(mx(c,0.0),65504.0); ref=lambda c: 0.0 if c!=c else cl(c); wr=lambda c: c if c!=c else cl(c); hm=lambda c: 65504.0 if c!=c else cl(c); print([[f(x*0.25) for x in (n,4.0,8.0)] for f in (ref,cl,wr,hm)], all(cl(r*e+o)==ref(r*e+o) for r in (n,-n,i,-i,0.0,1.0) for e in (0.0,0.25,n,i) for o in (0.0,1/255)))"`
  → `[[0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [nan, 1.0, 2.0], [65504.0, 1.0, 2.0]] True`.
  The test STAYS for MSL, where it is the only defined NaN handling: `metal::clamp(float, float, float)` is
  `return __metal_clamp(x, minval, maxval, __METAL_FAST_MATH__);` in every math mode (Metal toolchain header
  `include/metal/metal_common`), the header defines no NaN result for that builtin, and the shader library is built with
  fast math (ticket 05, `postIsNaN`). The CPU case therefore pins the defined result (0 in that channel, the others
  unchanged) and is killed by a NaN written through or written as `POST_HALF_MAX`; the removal of the test itself is
  checked by reading the code, not by an L1 case.
  The upper clamp keeps a value above the half range (and +infinity) from becoming infinity in an RGBA16Float target; the
  lower clamp removes negative radiance (and −infinity); a NaN becomes 0 so that no filter of the chain spreads it.
- **MSL probe of this header** (rule R9: a shared header is first compiled as MSL in the ticket that owns it; the first
  real user, `shaders/post_chain.metal`, belongs to ticket 07a, whose writer may not edit this header).
  `tests/f17/msl/06_post_chain_math.metal` starts with the five lines ticket 05 fixes for an F17 `.metal` file, with
  `#include "renderer/post/post_chain_layout.h"` and `#include "renderer/post/post_chain_math.h"` in the place it names,
  and defines one kernel:
  ```
  kernel void test_post_chain_math(constant GPUPostChainParams &chain [[buffer(0)]], device float *out [[buffer(1)]],
                                   uint tid [[thread_position_in_grid]]) {
      const post_f3 v = postChainPreExposed(float3(1.0f), chain.exposure, chain.flags | POST_CHAIN_FLAG_PRE_EXPOSED);
      if (tid == 0)
          out[0] = v.x + v.y + v.z + POST_HALF_MAX + POST_IDENTITY_OFFSET + float(POST_CHAIN_FLAG_IDENTITY_OFFSET);
  }
  ```
  It is registered in `tests/f17/06.cmake` as ctest `f17_06_msl_math` in the probe form of ticket 05, with the helper of
  ticket 02: `f17_add_msl(06 math tests/f17/msl/06_post_chain_math.metal)`.
  The file is never part of the shader library.
- Reference values, computed by
  `python3 -I -c "c=lambda v: 0.0 if v!=v else min(max(v,0.0),65504.0); print([c(x*0.25) for x in (1000000.0,100.0,-1.0)], [c(x*0.5) for x in (2.0,4.0,8.0)], c(0.5*0.125+1/255), 0.5*0.125, [c(x*0.25) for x in (float('nan'), float('inf'), float('-inf'))])"`
  → `[65504.0, 25.0, 0.0] [1.0, 2.0, 4.0] 0.06642156862745098 0.0625 [0.0, 65504.0, 0.0]`.

### B. `src/renderer/post/post_chain_rules.h` (C++ only, header-only, `inline`, `namespace phosphor`)
Includes `core/launch_options.h`, `core/launch_options_f17.h`, `renderer/f17_names.h`, `renderer/post/post_settings.h`,
`renderer/post/post_chain_layout.h`, `renderer/post/post_chain_math.h`, `rendergraph/render_graph.h`, then the standard
headers it uses itself, `<algorithm>` (`std::min`, `std::max`), `<array>`, `<cmath>` (`std::ceil`, `std::tan`), `<string>`
and `<utility>` (`std::move`), each named even when another header already brings it. No Metal header.

```
inline constexpr u32 POST_STAGE_DOF = 0, POST_STAGE_MOTION_BLUR = 1, POST_STAGE_BLOOM = 2, POST_STAGE_DISPLAY_OPS = 3;
inline constexpr u32 POST_STAGE_COUNT = 4;
inline constexpr u32 POST_NO_SLOT = ~0u;
enum class PostReconstruction : u8 { Native = 0, Temporal = 1, Denoised = 2 };

struct PostChainRequest {                 // fixed for a run
    PostSettings  settings;
    PostFixture   fixture = PostFixture::None;
    PostReference reference = PostReference::None;
    bool          identityOffset = false; // --debug-post-corrupt identity-offset
};
struct PostChainReady {                   // per frame: what is final right now
    bool preExposure = false;             // the pipeline of "Post pre-exposure"
    bool fixture = false;                 // the fixture stage reports present
    std::array<bool, POST_STAGE_COUNT> stage{};   // PostStage::present(settings) of each stage that exists
};
struct PostChainExtent { u32 outputWidth = 0, outputHeight = 0, renderWidth = 0, renderHeight = 0; };

struct PostChainPlan {
    bool active = false;                  // false: no F17 pass; the caller keeps its own textures
    bool fixturePass = false;             // "Post fixture" supplies colour, depth, motion and the unit exposure
    bool preExposurePass = false;         // "Post pre-exposure" supplies colour and the unit exposure
    u32  stageCount = 0;
    std::array<u32, POST_STAGE_COUNT> stages{};   // the present stages in execution order; entries past stageCount are 0
    bool fused = false;                   // settings.fused, forwarded to the stages
    bool fusedDisplay = false;            // the display-operator stage is present AND fused: it adds "Post fused display"
                                          // in place of "Post chromatic aberration", "Post vignette" and "Post grade"
    rg::Format colorFormat = rg::Format::Unknown; // RGBA16Float when active
    u32  colorWidth = 0, colorHeight = 0; // the output size when active
    u32  guideWidth = 0, guideHeight = 0; // the active region of depth and Motion pixels = the render size
    PostReconstruction reconstruction = PostReconstruction::Native; // recorded for the report only
    bool operator==(const PostChainPlan&) const = default;
};
```

Functions:
- `PostChainRequest postChainRequestFromOptions(const LaunchOptions& o)` = `{o.postSettings, o.postFixture, o.postReference,
  o.debugPostCorrupt == f17::corrupt::kIdentityOffset}`.
- `bool postStageRequested(const PostSettings& s, u32 stage)`: `POST_STAGE_DOF` → `s.dof.enabled`; `POST_STAGE_MOTION_BLUR` →
  `s.motionBlur.enabled`; `POST_STAGE_BLOOM` → `s.bloom.enabled`; `POST_STAGE_DISPLAY_OPS` → `!s.grade.lutPath.empty() ||
  s.lensEffects.chromaticStrength > 0 || s.lensEffects.vignetteStrength > 0`; any other index → false. Grain is in no stage
  (it has no pass: conventions.md).
- `bool postChainRequested(const PostChainRequest& r)`: any of the four stages requested, or `r.fixture != PostFixture::None`,
  or `r.reference != PostReference::None`, or `r.identityOffset`.
- `PostChainPlan planPostChain(const PostChainRequest& r, const PostChainReady& ready, const PostChainExtent& e,
  PostReconstruction reconstruction)`:
  1. not `postChainRequested(r)` → return `PostChainPlan{}`.
  2. `fixturePass = r.fixture != PostFixture::None && ready.fixture`; `preExposurePass = !fixturePass && ready.preExposure`.
     Neither → return `PostChainPlan{}` (the first pass of the chain cannot run yet, so no stage may run).
  3. `active = true`; for `stage` = 0, 1, 2, 3 in this order: when `postStageRequested(r.settings, stage) && ready.stage[stage]`,
     append it to `stages` and increment `stageCount`.
  4. `fused = r.settings.fused`; `fusedDisplay = fused && (POST_STAGE_DISPLAY_OPS is in stages)`;
     `colorFormat = rg::Format::RGBA16Float`; `colorWidth = e.outputWidth`; `colorHeight = e.outputHeight`;
     `guideWidth = e.renderWidth`; `guideHeight = e.renderHeight`; `reconstruction` as given.
  The reconstruction mode changes no other field: one position serves native, temporal and denoised reconstruction (D01).
  A fixture that is requested but not ready falls back to the pre-exposure pass on the real scene; the report states it
  (`post.fixture_present`, ticket 07b).
- The fused plan (rule R6): `u32 postDisplayPassCount(const PostSettings& s, bool fused)` = the number of passes the
  display-operator stage adds. Explicit: one for each of `s.lensEffects.chromaticStrength > 0` (`Post chromatic
  aberration`), `s.lensEffects.vignetteStrength > 0` (`Post vignette`), `!s.grade.lutPath.empty()` (`Post grade`), in that
  order (D02). Fused: 1 (`Post fused display`) when at least one of the three holds, else 0. `--post-chain fused` changes
  nothing else in the plan: every other field of two plans that differ only in `settings.fused` is equal. Ticket 45 (stage)
  and ticket 52 (the fused pass, through `addFusedDisplay(rg::RenderGraph &, const PostStageIO &)`) add the passes; this
  function is what they and the report are checked against.
- Debug views (rule R3): `constexpr u32 postDebugViewStage(PostDebugView v)` = the stage that owns the view:
  `Coc`, `DofNear`, `DofFar` → `POST_STAGE_DOF`; `BlurVector`, `BlurTiles` → `POST_STAGE_MOTION_BLUR`; `BloomLevel` →
  `POST_STAGE_BLOOM`; `None` → `POST_STAGE_COUNT` (no stage). The owning stage adds the pass `Post debug view`
  (`f17::pass::kDebugView`); the contract of that pass is in ticket 07.
- Capture points:
  ```
  enum class PostCaptureKind : u8 { None, ChainInput, AfterStage, StageOwned };
  struct PostCapturePoint { PostCaptureKind kind = PostCaptureKind::None; u32 stage = 0; };
  constexpr PostCapturePoint postCapturePoint(u32 signal);
  u32 postCaptureSlot(const PostChainPlan& plan, u32 stage);
  ```
  | signal | point |
  |---|---|
  | 21 | `{ChainInput, 0}` |
  | 22 | `{AfterStage, POST_STAGE_DOF}` |
  | 23 | `{AfterStage, POST_STAGE_MOTION_BLUR}` |
  | 24 | `{AfterStage, POST_STAGE_BLOOM}` |
  | 28 | `{AfterStage, POST_STAGE_DISPLAY_OPS}` |
  | 25 | `{StageOwned, POST_STAGE_DOF}` |
  | 26, 27 | `{StageOwned, POST_STAGE_MOTION_BLUR}` |
  | any other | `{None, 0}` |

  Slot 0 is the chain input; slot k (k ≥ 1) is the output of the k-th present stage. `postCaptureSlot(plan, stage)` =
  `k + 1` when `plan.stages[k] == stage` for a `k < plan.stageCount`, otherwise `POST_NO_SLOT`. The launcher refuses an
  `AfterStage` or `StageOwned` signal whose stage is off (ticket 03a, rule R3), so `POST_NO_SLOT` can only mean "requested
  but its pipelines are not final in this frame"; the host then has no source and ticket 07b ends the run with an error — a
  capture never silently reads another point. `StageOwned` signals are answered by `PostStage::captureSource(signal)` of that
  stage with the view texture of `Post debug view` (ticket 07).
- The pre-exposure pass:
  ```
  struct PostPreExposureRefs { rg::TextureRef color, unitExposure; };
  PostPreExposureRefs addPostPreExposurePass(rg::RenderGraph& graph, const PostChainPlan& plan, rg::TextureRef source,
                                             rg::TextureRef exposure, rg::ExecuteFn execute);
  ```
  When `!plan.preExposurePass` it adds nothing and returns two invalid refs. Otherwise it adds exactly one pass, with these
  existing calls of `rendergraph/render_graph.h`:
  `graph.addPass(std::string(f17::pass::kPreExposure), rg::PassType::Compute, setup, std::move(execute))`, where `setup` does, in
  this order: `b.read(source, rg::Usage::ShaderRead, rg::StageDispatch)`; `b.read(exposure, rg::Usage::ShaderRead,
  rg::StageDispatch)`; `color = b.createTexture("Post pre-exposed HDR", {plan.colorFormat, plan.colorWidth, plan.colorHeight})`
  then `color = b.write(color, rg::Usage::ShaderWrite, rg::StageDispatch)`; `unitExposure = b.createTexture("Post unit
  exposure", {rg::Format::R16Float, 1, 1})` then `unitExposure = b.write(unitExposure, rg::Usage::ShaderWrite,
  rg::StageDispatch)`; `b.setProfileShaders("post_pre_exposure")`. The setup callback runs inside `addPass`, so the two refs are
  set when `addPass` returns (as in the first anchor's file). `source` is the reconstructed HDR (RGBA16Float or RGBA32Float,
  output size); `exposure` is the 1×1 R16Float texture written by the existing `Exposure` pass. "Post unit exposure" holds
  1.0: it is what `Display tone map` multiplies by when the chain ran, so the exposure is applied once and `post_fs` is not
  edited (D18 as amended).
- Parameter blocks:
  ```
  struct PostFrameFacts {
      u64   frameIndex = 0;           // index of the frame in the run, starting at 0
      float deltaTime = 0;            // seconds since the previous frame
      bool  historyValid = false;     // the previous frame's motion and matrices describe this view
      float nearPlane = 0.05f;        // metres
      float fovYRadians = 1.0471976f; // vertical field of view
      float jitterX = 0, jitterY = 0; // raster jitter in render pixels, +right and +down: GPUTemporalParams::jitter (third
                                      // anchor); 0 when the frame has no jitter (rule R1)
      float exposure = 0;             // the pre-exposure multiplier when the CPU knows it (manual exposure with
                                      // auto-exposure off), else 0 (ticket 04, field chain.exposure)
      float focusDistance = 3.0f;     // metres: the focus distance of THIS frame (f17FocusDistanceAtFrame of ticket 03a)
  };
  struct PostChainBlocks { GPUPostChainParams chain; GPULensParams lens; GPUBloomParams bloom;
                           GPUMotionBlurParams motionBlur; GPUDisplayOpsParams displayOps; };
  PostChainBlocks fillPostChainBlocks(const PostChainRequest& r, const PostChainExtent& e, const PostFrameFacts& f);
  ```
  | block | field ← value |
  |---|---|
  | `chain` | `outputWidth`, `outputHeight`, `renderWidth`, `renderHeight` ← `e`; `renderToOutputX` ← `float(e.renderWidth) / float(e.outputWidth)`; `renderToOutputY` ← `float(e.renderHeight) / float(e.outputHeight)`; `exposure` ← `f.exposure`; `deltaTime` ← `f.deltaTime` (seconds); `historyValid` ← 1 or 0; `frameIndex` ← `u32(f.frameIndex)`; `nearPlane` ← `f.nearPlane` (metres); `flags` ← `POST_CHAIN_FLAG_PRE_EXPOSED` always, also when `f.exposure` is 0 (the bit says the chain input is pre-exposed, which holds whenever the chain runs, D18; `exposure` 0 only means the CPU does not know the multiplier, which the GPU reads from the `Exposure` texture), or-ed with `POST_CHAIN_FLAG_IDENTITY_OFFSET` when `r.identityOffset`; `jitterX`, `jitterY` ← `f.jitterX`, `f.jitterY`, and both 0 when `r.fixture != PostFixture::None` (the depth and motion of a fixture are analytic and not jittered, whatever the reconstruction of the run does: request of the depth-of-field lane) |
  | `lens` | with `L` = a copy of `r.settings.lens` whose `focusDistance` is `f.focusDistance`: `focalLength` ← `lensFocalLength(f.fovYRadians, L.sensorHeight)`; `fNumber`, `focusDistance`, `sensorHeight` ← `L`; `cocScalePx` ← `lensCocScalePx(L, f.fovYRadians, float(e.outputHeight))`; `maxCocRadiusPx` ← `r.settings.dof.maxRadiusPx`; `bladeCount`, `bladeRotation` ← `L` |
  | `bloom` | `strength`, `dirtIntensity`, `levels` ← `r.settings.bloom`; `pad` ← 0 |
  | `motionBlur` | `shutterFraction`, `maxRadiusPx`, `samples` ← `r.settings.motionBlur`; `tileSize` ← `std::min(std::max(u32(std::ceil(maxRadiusPx)), 1u), 64u)` (D09 amended 2026-12-17: `maxRadiusPx` is the half-spread `R`, the blur vector is clamped to `2R`, and the tile size equals `R`, [R122], [R123]; output pixels; ticket 33 compares this value with its own `motionBlurTileSize`) |
  | `displayOps` | `lutEvMin`, `lutEvMax` ← `r.settings.grade.evMin`, `evMax`; `lutEnabled` ← 1 when `!r.settings.grade.lutPath.empty()`, else 0; `pad` ← 0; `chromaticStrength`, `vignetteStrength` ← `r.settings.lensEffects`; `tanHalfFovY` ← `std::tan(f.fovYRadians / 2)`; `aspect` ← `float(e.outputWidth) / float(e.outputHeight)` |

  The circle of confusion is scaled for the output height because every stage works at output size (D01). The focus distance
  comes from the frame facts, never from `r.settings.lens.focusDistance`, so that a focus script (`--lens-focus-script`) moves
  it per frame. Reference values for output 3840×2160, render 2560×1440, default settings, field of view 60 degrees,
  computed by
  `python3 -I -c "import math; h=0.024; fov=math.radians(60); f=h/(2*math.tan(fov/2)); A=f/2.8; print(f, A*f/(3.0-f)*2160/h, A*f/(3.0-f)*1440/h, math.tan(fov/2), 3840/2160, 2560/3840, 1440/2160, A*f/(6.0-f)*2160/h)"`
  → `0.020784609690826534 4.660862833510429 3.107241889006953 0.5773502691896256 1.7777777777777777 0.6666666666666666
  0.6666666666666666 2.3223305031325006` (focal length; `cocScalePx` for 2160 rows; the same for 1440 rows — the mutant's
  value; `tanHalfFovY`; `aspect`; `renderToOutputX`; `renderToOutputY`; `cocScalePx` for 2160 rows with a focus distance of
  6 m), and by `python3 -I -c "import math; print([min(max(math.ceil(r),1),64) for r in (32.0, 20.5, 0.25, 100.0)])"` →
  `[32, 21, 1, 64]` (`tileSize` for the default radius and for radii of 20.5, 0.25 and 100).

## Steps
### Step 1 — Stubs and tests (red)
- **Do:** Write `tests/f17/06.cmake` with the one line
  `f17_add_doctest(06 test_post_chain_math.cpp test_post_chain_rules.cpp)` (helper of ticket 02; ctest `f17_06_doctest`).
  Write `post_chain_math.h` with the four constants of section A and `postChainPreExposed` as a stub that returns `radiance`
  unchanged. Write `post_chain_rules.h` with every constant, enum and struct of section B and every function as a stub:
  `postChainRequestFromOptions` returns `PostChainRequest{}`; `postStageRequested` and `postChainRequested` return false;
  `planPostChain` returns `PostChainPlan{}`; `postDisplayPassCount` returns 0; `postDebugViewStage` returns
  `POST_STAGE_COUNT`; `postCapturePoint` returns `{PostCaptureKind::None, 0}`; `postCaptureSlot` returns 0;
  `addPostPreExposurePass` adds nothing and returns two invalid refs; `fillPostChainBlocks` returns `PostChainBlocks{}`.
  Write the two test files with the seventeen cases of the JSON block. "All ready" below means
  `PostChainReady{true, true, {true, true, true, true}}`; the extent is `{3840, 2160, 2560, 1440}`.
  `tests/f17/test_post_chain_math.cpp` (the last four cases of the JSON block; tolerance 1e-7 unless a value is exact):
  - (in range) (2, 4, 8) × 0.5 with flags `POST_CHAIN_FLAG_PRE_EXPOSED` → (1, 2, 4);
  - (clamp) (1000000, 100, −1) × 0.25 → (65504, 25, 0); (+infinity, −infinity, 4) × 0.25 → (65504, 0, 1);
  - (NaN) (NaN, 4, 8) × 0.25 → (0, 1, 2), checked with `value.x == 0.0f` (the NaN is
    `std::numeric_limits<float>::quiet_NaN()`, header `<limits>`); this pins the defined result, not the presence of the
    `postIsNaN` test, which the C++ clamp makes redundant (section A, step 3);
  - (offset) (0.5, 0.5, 0.5) × 0.125 → 0.0625 per channel without the offset flag and 0.06642157 per channel with it.
  `tests/f17/test_post_chain_rules.cpp` (the first thirteen cases):
  1. Default request, all ready → `plan == PostChainPlan{}`. Request with only `lensEffects.grainStrength = 0.5f` → the same.
  2. All four stages requested (`dof.enabled`, `motionBlur.enabled`, `bloom.enabled`, `lensEffects.vignetteStrength = 0.5f`),
     all ready → `stageCount == 4`, `stages == {0, 1, 2, 3}`. Bloom and DoF only → `stageCount == 2`, first two entries {0, 2}.
     Motion blur and `grade.lutPath = "look.cube"` only → {1, 3}.
  3. Bloom requested, `ready.stage[POST_STAGE_BLOOM] = false`, `ready.preExposure = true` → `active`, `preExposurePass`,
     `stageCount == 0`. Bloom requested and ready but `ready.preExposure = false`, `ready.fixture = false` →
     `plan == PostChainPlan{}`.
  4. `fixture = PostFixture::Impulse`, all ready → `fixturePass && !preExposurePass`. The same with `ready.fixture = false` →
     `!fixturePass && preExposurePass`. The same with both false → `PostChainPlan{}`.
  5. `reference = PostReference::Lens` alone, all ready → `active`, `preExposurePass`, `stageCount == 0`.
  6. Bloom requested, all ready: the three plans for `Native`, `Temporal`, `Denoised` have `preExposurePass` true, and after
     setting their `reconstruction` fields to the same value they compare equal.
  7. Bloom requested, all ready → `colorFormat == rg::Format::RGBA16Float`, `colorWidth == 3840`, `colorHeight == 2160`,
     `guideWidth == 2560`, `guideHeight == 1440`.
  8. (fused) Settings S with `chromaticStrength = 0.5f`, `vignetteStrength = 0.5f`, `grade.lutPath = "look.cube"`:
     `postDisplayPassCount(S, false) == 3`, `postDisplayPassCount(S, true) == 1`; with only the vignette: 1 and 1; with
     `PostSettings{}`: 0 and 0. Plans of S with bloom, all ready, explicit (`pe`) and with `S.fused = true` (`pf`):
     `!pe.fusedDisplay`, `pf.fused && pf.fusedDisplay`; after `pf.fused = pf.fusedDisplay = false` the two plans compare
     equal. Bloom alone with `fused = true` → `fused && !fusedDisplay`.
  9. (debug view) `postDebugViewStage` of `Coc`, `DofNear`, `DofFar` is 0; of `BlurVector`, `BlurTiles` is 1; of
     `BloomLevel` is 2; of `None` is `POST_STAGE_COUNT`.
  10. (capture) the eight signals 21 … 28 of the table, one check of `kind` and one of `stage` each (26 and 27 are two
      signals of one row: both `{StageOwned, POST_STAGE_MOTION_BLUR}`); for the row `any other`, `postCapturePoint(20).kind == PostCaptureKind::None`, the same for 29; with the
      plan of "bloom and DoF only" (stages {0, 2}): `postCaptureSlot(plan, POST_STAGE_DOF) == 1`,
      `postCaptureSlot(plan, POST_STAGE_BLOOM) == 2`, `postCaptureSlot(plan, POST_STAGE_MOTION_BLUR) == POST_NO_SLOT`,
      `postCaptureSlot(plan, POST_STAGE_DISPLAY_OPS) == POST_NO_SLOT`; with a plan without stages every stage gives
      `POST_NO_SLOT`.
  11. (pre-exposure pass) on an `rg::RenderGraph g`, `source = g.importTexture("Reconstructed HDR",
      {rg::Format::RGBA32Float, 3840, 2160}, rg::ImportContentsDefined | rg::ImportPerFrame)` and `exposure =
      g.importTexture("Exposure", {rg::Format::R16Float, 1, 1}, rg::ImportContentsDefined)`. The flag
      `rg::ImportContentsDefined` is required in the TEST: `RenderGraph::addRead` refuses a read of version 0 of an import
      without it (`src/rendergraph/render_graph.cpp`: `if (version == 0 && !(r.imported && (r.importFlags &
      ImportContentsDefined)))` → error `read before anything wrote it`, and the read is not recorded). In the engine the
      two textures are imported without that flag (`ImportOutput`) and the chain reads the versions the `Exposure` pass and
      the reconstruction have WRITTEN, which is allowed; a test has no such producer. The case checks
      `g.errors().empty()` after the call. With the plan of case 7 and an empty
      `rg::ExecuteFn`: `g.passes().size()` grows by exactly 1; the new `rg::PassNode` has `name == "Post pre-exposure"`,
      `type == rg::PassType::Compute`, two reads (resources `source.resource` and `exposure.resource`, both
      `rg::Usage::ShaderRead` with `stages == rg::StageDispatch`) and two writes (both `rg::Usage::ShaderWrite`,
      `rg::StageDispatch`); `g.resources()[refs.color.resource]` has name "Post pre-exposed HDR" and `texture` = RGBA16Float,
      3840 × 2160; `g.resources()[refs.unitExposure.resource]` has name "Post unit exposure" and `texture` = R16Float, 1 × 1;
      the pass's `profileShaders` contains "post_pre_exposure". With `PostChainPlan{}` the function adds no pass and both
      refs are invalid (`!refs.color.valid()`).
  12. (blocks) default settings, the extent above, facts `{frameIndex 7, deltaTime 0.0166667f, historyValid true, nearPlane
      0.05f, fovYRadians 1.0471976f, jitterX 0.25f, jitterY -0.375f, exposure 0.5f, focusDistance 3.0f}`: `chain` = 3840,
      2160, 2560, 1440, 0.6666667, 0.6666667, exposure 0.5, deltaTime 0.0166667, historyValid 1, frameIndex 7, nearPlane
      0.05, `flags == POST_CHAIN_FLAG_PRE_EXPOSED`, `jitterX == 0.25f`, `jitterY == -0.375f`; `lens.focalLength` 0.02078461,
      `lens.cocScalePx` 4.660863, `lens.maxCocRadiusPx` 32, `lens.fNumber` 2.8, `lens.focusDistance` 3, `lens.sensorHeight`
      0.024, `lens.bladeCount` 0; `bloom` = 0.04, 0, 6, 0; `motionBlur` = 0.5, 32, 12, `tileSize` 32;
      `displayOps.lutEvMin` −12, `lutEvMax` 12, `lutEnabled` 0, `pad` 0, `tanHalfFovY` 0.5773503, `aspect` 1.7777778. Float
      fields compare with `doctest::Approx(expected).epsilon(1e-5)`: doctest's default scale 1 makes it
      `|a − b| < 1e-5 · (1 + max(|a|, |b|))`, so an expected 0 (`bloom.dirtIntensity`) has the absolute floor 1e-5;
      `u32` fields, and `jitterX`, `jitterY`, compare with `==`. Then one change at a time: facts `exposure = 0.0f` →
      `chain.exposure == 0.0f` and `chain.flags == POST_CHAIN_FLAG_PRE_EXPOSED`; `identityOffset = true` → `chain.flags ==
      (POST_CHAIN_FLAG_PRE_EXPOSED | POST_CHAIN_FLAG_IDENTITY_OFFSET)`; `motionBlur.maxRadiusPx = 20.5f` → `tileSize == 21`;
      `historyValid = false` → `chain.historyValid == 0`; `grade.lutPath = "look.cube"` → `displayOps.lutEnabled == 1`;
      facts `focusDistance = 6.0f` (settings unchanged) → `lens.focusDistance == 6` and `lens.cocScalePx` 2.322331;
      request `fixture = PostFixture::FocusChart` (facts unchanged, jitter 0.25 and −0.375) → `chain.jitterX == 0.0f` and
      `chain.jitterY == 0.0f`.
  13. (agreement) For each argv of this list, prepend the program name `"phosphor"` (`parseLaunchOptions` skips
      `argv[0]`; the same form as `parseArgs` in `tests/f17/test_f17_options.cpp`), parse with the real
      `parseLaunchOptions` (bench count 8), check that it returns true, and check
      `postChainRequested(postChainRequestFromOptions(o)) == f17ChainRequested(o)` and that both equal the literal: `{}` →
      false; `{--grain, 0.5}` → false; `{--dof, on}`, `{--motion-blur, on}`, `{--bloom, on}`, `{--grade-lut, look.cube}`,
      `{--chromatic-aberration, 0.5}`, `{--vignette, 0.5}`, `{--post-fixture, impulse}`,
      `{--debug-post-corrupt, identity-offset}`,
      `{--post-reference, lens:4, --fixed-timestep, --warmup, 0, --frames, 8}` → true.
- **Red:** the build succeeds and `{TESTS} -tc="F17 06:*"` reports `test cases: 17 | 1 passed | 16 failed`. The one that
  passes is `every effect off gives the inactive plan` (the stub plan is the inactive plan); every other case holds a check
  the stubs fail.
- **Green:** the red run above, recorded before any stub is replaced.
- **Stop if:** `post_prelude.h` has no `POST_CLAMP`, `post_common_math.h` no `postIsNaN`, or `post_f3` no `+` with a scalar
  (ticket 05 differs from its contract); or a block of `post_chain_layout.h` has no field with a name of the table of
  section B (ticket 04 differs: name the field).

### Step 2 — Chain maths
- **Do:** Replace the stub of `postChainPreExposed` by the three steps of section A. Write the probe
  `tests/f17/msl/06_post_chain_math.metal` and add its `f17_add_msl` line to `tests/f17/06.cmake` as section A states.
- **Green:** `{TESTS} -tc="F17 06:*"` reports `test cases: 17 | 5 passed | 12 failed` (the four maths cases now pass);
  ctest `f17_06_msl_math` passes (a compiler run with `-fsyntax-only -Wall -Werror`: no GPU).
- **Stop if:** the NaN case fails because a finite channel (4 or 8) comes out as 0, i.e. `postIsNaN` of ticket 05 is true
  for a finite value (report it there; do not replace it by `v != v`); or the Metal
  compiler rejects `post_chain_layout.h` (ticket 04, whose own probe `f17_04_msl_layout` should have shown it: report the
  message and the line; correct nothing in that file) or rejects `post_chain_math.h` for a spelling the prelude of ticket
  05 fixes (report it there).

### Step 3 — The plan
- **Do:** Replace the stubs of `postChainRequestFromOptions`, `postStageRequested`, `postChainRequested`, `planPostChain`,
  `postDisplayPassCount` and `postDebugViewStage`.
- **Green:** `{TESTS} -tc="F17 06:*"` reports `test cases: 17 | 14 passed | 3 failed` (cases 2–9 and 13 of the rules file
  now pass; the capture, pre-exposure-pass and blocks cases still fail).
- **Stop if:** the agreement case fails for an argv with correct code on this side: the predicate of ticket 03a differs from
  section B (report the argv; do not adapt either list locally).

### Step 4 — Capture points
- **Do:** Replace the stubs of `postCapturePoint` and `postCaptureSlot`.
- **Green:** `{TESTS} -tc="F17 06:*"` reports `test cases: 17 | 15 passed | 2 failed`.
- **Stop if:** `f17::capture` of ticket 03a gives other ids than 21 … 28 for the names of the table.

### Step 5 — The pre-exposure pass declaration
- **Do:** Replace the stub of `addPostPreExposurePass`.
- **Green:** `{TESTS} -tc="F17 06:*"` reports `test cases: 17 | 16 passed | 1 failed`.
- **Stop if:** `rg::PassBuilder::createTexture` or `rg::RenderGraph::importTexture` does not take the arguments quoted in
  section B (the graph API changed: report the signature found in `src/rendergraph/render_graph.h`).

### Step 6 — Parameter blocks
- **Do:** Replace the stub of `fillPostChainBlocks`.
- **Green:** `{TESTS} -tc="F17 06:*"` reports `test cases: 17 | 17 passed | 0 failed`; the whole `{TESTS}` reports 0 failed.
- **Stop if:** a value of case 12 differs from the quoted command's output by more than the tolerance with the formulas of
  section B typed as written (the table and the command disagree: report both numbers).

## Done when
ctest `f17_06_doctest` passes (it runs `{TESTS} -tc="F17 06:*"`: 17 cases, 0 failed), the whole `{TESTS}` reports 0 failed,
and ctest `f17_06_msl_math` passes (the header compiled as MSL with warnings as errors). Writer, levels L0 and L1.
Nothing in this ticket runs on the device.

## Out of scope
Any Metal object, argument table or dispatch (ticket 07a). The stage interface and the `Post debug view` contract (ticket 07).
The insertion into the frame, the graph key and the capture wiring (ticket 07b). The passes of the four stages and of the
fixture (their own tickets); the fused pass itself (tickets 51, 52). Effect-only parameter blocks (rule R2: each effect's
maths header).

## Cold-read answer key
- Files touched: the six files of `owns`.
- Where is `post_chain_math.h` first compiled as MSL: step 2 of this ticket, ctest `f17_06_msl_math`.
- First red test: `F17 06: stages appear in the order DoF, motion blur, bloom, display operators`, failing by value against
  the stub plan (`stageCount` 0 instead of 4); the red run reports 16 failed of 17.
- When does the chain have no pass at all: nothing requested, or neither the fixture stage nor the pre-exposure pipeline ready.
- What `--post-chain fused` changes: `fused`, and `fusedDisplay` when the display-operator stage is present; the stage then
  adds one pass instead of up to three. Nothing else.
- What `postCaptureSlot` returns for a stage that is not in the plan: `POST_NO_SLOT`; the capture has no source.
- What a NaN in the scene radiance becomes: 0, in that channel only.
- Whether an L1 case catches the removal of the `postIsNaN` test: no; in C++ `std::fmax` already turns a NaN into 0, the
  test is kept for MSL (fast-math `metal::clamp`), and the NaN case is killed by a NaN written through.
- Command that proves the ticket is written: ctest `f17_06_doctest` passing with 17 cases.
- Stops: prelude without `POST_CLAMP` or `postIsNaN`; a block field missing; disagreement with the launcher's predicate; graph
  API differs; a quoted value and its formula disagree.
