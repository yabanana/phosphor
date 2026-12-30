```json plan-ticket
{
 "id": "33",
 "title": "Motion blur rules: the passes in the graph, the debug-view pass, the frame block and the rule that zeroes the blur vector",
 "epic": "F17.3",
 "kind": "integration",
 "roadmap": [
  "F17.3"
 ],
 "blocked_by": [
  {
   "id": "32",
   "why": "motion_blur_math.h supplies motionBlurTileCount and MOTION_BLUR_MAX_TILE for the plan, motionBlurGate (the function the rule is tested against), GPUMotionBlurFrame, the MOTION_BLUR_VIEW_* values and motionBlurCorruptionId that this header fills the frame block with (rule R2)"
  },
  {
   "id": "06",
   "why": "fillPostChainBlocks and PostFrameFacts of post_chain_rules.h turn the frame facts into GPUPostChainParams::historyValid, deltaTime and GPUMotionBlurParams::tileSize; the rule test runs through them, and the chain rules fix what the second stage receives"
  },
  {
   "id": "03a",
   "why": "the pass names are the constants kBlurVector, kBlurTileMax, kBlurNeighbourMax, kMotionBlur and the name of the pass Post debug view (rule R3) of src/renderer/f17_names.h, which also defines PostDebugView"
  },
  {
   "id": "04",
   "why": "MotionBlurSettings (enabled, maxRadiusPx) is defined by post_settings.h; the plan reads it"
  },
  {
   "id": "02",
   "why": "tests/f17/33.cmake calls the helper f17_add_doctest of ticket 02, which registers the ctest f17_33_doctest"
  }
 ],
 "needs": [],
 "decisions": [
  "D01",
  "D02",
  "D09",
  "D18"
 ],
 "lane": "motion-blur",
 "owns": [
  "src/renderer/post/motion_blur_rules.h",
  "tests/f17/test_motion_blur_rules.cpp",
  "tests/f17/33.cmake"
 ],
 "anchors": [
  {
   "file": "src/renderer/opaque_depth_copy_rules.h",
   "find": "inline rg::TextureRef addOpaqueDepthCopyPasses(",
   "why": "the model of a portable function that declares compute passes with exact accesses and takes the execution callbacks as arguments"
  },
  {
   "file": "tests/test_opaque_depth_copy.cpp",
   "find": "size_t passesNamed(const rg::RenderGraph& g, const std::string& name) {",
   "why": "the model of the graph test helpers (passesNamed, passIndex) and of the checks on reads, writes, formats and sizes"
  },
  {
   "file": "src/renderer/history_registry.h",
   "find": "Decision begin(u32 view, Extent extent, u64 scene, bool cameraCut = false, bool explicitReset = false);",
   "why": "the engine's history decision: the first frame and a camera cut both return reset = true; the rule test drives it"
  },
  {
   "file": "src/rendergraph/render_graph.h",
   "find": "using ExecuteFn = std::function<void(PassContext&)>;",
   "why": "the type of the four execution callbacks"
  }
 ],
 "tests": [
  {
   "id": "F17 33: vector is zeroed with invalid history",
   "level": "L1",
   "mutant": "remove the term !s.historyValid: the state {false, false, false, 1/60} returns false instead of true"
  },
  {
   "id": "F17 33: vector is zeroed on a camera cut",
   "level": "L1",
   "mutant": "remove the term s.cameraCut: the state {true, true, false, 1/60} returns false instead of true"
  },
  {
   "id": "F17 33: vector is zeroed on the first frame",
   "level": "L1",
   "mutant": "remove the term s.firstFrame: the state {true, false, true, 1/60} returns false instead of true"
  },
  {
   "id": "F17 33: vector is zeroed with zero frame time",
   "level": "L1",
   "mutant": "test s.frameTime < 0.0f instead of !(s.frameTime > 0.0f): the state {true, false, false, 0} returns false instead of true"
  },
  {
   "id": "F17 33: history registry decisions map to the rule",
   "level": "L1",
   "mutant": "return historyValid = reset (not negated) from motionBlurStateFromHistory: case (b), a view whose history was written (reset false), is reported zeroed instead of not zeroed"
  },
  {
   "id": "F17 33: chain blocks carry the rule to the gate",
   "level": "L1",
   "mutant": "return historyValid = s.historyValid from motionBlurGateWords (ignoring the cut): the camera-cut state fills chain.historyValid 1 and motionBlurGate returns 1 instead of 0"
  },
  {
   "id": "F17 33: plan sizes and tile size",
   "level": "L1",
   "mutant": "compute the tile counts as size / tileSize without rounding up: 1920x1080 with tile 32 gives 60 x 33 instead of 60 x 34 (python3 -c \"print(1080//32)\" prints 33)"
  },
  {
   "id": "F17 33: absent when off or not final",
   "level": "L1",
   "mutant": "drop the pipelinesFinal term of present: a plan with enabled settings and pipelines not final is present and adds 4 passes instead of 0"
  },
  {
   "id": "F17 33: four passes with exact accesses",
   "level": "L1",
   "mutant": "omit b.read(vector) in the Post motion blur pass: that pass has 2 reads instead of 3"
  },
  {
   "id": "F17 33: transient bytes",
   "level": "L1",
   "mutant": "count the tile textures once instead of twice: 1920x1080 gives 33193920 instead of 33210240 (python3 -c \"print(16*1920*1080+8*60*34)\")"
  },
  {
   "id": "F17 33: view mode and frame block",
   "level": "L1",
   "mutant": "map PostDebugView::BlurTiles to MOTION_BLUR_VIEW_VECTOR in motionBlurViewMode: the tile view returns 1 instead of 2"
  },
  {
   "id": "F17 33: debug view pass is added only on request",
   "level": "L1",
   "mutant": "add the pass Post debug view whenever the plan is present: the plan with view MOTION_BLUR_VIEW_NONE adds 5 passes instead of 4"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
One portable header declares the motion blur passes into the frame graph (names, accesses, formats, sizes, presence),
including the pass `Post debug view` that is the source of the capture signals 26 and 27, fills the stage's own GPU block,
and holds the rule that zeroes the blur vector; CPU tests prove each of the four zeroing conditions and the exact pass set.
`motionBlurVectorZeroed`, `motionBlurStateFromHistory` and `motionBlurGateWords` are the SPECIFICATION of the frame facts:
the engine does not call them (ticket 07b derives the same two words from `GPUTemporalParams`, and nothing in the engine
fills `cameraCut` or `firstFrame` separately, because the history registry already folds both into `reset`). The registry
case is the only CPU link between this specification and what runs; the device proof of the conditions is gates MBL-5 and
MBL-6 of ticket 38 alone.

## Contracts
Decisions implemented: D01 and D02 (motion blur is the second stage of the chain and runs after reconstruction at output
resolution: its colour input is the output of the depth of field stage or the chain input), D09 (no blur without a valid
history, on a camera cut, on the first frame or with a zero frame time; as amended 2026-12-17 the maximum radius `R` is the
maximum half-spread of a pixel's blur, the blur vector is clamped to `2R`, and the tile side equals `R`, the choice of the
sources — [R123] p. 3 Eqs. 1–2 and [R124] p. 2, research items M6, M9, M11: with a half-spread of at most `R` a pixel's blur
reaches at most into the adjacent tile, which the 3 × 3 neighbour maximum covers; spike S7 of ticket P09 measures only the
cost of the tile passes, not another tile side), D18 (the colour input is pre-exposed RGBA16Float).
Conventions rule R2 (the block `GPUMotionBlurFrame` of ticket 32 is filled here) and rule R3 (every capture source is an
output-sized RGBA16Float texture; signals 26 and 27 are read from the view texture of the pass `Post debug view`, which the
stage adds only when that signal or the matching `--debug-post-view` is requested). Ticket 03a turns both requests into one
value, `f17EffectiveDebugView(options)` (the view of `--debug-post-view`, or the view of the capture signal: 26 →
`blur-vector`, 27 → `blur-tiles`; its refusal row 32 rejects a signal with another view), and the chain passes that value
to the stage in `PostStageIO::debugView`; whether the view is also shown on the screen is the chain's matter, not the
stage's.
The header itself includes no file of ticket 06 (it takes its inputs as plain arguments); its test includes
`renderer/post/post_chain_rules.h` to run the rule through `fillPostChainBlocks`.

File `src/renderer/post/motion_blur_rules.h`: C++ only, header-only, portable (no Metal or Apple header), everything `inline`
or `constexpr` in `namespace phosphor`. Includes `renderer/post/motion_blur_math.h` (ticket 32),
`renderer/post/post_settings.h` (ticket 04), `renderer/f17_names.h` (ticket 03a), `rendergraph/render_graph.h`, `<cmath>`,
`<string>`, `<string_view>`, `<utility>`. It types no pass-name string: names come from
`f17::pass::kBlurVector`, `kBlurTileMax`, `kBlurNeighbourMax`, `kMotionBlur` and `kDebugView` ("Post debug view", one name
shared by the stages: a run has at most one view). Pattern: the first anchor.

**The zeroing rule.**
```
struct MotionBlurFrameState {
    bool  historyValid = false; // the reconstruction history of the view is valid this frame (HistoryRegistry::Decision::reset is false)
    bool  cameraCut    = false; // the engine detected or scripted a camera cut for this frame
    bool  firstFrame   = false; // no frame of this view was rendered before this one
    float frameTime    = 0.0f;  // seconds of scene time between the previous frame and this one
};
constexpr bool motionBlurVectorZeroed(const MotionBlurFrameState &s) {
    return !s.historyValid || s.cameraCut || s.firstFrame || !(s.frameTime > 0.0f);
}
constexpr MotionBlurFrameState motionBlurStateFromHistory(bool reset, bool cameraCut, bool firstFrame, float frameTime) {
    return {!reset, cameraCut, firstFrame, frameTime};   // reset = HistoryRegistry::Decision::reset of the frame
}
struct MotionBlurGateWords { bool historyValid; float deltaTime; };
constexpr MotionBlurGateWords motionBlurGateWords(const MotionBlurFrameState &s) {
    return {!motionBlurVectorZeroed(s), s.frameTime > 0.0f ? s.frameTime : 0.0f};
}
```
`!(frameTime > 0)` is true for 0, for a negative value and for NaN. `motionBlurGateWords` gives the two values that
`PostFrameFacts::historyValid` and `PostFrameFacts::deltaTime` (ticket 06) must hold for the frame: `fillPostChainBlocks`
copies them into `GPUPostChainParams::historyValid` and `deltaTime`, and the kernel of ticket 34 multiplies every blur vector
by `motionBlurGate(chain.historyValid, chain.deltaTime, corrupt)` (ticket 32), which is 0 exactly when the rule says zeroed
(the control `blur-stale` forces 1). In the engine a first frame and a camera cut already clear the history (third anchor:
`HistoryRegistry::begin` returns `reset = true` for a fresh view and when `cameraCut` is true; `PostProcessor::prepareFrame`
in `src/platform/metal/post_processor.cpp` stores `temporal_.historyValid = !reset_` and `temporal_.deltaTime = dt`), so
facts built with `historyValid = !reset` and `deltaTime` = the scene-time step satisfy the rule; the registry test below
proves that coupling. Ticket 07b builds the facts (its draft: `pf.facts.deltaTime = temporal.deltaTime;
pf.facts.historyValid = temporal.historyValid != 0;`); this header does not depend on how, and gates MBL-5 and MBL-6 of
ticket 38 measure the result on the device.

**The view mode and the frame block.**
```
constexpr u32 motionBlurViewMode(PostDebugView debugView);
inline GPUMotionBlurFrame motionBlurFrameBlock(std::string_view corrupt, u32 view, bool temporalBound);
```
- `motionBlurViewMode`: `PostDebugView::BlurVector` → `MOTION_BLUR_VIEW_VECTOR`; `PostDebugView::BlurTiles` →
  `MOTION_BLUR_VIEW_TILES`; every other value (the views of other stages included) → `MOTION_BLUR_VIEW_NONE`. The argument
  is the effective view of the run (`PostStageIO::debugView`).
- `motionBlurFrameBlock(corrupt, view, temporalBound)` = `{motionBlurCorruptionId(corrupt), view, temporalBound ? 1u : 0u,
  0u}`: the whole content of the block (rule R2: this header fills it; ticket 34 only uploads the result).
  `temporalBound` is `PostFrameBlocks::temporalParams != 0` (rule R1: without the frame's `GPUTemporalParams` the stage
  treats the history as invalid; the word reaches `motionBlurGate` in the kernel of ticket 34).

**The plan.**
```
struct MotionBlurPlan {
    bool present = false;
    bool debugView = false;   // the pass Post debug view is added
    u32  view = 0;            // MOTION_BLUR_VIEW_*
    u32  outputWidth = 0, outputHeight = 0, renderWidth = 0, renderHeight = 0;
    u32  tileSize = 0, tilesX = 0, tilesY = 0;
};
inline u32 motionBlurTileSize(float maxRadiusPx);
inline MotionBlurPlan motionBlurPlan(const MotionBlurSettings &settings, bool pipelinesFinal, u32 outputWidth, u32 outputHeight,
                                     u32 renderWidth, u32 renderHeight, u32 view);
constexpr u64 motionBlurTransientBytes(const MotionBlurPlan &plan);
```
- `motionBlurTileSize(r)` = `min(max(u32(std::ceil(r)), 1u), MOTION_BLUR_MAX_TILE)`: the tile side in output pixels equals the
  maximum half-spread `R` (D09 as amended 2026-12-17; `ceil` keeps the side at least `R` for a fractional radius). Values computed by `python3 -c "import math; print([min(max(math.ceil(r),1),64) for r in (32,6.5,64,1,0.25,100,20.5)])"`
  → `[32, 7, 64, 1, 1, 64, 21]`. For every radius the option table allows (1 to 64) it equals the `tileSize` that
  `fillPostChainBlocks` of ticket 06 writes into `GPUMotionBlurParams` (`u32(std::ceil(maxRadiusPx))`, in output pixels: rule
  R2 makes ticket 04 state that unit); the test compares the two, so the texture sizes of the plan and the tile side the
  kernels read cannot diverge.
- `motionBlurPlan`: `present` = `settings.enabled && pipelinesFinal` and all four sizes above 0; when present, the sizes are
  copied, `tileSize = motionBlurTileSize(settings.maxRadiusPx)`, `tilesX = motionBlurTileCount(outputWidth, tileSize)`,
  `tilesY = motionBlurTileCount(outputHeight, tileSize)`, `view` is copied, `debugView = view != MOTION_BLUR_VIEW_NONE`;
  when absent every field stays 0 or false.
  `pipelinesFinal` is the rule of the first anchor's caller: a pass whose pipeline is not final could record nothing, and
  such a pass must not be in the graph.
- `motionBlurTransientBytes` = `8 * outputWidth * outputHeight * (2 + debugView) + 16 * tilesX * tilesY` in `u64`
  (RGBA16Float, 8 bytes per texel: the vector texture and the stage output at output size, the view texture when present,
  two textures at tile size); 0 when absent. Computed by
  `python3 -c "W,H=1920,1080;T=16*((W+31)//32)*((H+31)//32);print(T, 16*W*H+T, 24*W*H+T, 16*3840*2160+16*120*68)"` →
  `32640 33210240 49799040 132840960` (tile term; no view; with a view; no view at 3840 × 2160).

**The passes.**
```
struct MotionBlurInputs    { rg::TextureRef color, depth, motion; };
struct MotionBlurGraph     { rg::TextureRef vector, tileMax, neighbourMax, output, view; };
struct MotionBlurCallbacks { rg::ExecuteFn vector, tileMax, neighbourMax, gather, view; };
inline MotionBlurGraph addMotionBlurPasses(rg::RenderGraph &graph, const MotionBlurPlan &plan, const MotionBlurInputs &in,
                                           MotionBlurCallbacks callbacks);
```
`in.color`: the stage input (RGBA16Float, output size, pre-exposed). `in.depth`: the depth (reverse-Z; Depth32Float from the
scene or R32Float from the fixture stage; its valid region is the render size at the top-left, the texture may be larger).
`in.motion`: `Motion pixels` (RG16Float, the same valid region). These are the fields `color`, `depth`, `motion` of
`PostStageIO` (ticket 07). When `!plan.present` the function adds nothing and returns five invalid refs. Otherwise it adds
the passes of this table whose condition holds, in this order, each `rg::PassType::Compute`, every access with
`rg::StageDispatch`, reads with `rg::Usage::ShaderRead`, the one write with `rg::Usage::ShaderWrite` on a texture the pass
creates with `b.createTexture(name, {rg::Format::RGBA16Float, width, height})`:

| pass name constant | added when | reads, in this order | creates and writes (texture name = pass name) | size | `setProfileShaders` |
|---|---|---|---|---|---|
| `kBlurVector` | always | `in.motion`, `in.depth` | `Post blur vector`: (vector x, vector y, depth, 1) | output | `post_blur_vector` |
| `kBlurTileMax` | always | `vector` | `Post blur tile max`: (vector x, vector y, 0, 1) | tilesX × tilesY | `post_blur_tile_max` |
| `kBlurNeighbourMax` | always | `tileMax` | `Post blur neighbour max`: (vector x, vector y, 0, 1) | tilesX × tilesY | `post_blur_neighbour_max` |
| `kMotionBlur` | always | `in.color`, `vector`, `neighbourMax` | `Post motion blur`: the stage output | output | `post_motion_blur` |
| `kDebugView` | `plan.debugView` | `vector`, `tileMax`, `neighbourMax` | `Post debug view`: `motionBlurViewValue(plan.view, …)` of ticket 32 per output pixel | output | `post_blur_debug_view` |

Returned refs: `vector`, `tileMax`, `neighbourMax` and `output` (the texture of `Post motion blur`) are valid whenever the
plan is present; `view` is valid when `plan.debugView`. The stage output is the blurred image under every view. So the pass
count is 4 without a view and 5 with one.

No pass sets a side effect: the stage output is consumed by the chain and the view texture by the capture (ticket 07b reads
`PostStage::captureSource`) and, under `--debug-post-view`, by the chain for the screen. The vector texture is RGBA16Float although two channels
carry the vector: the depth stored next to the vector gives the gather one fetch per sample for both. The tile textures are
smaller than the output and are never capture sources; the vector texture is not one either (rule R3: the source of signals
26 and 27 is the view texture).

Stub values (step 1 creates every declaration above with a stub body, so that every later red run builds):
`motionBlurVectorZeroed` returns `false`; `motionBlurStateFromHistory` returns `{true, false, false, 1.0f}` whatever its
arguments; `motionBlurGateWords` returns `{true, -1.0f}`; `motionBlurViewMode` returns `99u`;
`motionBlurFrameBlock` returns `{99u, 99u, 99u, 99u}`; `motionBlurTileSize` returns `0u`; `motionBlurPlan` returns a
default `MotionBlurPlan`; `motionBlurTransientBytes` returns `1`; `addMotionBlurPasses` adds nothing and returns five
invalid refs.

## Steps
### Step 1 — Stub header and the rule cases (red by value)
- **Do:** Create `src/renderer/post/motion_blur_rules.h` with every type and function of Contracts and the stub bodies of
  "Stub values". Write `tests/f17/33.cmake` with the line `f17_add_doctest(33 test_motion_blur_rules.cpp)` (helper of ticket
  02; ctest `f17_33_doctest`) and `tests/f17/test_motion_blur_rules.cpp` with the first six cases of the JSON block. The
  four condition cases each check one
  state that differs from the unzeroed state `{true, false, false, 1.0f / 60.0f}` in exactly one field and expect `true`, and
  check that the unzeroed state returns `false`; the frame-time case also checks `-1.0f` and
  `std::numeric_limits<float>::quiet_NaN()`. The registry case uses a real `HistoryRegistry` (include
  `renderer/history_registry.h`) with `Extent{1280, 720, 1280, 720}` and scene 1:
  every state is built by `motionBlurStateFromHistory(decision.reset, cut, first, 1.0f / 60.0f)`, never by a negation
  typed in the test;
  (a) `begin(0, extent, 1)` on a fresh registry → `reset` is true → the state with `first = true` is zeroed;
  (b) after `write(0, 1, matrix)` with any 16 floats, `begin(0, extent, 1)` → `reset` is false → the state with
  `cut = false`, `first = false` has `historyValid == true` and is NOT zeroed; (c) then `begin(0, extent, 1, true)` →
  `reset` is true → the state with `cut = true` is zeroed and so is the state with `cut = false`, `first = false` (the
  registry alone carries the cut). The chain case checks
  `motionBlurGateWords({true, false, false, 0.25f})` field by field (`true, 0.25f`), that frame time `-1.0f` gives
  `deltaTime == 0.0f`, and, for the unzeroed state and each of the four zeroed states: with `w = motionBlurGateWords(state)`,
  `PostFrameFacts facts` holding `historyValid = w.historyValid` and `deltaTime = w.deltaTime` (the other fields at their
  defaults), a default `PostChainRequest` with `settings.motionBlur.enabled = true` and the extent `{1280, 720, 1280, 720}`,
  `blocks = fillPostChainBlocks(request, extent, facts)`: `motionBlurGate(blocks.chain.historyValid, blocks.chain.deltaTime,
  MOTION_BLUR_CORRUPT_NONE)` is 1 for the unzeroed state and 0 for the four others, and is 1 for all five with
  `MOTION_BLUR_CORRUPT_STALE`.
- **Red:** `{TESTS} -tc="F17 33:*"` builds and reports `test cases: 6 | 0 passed | 6 failed` (the stub rule returns `false`
  for every zeroed state and the stub words hold `deltaTime == -1`).
- **Green:** after step 2, `{TESTS} -tc="F17 33:*"` reports `test cases: 6 | 6 passed`.
- **Stop if:** `post_chain_rules.h` has no `fillPostChainBlocks(const PostChainRequest &, const PostChainExtent &, const
  PostFrameFacts &)` whose result has a member `chain`, or `PostFrameFacts` has no members `historyValid` and `deltaTime`
  (ticket 06 changed); `tests/CMakeLists.txt` has no `f17_add_doctest` (ticket 02 is not in the base).

### Step 2 — The rule
- **Do:** Replace the stub bodies of `motionBlurVectorZeroed`, `motionBlurStateFromHistory` and `motionBlurGateWords` by
  the code of Contracts.
- **Green:** `{TESTS} -tc="F17 33:*"` → `test cases: 6 | 6 passed`.
- **Stop if:** case (b) of the registry test reports `reset == true` (the registry semantics differ from the anchor's file as
  read on 2026-12-13: report, do not adapt the rule).

### Step 3 — The view mode, the frame block and the plan
- **Do:** Add the cases `plan sizes and tile size`, `absent when off or not final` (plan part), `transient bytes` and `view
  mode and frame block`, run the red, then replace the stubs of `motionBlurViewMode`, `motionBlurFrameBlock`,
  `motionBlurTileSize`, `motionBlurPlan` and `motionBlurTransientBytes`. Checks: `motionBlurTileSize` on the seven values
  above, and for the radii 32, 20.5 and 6.5 equality with
  `fillPostChainBlocks(...).motionBlur.tileSize` of a request with that `maxRadiusPx`; enabled settings with radius 32, final pipelines,
  output 1920×1080, render 960×540, view `MOTION_BLUR_VIEW_NONE` → present, no debug view, tile 32, tiles 60 × 34;
  output 1280×720 → 40 × 23
  (`python3 -c "print((1920+31)//32, (1080+31)//32, (1280+31)//32, (720+31)//32)"` → `60 34 40 23`); radius 6.5 at 1280×720 →
  tile 7, tiles 183 × 103 (`python3 -c "print((1280+6)//7, (720+6)//7)"` → `183 103`). The absent case first checks that
  the enabled, final 1920×1080 plan is `present`, then: `enabled == false` → every field 0 or false;
  `pipelinesFinal == false` → every field 0 or false; a zero width → every field 0 or false. Bytes at 1920×1080: 33210240
  with view `_NONE`, 49799040 with `_VECTOR`; 132840960 at 3840×2160 with `_NONE`; 0 when absent. View mode: `None` →
  `_NONE`; `BlurVector` → `_VECTOR`; `BlurTiles` → `_TILES`; `Coc` → `_NONE`; `BloomLevel` → `_NONE`. Plan flag: view
  `_TILES` → `debugView`; view `_NONE` → `!debugView`.
  Frame block: `motionBlurFrameBlock("blur-depth", MOTION_BLUR_VIEW_TILES, true)` has `corrupt == 4`, `view == 2`,
  `temporalValid == 1`, `pad0 == 0`; `motionBlurFrameBlock("", MOTION_BLUR_VIEW_NONE, false)` is all zero;
  `motionBlurFrameBlock("identity-offset", 0, true).corrupt == 0`; and with `b = motionBlurFrameBlock("", 0, false)`,
  `motionBlurGate(1u & b.temporalValid, 1.0f / 60.0f, b.corrupt) == 0.0f` while the block with `true` gives 1.
- **Red:** before the functions are replaced, `{TESTS} -tc="F17 33:*"` builds and reports
  `test cases: 10 | 6 passed | 4 failed`.
- **Green:** `{TESTS} -tc="F17 33:*"` → `test cases: 10 | 10 passed`.
- **Stop if:** `MotionBlurSettings` has no members `enabled` and `maxRadiusPx` (ticket 04 changed); the tile size of
  `fillPostChainBlocks` differs from `motionBlurTileSize` for one of the three radii (report both values; ticket 06 owns the
  block); `f17_names.h` has no `PostDebugView::BlurVector` or `BlurTiles`.

### Step 4 — The passes
- **Do:** Add the graph part of `absent when off or not final` and the cases `four passes with exact accesses` and `debug
  view pass is added only on request`, run the red, then replace the stub of `addMotionBlurPasses`. The tests build a graph
  in the manner of the second anchor, with the import rule ticket 07 states for the graph tests of the stage tickets:
  the three inputs are imported textures whose contents are defined,
  `graph.importTexture("color", {RGBA16Float, 1920, 1080}, rg::ImportContentsDefined)`, `"depth"` with
  `{Depth32Float, 960, 540}` and `"motion"` with `{RG16Float, 960, 540}`, the same flag (a read of version 0 of a texture
  imported without it is refused by `RenderGraph::addRead` with `… read before anything wrote it` and is not recorded;
  one raster pass could not create the three as attachments, their sizes differ); then
  `addMotionBlurPasses` with empty callbacks; then one compute pass that reads the returned `output` and sets a side effect.
  Every case checks `graph.errors().empty()` after the declaration, before any count.
  Checks with the 1920×1080 plan of step 3 and view `_NONE`: the graph gained exactly 4 passes; `passIndex` of the four
  names is increasing in the order of the table; each pass is `Compute`; reads and writes match the table in count, order,
  resource, usage and stages; the created textures have format `RGBA16Float` and the sizes 1920×1080, 60×34, 60×34,
  1920×1080; `output` is the texture of `Post motion blur`, `view` is invalid; `rg::compile(graph)` culls none of the
  four. Absent case: a present plan adds 4 passes (the discriminating check), an absent plan leaves the pass count
  unchanged and returns five invalid refs. Debug view case: view `_VECTOR` → 5 passes, the fifth named `Post debug view`,
  after `Post motion blur`, with the three reads of the table and one 1920×1080 RGBA16Float write, `view` valid and
  different from `output`; a second consumer pass that reads `view` and sets a side effect keeps it from being culled
  (`rg::compile` culls none of the five); view `_TILES` → the same 5 passes; view `_NONE` → no pass named `Post debug view`.
- **Red:** before the function is replaced, `{TESTS} -tc="F17 33:*"` builds and reports
  `test cases: 12 | 9 passed | 3 failed` (the stub adds no pass).
- **Green:** `{TESTS} -tc="F17 33:*"` → `test cases: 12 | 12 passed`; ctest `f17_33_doctest` passes.
- **Stop if:** `graph.errors()` is not empty after the declaration (name the error: an input was read before it was
  defined); `rg::compile` reports a lint error or culls a pass of the table that has a consumer; `f17_names.h` lacks one
  of the five pass constants (`kDebugView` included: report, do not type the string here).

## Done when
ctest `f17_33_doctest` passes (it runs `{TESTS} -tc="F17 33:*"` → `test cases: 12 | 12 passed`; writer, L1). Nothing in this
ticket runs on the device.

## Out of scope
The execution callbacks, the argument tables, the kernels and the per-frame upload of the block (ticket 34). The insertion of
the stage into the frame, the graph key, the effective view and its display on the screen (tickets 03a, 07 and 07b). The
refusals of signals 26 and 27 without `--motion-blur on` (ticket 03a, row 29). The threadgroup shape and a separable tile reduction
(spike S7 of ticket P09 measures their cost; ticket 34 records the outcome). Another tile side than `R`: decision D09 as
amended 2026-12-17 follows the sources and has none.

## Cold-read answer key
- Files touched: the three files of `owns`.
- First red test: `F17 33: vector is zeroed with invalid history`; the first red run builds and reports
  `test cases: 6 | 0 passed | 6 failed` (stubs). Later reds: 10 | 6 passed, 12 | 9 passed.
- Command that proves the ticket is written: `{TESTS} -tc="F17 33:*"` reporting 12 passed; ctest name `f17_33_doctest`.
- Pass counts: 4 without a view, 5 with the view `blur-vector` or `blur-tiles` (requested by `--debug-post-view` or by the
  capture signal 26 or 27).
- Who fills `GPUMotionBlurFrame`: `motionBlurFrameBlock` of this header (rule R2).
- Who calls the zeroing rule in the engine: nobody. It is the specification of the facts ticket 07b builds; the registry
  case ties it to `HistoryRegistry`, gates MBL-5 and MBL-6 measure it on the device.
- How the graph tests get their inputs: imported with `rg::ImportContentsDefined` (the rule of ticket 07).
- Stops: `fillPostChainBlocks` or `PostFrameFacts` with another shape; the helper `f17_add_doctest` missing; the registry
  returning `reset` after a write; settings with other members or a tile size that differs from the chain's; a missing
  debug-view enumerator or pass-name constant; a culled pass or a graph lint error.
