# F17 — code map of the frame from "lighting done" to the drawable

## Integration on 2026-12-30

The map below describes the original F16 tree. Use the ticket anchors on the integrated tree before preparing a new
brief. Recheck old snippets, reviews and device evidence against the current caller. No gate or acceptance state was
promoted during integration.

- The CLI lives in `src/options`. `launchOptionsHelp()` renders the option table. F17 validates requests and resolves
  capture names. The engine hook is still tracked by 07b. `CaptureSet` owns the readback and `Engine::captureSource`
  selects the scene signal. The optional report object belongs to schema 14.
- D17 row (b) uses the production custom Float32 denoiser with native reconstruction after RF 53. Keep the historical
  MetalFX reports with their revisions. `f17_03c_parse_presets` checks all three rows against the actual parser.
- Benches consume `BenchStep` and return `BenchEvents`. The engine compares consecutive `CameraShot::index` values
  and owns scene teardown. Use `scene_builder.h` for matrix transforms and spawning.
- Ticket 20 now includes its CPU model and four rehearsals. The old radius run failed as recorded in the
  [wave log](wave1/execution-log.md). Applying the filter moment derived in ticket 20 changes only the DOF-1
  radius row. The independent device comparison remains open.
- Correctness runners use `gpu_lock.hold`. Children inherit a held lock. The F15 checker no longer takes a
  private lock option. Review updated ticket 90b before dispatching it.

## Historical map

Tree: `phase/f16` at 92fe164f (2026-12-02), before the F16 merge. Produced by a read-only sweep; the items marked ✔ were re-read
by the planner in the source, the others are still to verify line by line (ticket P01). Line numbers are informative only: a
ticket cites a location as an **anchor** (a literal string that occurs once in the file), listed at the end.

## 1. Scope

Post exists only on the mesh + visibility path. Any post option sets `out.visibility = true` (`src/core/launch_options.cpp`); the
atmosphere, fog, clouds and the denoised lighting options turn post on too. The forward path has no post: its pass writes the
drawable directly. F17 therefore lives on the visibility path only (declared limit, like F16).

## 2. Pass order today (✔ insertion and names)

`Engine::declareFrameGraph` (`src/app/engine.cpp`) adds, in this order:

1. material resolve, then the F13 lighting composite, then atmosphere / clouds / fog → the linear scene HDR (`visibility_->color()`);
2. the F16 block: `Opaque depth copy`, `Opaque colour pyramid`, particle passes, `Transparency`, `Transparency composite` (the
   composite writes the HDR in place; an optional `Reactive mask with transparents`);
3. optionally the MetalFX denoised reconstruction (its output is at output size);
4. `Linear pre-exposure HDR capture` (debug);
5. **`post_->addToGraph(...)`** — `PostProcessor::addToGraph` in `src/platform/metal/post_processor.cpp`:
   `Histogram clear` → `Luminance histogram` → `Exposure` (1×1 R16Float) → `Temporal reconstruction` (MetalFX temporal, or the
   `post_native` resample kernel; skipped when the denoised reconstruction already produced the image) → `Display tone map`
   (fullscreen triangle into the drawable, fragment `post_fs`);
6. debug passes, `ImGui overlay` (preserves the drawable, fused with the tone map pass), `EDR capture to SDR`, `Frame capture`.

Everything through the histogram runs at render resolution; the reconstruction output, the tone map, the UI and the capture run
at output resolution. Targets are allocated at `max(drawable, render)` and passes fill the top-left active region.

## 3. Existing post code (✔)

- `shaders/post.metal`: `exposure_clear`, `exposure_histogram`, `exposure_reduce` (auto exposure: log-luminance histogram,
  5–95 % percentiles, pixels with depth 0 excluded), `post_native` (resample), `postMap` (tone curves: 0 ACES fit, 1 AgX fit,
  2 extended Reinhard; EDR highlight roll-off into the headroom), `post_fs` (exposure multiply, optional contrast-adaptive
  5-tap sharpening, tone curve; contains the hot-reload probe), `post_capture_fs`, `post_curve_probe`.
- `src/renderer/post_layout.h`: `GPUPostParams`, 64 bytes, pinned by a static assert (✔).
- Two checks pin today's behaviour: `--debug-post-curves` compares the tone curves with a CPU double reference, and the
  hot-reload probe expects its hook inside `post_fs`. Any F17 change to `post_fs` must keep both green.
- Output: SDR = `BGRA8Unorm_sRGB` (the hardware encodes), EDR = `RGBA16Float` in extended linear sRGB up to the headroom.

## 4. Reconstruction (✔ the Float32 restriction)

- `--upscaler native` (default): `post_native` resamples; no temporal accumulation and no jitter.
- `--upscaler temporal`: MetalFX temporal scaler; inputs colour, depth, `Motion pixels`, reactive mask, exposure texture; the
  projection is jittered (Halton 2,3; 16 samples) only while the scaler is ready.
- The constructor of `PostProcessor` throws when the temporal scaler is requested together with Float32 physical lighting.
  Lit scenes use the native resample or the MetalFX denoised scaler.

## 5. Signals F17 consumes

| signal | format and convention | written by | gaps |
|---|---|---|---|
| scene HDR | RGBA16Float, or RGBA32Float with physical lighting; linear, scene-referred, not pre-exposed | resolve, lighting, atmosphere, transparency composite | values may exceed the half-float range in Float32 mode (to measure, D18) |
| reconstructed HDR | same format as its input, output size | reconstruction | — |
| depth | Depth32Float, reverse-Z, infinite far plane, near 0.05, render size | opaque geometry only | transparent surfaces and particles write none (✔) |
| `Motion pixels` | RG16Float, current → previous, input pixels, +Y down, no jitter, clamped to ±16384 (✔ `shaders/temporal_motion.h`) | resolve and its overflow fallback | sky pixels are written 0 (✔); transparent surfaces and particles write none; rigid object motion only (no skinning exists) |
| reactive mask | R8 | resolve; transparency composite raises it | — |
| exposure | 1×1 R16Float texture | `Exposure` pass | — |
| camera | `FrameConstants` (jittered view-projection, view, position, exposure, frame index), `GPUTemporalParams` (unjittered current and previous view-projection, render size, jitter, delta time, history valid) | engine | **no lens model**: field of view 60° is one constant; no aperture, focus, shutter, sensor (✔) |
| history reset | `historyValid` in `GPUTemporalParams`, `historyReset` in `GPUPostParams`; CPU camera-cut test (scripted cut, jump over 4 m, turn of about 25°) | engine, `HistoryRegistry` | — |

## 6. Tables and hot spots (the inputs of ticket 02 and of the contract tickets)

| location | what is shared | F17 rule |
|---|---|---|
| graph key (`src/app/engine.h`, initialised positionally in `src/app/engine.cpp`) (✔) | one member per feature in F16 | F17 adds exactly one member, by ticket 07b (with the insertion), for the whole chain |
| `src/renderer/f16_names.h` (`kPassNames`, size pinned by two tests) | pass names | F17 names live in a new `src/renderer/f17_names.h`, all written by ticket 03a |
| options (`src/core/launch_options.h/.cpp`, lane parsers in `launch_options_f16.cpp`) | option fields and parsing | one new `launch_options_f17.cpp`, all options written by ticket 03a |
| report (`src/diagnostics/bench_report.h/.cpp`; schema 13 pinned by five assertions in three test files and by the F16 gate `03-REPORT`, which ticket 94 keeps green) | schema number, `rendering` object | schema 14 and the `post` object, all fields written by ticket 03b |
| `PostProcessor` (`Options`, the fixed argument-table array, handles, `addToGraph`) | post parameters and passes | F17 passes are declared by the chain rules (ticket 06) and executed by `PostChain` (declared by ticket 07, implemented by ticket 07a); `PostProcessor` gets one hook |
| `shaders/post.metal` `post_fs` | the display fragment | edited only by the display-kernel integration ticket |
| capture signals (`src/core/capture_signals.h`, ids 13–20 used by F16) | ids and names | F17 ids reserved at once by ticket 03a |
| `tests/CMakeLists.txt` | test registration | per-ticket files in `tests/f17/*.cmake` (ticket 02), as `tests/f16/` |
| `shaders/pipelines.mtl4-json` | regenerated on the device; a unit test fails while it is stale | regenerated once per device smoke run (ticket 09b); red in between is declared in each ticket |
| shader file list | globbed by CMake | a new `.metal` file needs no build-file edit |

## 7. Things a writer would not guess

1. The pass name `Exposure` is taken. The synthetic graph scenarios already use `Bloom down N`, `DoF CoC`, `Motion blur`,
   `Film grain`, `Tonemap`. F17 pass names carry the prefix `Post ` and are unique against both.
2. `Display tone map` clears the drawable and the UI overlay is fused into the same render pass.
3. No compute pass writes the drawable today; whether one can is a spike question (S4).
4. The atmosphere output is render-sized while the visibility targets are backing-sized: always read sizes from the graph
   resource, never assume.
5. The auto-exposure histogram ignores sky pixels.
6. Frame time for post is per-view scene time and is 0 on settled reference frames.

## Anchors (resolve with `python3 -I tools/phase_plan.py lint --anchors`)

| file | literal string | what it locates |
|---|---|---|
| `src/app/engine.cpp` | `color = post_ ? post_->addToGraph(` | the one call that inserts the post chain |
| `src/app/engine.cpp` | `const GraphKey key{width,` | the positional initialisation of the graph key |
| `src/platform/metal/post_processor.cpp` | `"Temporal reconstruction"` | the reconstruction pass |
| `src/platform/metal/post_processor.cpp` | `"Display tone map"` | the display pass |
| `src/platform/metal/post_processor.cpp` | `PostProcessor::PostProcessor(MetalContext &c, PipelineCache &p, const Options &o)` | pipeline requests of the existing post |
| `shaders/post.metal` | `fragment half4 post_fs(` | the display fragment |
| `shaders/post.metal` | `static float3 postMap(` | the tone curves |
| `shaders/post.metal` | `kernel void post_native(` | the native resample |
| `shaders/temporal_motion.h` | `static float2 temporalMotion(` | the motion convention |
| `src/renderer/post_layout.h` | `PHOSPHOR_STATIC_ASSERT(sizeof(GPUPostParams) == 64, "post parameters");` | the pinned post parameter block |
| `src/renderer/cull_math.h` | `#define PHOSPHOR_CULL_FN static __attribute__((unused))` | the pattern of a header compiled as C++ and as MSL |
| `tests/CMakeLists.txt` | `file(GLOB F16_TEST_REGISTRATIONS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/f16/*.cmake)` | the per-ticket test registration pattern |
