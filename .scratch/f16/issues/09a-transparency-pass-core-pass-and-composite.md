# 09a: Transparency pass core (part a): the pass, the blending-array clear and resolve, the composite
Roadmap: F16.1   Blocked by: 07 — the pass declares its explicit imageblock through `PassBuilder::setExplicitImageblock` and the cache checks the sample length; 08 — blended instances must have left the opaque list, or the identity below cannot hold; 03 — `--transparency`, `--oit-debug` and the `transparency` report object   Blocks: 09b, 10, 12, 13, 22
Status: ready — nothing written yet. Ticket 09 is split in two parts of about one agent-day each (09a here, 09b draws and OIT-1/OIT-2);
09b starts when 09a is green.

Objective: on the visibility path, a scene with a blended material gets the standalone raster pass "Transparency" (tile 32×16, explicit
`OitBlendingArray`, RGBA16F "Transparent accumulation" cleared to (0, 0, 0, 1), scene depth loaded read-only) whose tile kernel clears
the rows and whose resolve fragment writes (Σ premultiplied colour, Π transmittance), and the compute pass "Transparency composite"
that writes the next HDR version `incoming·T + C`; with no transparent draw yet the image is bit-identical to the scene without the
blended instances, and a scene without blended materials has neither pass.

Contracts touched:
- New module `src/platform/metal/transparency_passes.{h,cpp}` (`TransparencyPasses`), pattern of `AtmospherePasses`
  (`atmosphere_passes.h:32-35`: `prepareFrame`, `addToGraph(graph, hdr, depth) -> TextureRef`, `bindFrame`, `version()`), plus
  `present()`, `fillReport(TransparencyReport&)`. Source list `cmake/App.cmake:217` (next to `atmosphere_passes.cpp`); shaders are
  globbed (`cmake/App.cmake:53`): new `shaders/transparency.metal`.
- `src/app/engine.cpp`: construction after the atmosphere module (`:370-371`) when `visibility && options_.transparency`;
  `prepareFrame` next to `:1829` with `store.blendCount()` (ticket 06), render and backing sizes (`:1608-1609`); declaration after the
  atmosphere line (`:2420`) and before the MetalFX denoised block (`:2424`): `if (transparency_ && transparency_->present())
  visibility_->replaceColor(transparency_->addToGraph(frameGraph_, visibility_->color(), visibility_->depth()));`
  (`VisibilityRenderer::replaceColor/color/depth`, `visibility_renderer.h:103-110`); `bindFrame` next to `:1945`; the graph key gains
  `transparency_->version()` (`engine.h:293-316`, built at `engine.cpp:1885-1905`) — static presence here, run-time flips are ticket 22.
- Graph (spec "Graph passes and barriers"; rules of `barrier_plan.h:9-85`):
  - "Transparency", `PassType::Raster`, `setTileSize(32, 16)`, `setStandalone()` (`render_graph.cpp:129-147`),
    `setExplicitImageblock(sizeof OitBlendingArray = 48)` (ticket 07; group sample length 48 + 8 = 56): `createTexture("Transparent
    accumulation", {RGBA16Float, depth width, depth height})` with the depth's size read from `graph.resources().at(depth.resource).texture`
    (pattern `reflection_passes.cpp:362`), `writeColor(acc, 0, Clear, {0,0,0,1})`, `readDepth(depth)` (`render_graph.cpp:125-127`,
    `Usage::DepthRead`). Producer of the depth is a raster pass (attachment load, no barrier needed); nothing is produced at Fragment or
    Tile for a consumer inside the encoder. The read-only depth is **stored** because later passes read it (`tbdr_passes.cpp:255-273`:
    post histogram, MetalFX) — see finding 1.
  - "Transparency composite", `PassType::Compute`: `b.read(acc, ShaderRead, StageDispatch)`, `hdr = b.write(hdr, ShaderWrite,
    StageDispatch)` — the next version of the **same** HDR resource, read-modify-write in place: size and format are the incoming ones
    by construction (RGBA32Float on the lit path, RGBA16Float otherwise, `visibility_renderer.cpp:31-38`; render or backing size,
    code map 2 surprise 6). Consumer Dispatch of a Fragment-produced attachment: legal queue barrier (F2.3).
  - Order: after "Near-volume physical fog composition" / clouds / sky (whichever is last, `atmosphere_passes.cpp:374-424`), before
    "Denoised roughness channel" and post (`post_processor.cpp:506` reads `scene.color()`).
- `shaders/transparency.metal` (new; includes `renderer/oit_layout.h` of ticket 02):
  - `kernel void transparency_clear_rows(imageblock<OitBlendingArray, imageblock_layout_explicit> ib, ushort2 tid
    [[thread_position_in_threadgroup]])`: every row `c = half4(0, 0, 0, 1)`, `z = 0` (empty row = identity of the composite, decision 02
    "0 = empty"). Encoded first: `setRenderPipelineState`, `setArgumentTable(t, RenderStageTile)`, `dispatchThreadsPerTile(32, 16, 1)`
    (pattern `visibility_renderer.cpp:487-491`).
  - `transparency_fullscreen_vs` (3-vertex triangle) + `fragment half4 transparency_resolve_fs(OitBlendingArray ib [[imageblock_data]],
    constant GPUTransparencyParams& p)`: front-to-back `C += T·c_j.rgb; T *= c_j.a` over the 4 rows (bounded loop), output `(C, T)`.
    `p.debugMode == 1` (`--oit-debug rows`): output `(n/4, n/4, n/4, 0)` with n = occupied rows. Encoded last, depth state Always /
    no write (an `MTL::DepthStencilState` created like `direct_lighting_passes.cpp:79`, set through `metal_state::setDepthStencil`), viewport and scissor = active region
    (`regionWidth/Height` of `GPUTransparencyParams`, ticket 02).
  - `kernel void transparency_composite(texture2d<float, access::read_write> hdr, texture2d<half, access::read> acc, …)`: grid = HDR
    size; `out = (T == 1 && all(C == 0)) ? in : in·T + C` written only where the select is false. The select (not an FMA) keeps -0.0 and
    every bit of uncovered pixels; `#pragma clang fp contract(off)` on the expression.
- Pipelines (all through `PipelineCache::request`, all with `c28:u=1` so that the targeted archive filter selects them, all final-only):
  `{transparency_clear_rows}` kind `Tile`, `output(0, RGBA16Float)`, `imageblockSampleLength 56`; `{transparency_fullscreen_vs,
  transparency_resolve_fs}` kind `Render`, `output(0, RGBA16Float)`, `imageblockSampleLength 56`; `{transparency_composite}` kind
  `Compute` (two variants are not needed: the HDR format is a `read_write` texture of `float`). Targeted archive update: 3 descriptors.
- Parameters: `GPUTransparencyParams` (ticket 02, 144 B) uploaded per frame through `context.frameUploads()`: `width/height` (accumulation),
  `regionWidth/Height`, `debugMode`, `rows = 4`. No new GPU struct.
- Report (ticket 03 keys): `transparency.requested/effective/reason`, `pass_present`, `rows`, `tile_width`, `tile_height`.

F16 path matrix:
- meshlet: `oit-planes-4`, `oit-quads` identity gate below. indexed overflow: N/A until 13 (the pass draws nothing in either path here).
- forced Apple9: `oit-planes-4` identity with `--force-family apple9 --pipeline-sync` (effective capabilities only; Apple9 tile memory
  is `EXTERNAL_VALIDATION_PENDING`).
- `--rt on/off`: identity at `--rt off` and `--rt on` (no RT consumer).
- reconstruction: native = gate; MetalFX temporal (unlit path, RGBA16F HDR): identity capture with `--upscaler temporal` on
  `oit-planes-4` and no `--lighting*` flag (the composite is before post); MetalFX denoised: the composite sits before the denoised
  block — identity with `--lighting-denoise metalfx` on `oit-planes-4` (the overlay route is ticket 21).
- fog/atmosphere/clouds: identity with `--atmosphere on --fog on --clouds on` (render-size HDR: the composite runs at the incoming size).
- mirrored instances: N/A (no draws). runtime activation: N/A (22). partial render: N/A (12, no geometry).
- async-compute and graph-transients: identity with each flag (the accumulation target is a transient).
- scenes without the feature: `oit-backdrop`, the 8 `visual_check` benches, Sponza D2: no "Transparency" in `--dump-graph`,
  `report.transparency.pass_present == false`, 0 px.

Fixtures: ticket 04's rigs `oit-planes-4`, `oit-quads`, `oit-backdrop` and their `/bg=1` twins, capture command of ticket 04 (1280×720,
8 frames, frame 7, seed 1, `--pipeline-sync`); cost: `oit-planes-4` at `--resolution 1920x1080 --frames 256 --warmup 128
--gpu-timing-serial --no-vsync`.

Reference: the engine's own `/bg=1` capture (no blended instance at all) — the composite must be the identity where no row exists.

Gates (no decision-12 id applies: OIT-1/OIT-2 are 09b's):
- [ ] `oit-planes-4` and `oit-quads` captures == their `/bg=1` captures, 0 ULP (`cmp` of the PFM), plain and with each matrix column above
      — negative control `--oit-debug rows`: the same capture must differ on every pixel of the active region (rows 0 → C 0, T 0 → black).
- [ ] Featureless scenes: pass absent, 0 px, pipeline descriptors byte-identical — negative control: `oit-planes-4` has the two passes in
      `--dump-graph` and `pass_present: true`.
- [ ] API + shader validation (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`) on `oit-planes-4`: 0 messages, `fallbackDraws == 0`,
      `GPU allocations 0` in measured frames (O7).
Ticket acceptance:
- [ ] The cache logs no sample-length refusal (ticket 07): declared 56 == `imageblockSampleLength()` of the tile and resolve pipelines.
- [ ] Cost of "Transparency" + "Transparency composite" with no draw at 1920×1080 measured and recorded in `docs/perf-log.md`, compared
      with the decision-13 row "present, negligible coverage" (<= 0.40 ms, <= 20 MiB; its fixture `tiny-quad` belongs to 22).

Feasibility: F16-S3 measured clear + resolve of 4 rows at 1080p, 32×16, RGBA16F: 0.045 ms (`pass_ms.F1K4_32x16.RGBA16F.b2f.P0`); the
in-place composite reads 8 B/pixel of accumulation and touches only covered pixels (≈ 16.6 MB at 1080p); the depth store adds 8.3 MB.
Identity: 0 ULP within the fast resolve module (the rigs' pass inputs are unchanged; the composite is a select); scenes without blended
materials: 0 px on `visual_check`, F13/F14 corpus and `f15_check` states unchanged, Sponza D2 inside the band, descriptors byte-identical.
Determinism: bit-reproducible (no draw, integer-free arithmetic on constants).
Cost: estimate 0.10–0.20 ms at 1080p (0.045 measured + composite + stores); memory 16.6 MiB accumulation (transient) at 1080p backing,
0 persistent. No struct growth. D2 band A/B/A once (`engine.cpp` and the graph key change): median of three GPU p95 deltas <= 0.10 ms.
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min); `python3 -I
tools/f16_check.py --run --expect red --out build/f16-check/t09a --only oit-planes-4 --only oit-planes-4/bg=1 --only oit-quads --only
oit-quads/bg=1 --only oit-backdrop` (≈1 min GPU; the runner holds `/tmp/phosphor-gpu-verification.lock` and passes `--pipeline-sync`),
then `--extra=…` reruns for each matrix column (≈6 min); validation run with `--validate` (≈3 min); harvest + targeted archive update
(`--harvest-pipelines`, `tools/filter_pipeline_harvest.py RAW --constant 28 --skip-present shaders/pipelines.mtl4-json`,
`tools/merge_pipeline_harvests.py`, `jq -S`), `tools/archive_check.sh build/release build/reference-f16-base`, `tools/hitch_check.sh
build/release` via `python3 tools/gpu_lock.py` (≈10 min); `visual_check` ×3 (≈9 min); `python3 -I tools/f16_band.py run --out
build/f16-band/t09a --arm base=build/f16-base/phosphor --arm new=build/release/phosphor` (≈12 min, quiet, AC); battery pause between
blocks (`tools/battery_pause.py --rest 120 --low 40 --high 60`).
Timebox and fallback: one day. If the graph refuses the in-place read-modify-write of the HDR, or `access::read_write` on the
RGBA32Float HDR (no precedent in `shaders/`: `rg access::read_write shaders` finds nothing) fails validation, the composite writes a new texture
"Transparency composed HDR" with the incoming descriptor (pattern `reflection_passes.cpp:476-479`), declared cost +0.15 ms at 1080p.
Out of this ticket: transparent draws, row insertion, OIT-1/OIT-2 (09b); overflow mark and counters (10); reactive mask (20); runtime
activation and deferred draws (22); lighting (14); fog (17).

## Findings recorded while writing

1. **Minor — spec says the depth attachment is "loaded, no store".** The graph stores a read-only depth whenever a later pass reads it
   (`tbdr_passes.cpp:255-273`, tests `tests/test_tbdr_passes.cpp:336,369`), and post and MetalFX read the depth after the pass. Not
   storing would need a new rule, and Apple documents nothing about a `dontCare`-stored, unmodified depth (research
   `apple-tile-memory.md` §5.2). Keep the store (≈ 8.3 MB at 1080p) and correct the spec.
2. Spec: the composite "writes the next HDR version" — the in-place version (same resource, next version) satisfies it and avoids
   rewriting every pixel; the identity is then structural.
3. `--debug-split-encoding` is at `src/app/engine.cpp:2476` (decision 11 and the brief say `:2475`, the comment line above).
