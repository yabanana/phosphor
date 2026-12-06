# 09a: Transparency pass core (part a): the pass, the blending-array clear and resolve, the composite
Roadmap: F16.1   Blocked by: 07 — the pass declares its explicit imageblock through `PassBuilder::setExplicitImageblock` and the cache checks the sample length; 08 — blended instances must have left the opaque list, or the identity below cannot hold; 03 — `--transparency`, `--oit-debug` and the `transparency` report object (`pass_present`, `deferred_frames_total`); 04 — the rigs and the runner; 02 — `OitBlendingArray` / `oit_layout.h`, `GPUTransparencyParams`, `TRANSPARENCY_FRAGMENT` and the argument tables of `src/renderer/transparency_bindings.h` (already reached through 07 and 08); 06 — `SceneStore::blendedInstanceCount()` (presence) and `blendMaterialCount()` / `heldBlendMaterialCount()` (request rule) (already reached through 08); 01a — lock, band tool, `tools/f16_exact.sh`; 01b — base references   Blocks: 09b, 12, 13b, 20a, 20b, 22, 24, 33b, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device (wave 8, 2026-11-25: 3cbc05bb; residues W5-R2, W8-R6, W8-R7, W8-R8): doctests, MSL syntax and CPU gates green on the merged tree; read-only review found no defect; no box is ticked — every device gate of the brief's item 10 waits for the final battery. STAGED with 08: the pass exists only with `--debug-meshlets > 0` until 09b. Planning status before writing: ready (round 3 corrected) — nothing written yet. Ticket 09 is split in two parts of about one agent-day each (09a here, 09b draws
and OIT-1 / OIT-2); 09b starts when 09a is green. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): 18.09a.a2-a3 / a5-a6 / a8-a9 / a17-a18 / a20-a21 / a23-a24 PASS (marker tree: `oit-planes-4` and `oit-quads` equal their `/bg=1` twins plain and with the apple9, `--rt on`, atmosphere, async-compute and graph-transients columns) and a26 (`--oit-debug rows` control differs); 18.09a.b4 `pass_present` false on the pre-09b build; 18.09a.d1 / d2 `deferred_frames_total 0` (FAIL -> PASS in attempt 6, held-twin fix c064b50a); 22.09a.c `--validate` PASS; 18.09b.a1 sample length 56 / 56; 24 of 24 attempt-6 18.09a steps PASS; PARTIAL: the temporal and MetalFX-denoiser matrix columns are not runnable on this device (09a.a10-a15), the `requestAll(false)` readiness control (26.09a.d3) was not run (pin only) and the no-draw cost is not measured separately

Objective: on the visibility path, a scene with a referenced blended instance gets the standalone raster pass "Transparency" (tile 32×16,
explicit `OitBlendingArray`, RGBA16F "Transparent accumulation" cleared to (0, 0, 0, 1), scene depth loaded read-only and stored) whose
tile kernel clears the rows and whose resolve fragment writes (Σ premultiplied colour, Π transmittance), and the compute pass "Transparency
composite" that writes the next HDR version `max(incoming·T + C, 0)`; with no transparent draw yet the image is bit-identical to the scene
without the blended instances, and a scene without blended instances has neither pass.

Contracts touched:
- New module `src/platform/metal/transparency_passes.{h,cpp}` (`TransparencyPasses`), pattern of `AtmospherePasses`
  (`atmosphere_passes.h:32-35`: `prepareFrame`, `addToGraph(graph, hdr, depth) -> TextureRef`, `bindFrame`, `version()`), plus
  `requestAll(bool loading)`, `passReady()`, `present()`, `fillReport(TransparencyReport&)`. Source list `cmake/App.cmake:217` (next to `atmosphere_passes.cpp`); shaders
  are globbed (`cmake/App.cmake:53`): new `shaders/transparency.metal`.
- **Requests, readiness and presence (directives R7, R20; OIT reviews B1, m10).** Construction does not request anything.
  **Construction allocates no GPU buffer or texture** (OIT review m11, 22's Allocation rule "at declaration or first activation"): the
  module's persistent buffers (ticket 10's counters and readbacks) are created by the first `requestAll` call, i.e. at scene load for a
  declared scene (outside measured frames) or at the first held / declared blended material; per-frame data go through
  `context.frameUploads()` and the accumulation target is a graph transient, so a featureless visibility run allocates nothing for
  transparency. `requestAll(bool loading)` requests the module's request list: this ticket's three pipelines below, plus the fragment pipelines that
  09b, 13b and 14a register in the list in their own tickets. The engine calls it (wiring and timing are ticket 22's): at scene load with
  `loading = true` when transparency is effective and the scene declares a blended material (`SceneStore::blendMaterialCount() > 0` after
  `build()`: prewarm, final before the first frame, decision 11 / R7 "declared scenes never defer"), and with `loading = false` on the
  first later frame with DECLARED or HELD blended materials (06's `blendMaterialCount() + heldBlendMaterialCount() > 0`; planner decision
  2: never on applied instances, which cannot exist before the gate opens). A featureless scene therefore requests nothing: `pipelines.requests` equals main's (22's absence check).
  `passReady()` = the clear, resolve and composite handles are all `PipelineCache::isFinal` (precedent
  `src/platform/metal/visibility_renderer.cpp:220`). `present()` = `options.transparency` effective AND `blendedInstanceCount() > 0` (06:
  applied bits only) AND `passReady()`. When content exists but `passReady()` is false, the passes are absent this frame (no pass ever
  binds a non-final pipeline, `feature_pipelines.h:50`; no empty encoder: the clear and the resolve always record) and
  `transparency.deferred_frames_total` counts the frame. A transparent draw whose own pipeline is not final is skipped and counted
  (`transparency.deferred_draws`, 22): with 06's gate, which 22 opens only when its `transparencyReady()` (`passReady()` AND every
  fragment pipeline of the request list AND 08's / 13a's / 18a's / 18b's readiness) holds, this happens only after a run-time feature
  change of an already applied material.
- `src/app/engine.cpp`: construction after the atmosphere module (`:370-371`) when `visibility && options_.transparency`; `prepareFrame`
  next to `:1829` with `store.blendedInstanceCount()` (ticket 06; presence = referenced instances), render and backing sizes
  (`:1608-1609`); declaration after the atmosphere line (`:2420`) and before the MetalFX denoised block (`:2424`): `if (transparency_ &&
  transparency_->present()) visibility_->replaceColor(transparency_->addToGraph(frameGraph_, visibility_->color(),
  visibility_->depth()));` (`VisibilityRenderer::replaceColor/color/depth`, `visibility_renderer.h:103-110`); `bindFrame` next to `:1945`;
  the graph key gains `transparency_->version()` (`engine.h:293-316`, built at `engine.cpp:1885-1905`), which changes whenever `present()`
  flips (the only graph-key member of the Transparency module: 22 adds none, OIT review m15) — run-time flips and their hitch gate are
  ticket 22's.
- Graph (spec "Graph passes and barriers"; rules of `barrier_plan.h:9-85`):
  - "Transparency", `PassType::Raster`, `setTileSize(32, 16)`, `setStandalone()` (`render_graph.cpp:129-147`),
    `setExplicitImageblock(sizeof(OitBlendingArray) = 48)` (ticket 07; group sample length 48 + 8 = 56): `createTexture("Transparent
    accumulation", {RGBA16Float, depth width, depth height})` with the depth's size from `graph.resources().at(depth.resource).texture`
    (pattern `reflection_passes.cpp:362`), `writeColor(acc, 0, Clear, {0,0,0,1})`, `readDepth(depth)` (`render_graph.cpp:125-127`,
    `Usage::DepthRead`). Producer of the depth is a raster pass (attachment load, no barrier needed); nothing is produced at Fragment or
    Tile for a consumer inside the encoder. The read-only depth is **stored** because later passes read it (`tbdr_passes.cpp:255-273`:
    post histogram, MetalFX; spec "loaded and stored").
  - "Transparency composite", `PassType::Compute`: `b.read(acc, ShaderRead, StageDispatch)`, then the in-place read-modify-write of the
    HDR declared as **both** `b.read(hdr, ShaderRead, StageDispatch)` and `hdr = b.write(hdr, ShaderWrite, StageDispatch)` (review m3; the
    pattern of "Material resolve", `src/platform/metal/visibility_renderer.cpp:566-570`) — the next version of the same HDR resource:
    size and format are the incoming ones by construction (RGBA32Float on the lit path, RGBA16Float otherwise,
    `visibility_renderer.cpp:31-38`; render or backing size). Consumer Dispatch of a Fragment-produced attachment: legal queue barrier (F2.3).
  - Order: after "Near-volume physical fog composition" / clouds / sky (whichever is last, `atmosphere_passes.cpp:374-424`), before
    "Denoised roughness channel" and post (`post_processor.cpp:506` reads `scene.color()`).
- `shaders/transparency.metal` (new; includes `renderer/oit_layout.h` of ticket 02):
  - `kernel void transparency_clear_rows(imageblock<OitBlendingArray, imageblock_layout_explicit> ib, ushort2 tid
    [[thread_position_in_threadgroup]])`: the eight named members set to `c0..c3 = half4(0, 0, 0, 1)`, `z0..z3 = 0` (empty row = identity
    of the composite, decision 02 "0 = empty"). Encoded first: `setRenderPipelineState`, `setArgumentTable(t, RenderStageTile)`,
    `dispatchThreadsPerTile(32, 16, 1)` (pattern `visibility_renderer.cpp:487-491`).
  - `transparency_fullscreen_vs` (3-vertex triangle) + `fragment half4 transparency_resolve_fs(OitBlendingArray ib [[imageblock_data]],
    constant GPUTransparencyParams& p [[buffer(TF_PARAMS)]])` (slot 17 of ticket 02's table, `src/renderer/transparency_bindings.h`): front to back over the four named rows, written
    out member by member (no loop over an array), `C += T·c_j.rgb; T *= c_j.a`, output `(C, T)`. `p.debugMode == 1` (`--oit-debug
    rows`): output `(n/4, n/4, n/4, 0)` with n = occupied rows. Encoded last, depth state Always / no write (an `MTL::DepthStencilState`
    created like `direct_lighting_passes.cpp:79`, set through `metal_state::setDepthStencil`), viewport and scissor = active region
    (`regionWidth/Height` of `GPUTransparencyParams`).
  - `kernel void transparency_composite(texture2d<float, access::read_write> hdr, texture2d<half, access::read> acc, …)`: grid = HDR size;
    `out = (T == 1 && all(C == 0)) ? in : max(in·T + C, 0)` written only where the select is false. The select (not an FMA) keeps -0.0
    and every bit of uncovered pixels; the clamp at 0 is the spec's (two tinted rows can make the signed term negative, decision 07 5b);
    `#pragma clang fp contract(off)` on the expression.
- Pipelines (all through `PipelineCache::request`, all with `c28:u=8` = `TRANSPARENCY_FRAGMENT` (ticket 02, directive N6: bit 3 only on
  Transparency-pass pipelines; these three read no other bit, so one fixed value gives one descriptor each whatever the scene's
  transparent kinds; the targeted archive filter selects `--constant 28`), all final-only):
  `{transparency_clear_rows}` kind `Tile`, `output(0, RGBA16Float)`, `imageblockSampleLength 56`; `{transparency_fullscreen_vs,
  transparency_resolve_fs}` kind `Render`, `output(0, RGBA16Float)`, `imageblockSampleLength 56`; `{transparency_composite}` kind
  `Compute` (one variant: the HDR is a `read_write` texture of `float` for both formats). Requested as stated under "Requests, readiness
  and presence". Targeted archive update: 3 descriptors.
- Parameters: `GPUTransparencyParams` (ticket 02, 144 B) uploaded per frame through `context.frameUploads()`: `width/height`
  (accumulation), `regionWidth/Height`, `debugMode`, `rows = 4`, `corrupt` (ticket 03 index, 0 here). Argument table "Transparency
  arguments" created with ticket 02's bind counts (`TF_BUFFER_BIND_COUNT` 28, `TF_TEXTURE_BIND_COUNT` 10); the composite's compute table is
  ticket 02's "Transparency composite arguments" (`TF_COMPOSITE_HDR` 0, `TF_COMPOSITE_ACC` 1, `TF_PARAMS` 17; 10, 17 and 20a bind their
  slots of the same table). No new GPU struct.
- Report (ticket 03 fields): `transparency.requested/effective/reason`, `pass_present`, `deferred_frames_total`, `rows`, `tile_width`,
  `tile_height`.

F16 path matrix:
- meshlet: `oit-planes-4`, `oit-quads` identity gate below. indexed overflow: N/A until 13b (the pass draws nothing in either path here).
- forced Apple9: `oit-planes-4` identity with `--force-family apple9 --pipeline-sync` (effective capabilities only; Apple9 tile memory is
  `EXTERNAL_VALIDATION_PENDING`); the unlit rig has no preset-dependent pass, so its forced-Apple9 capture also equals the native one
  (directive N2).
- `--rt on/off`: identity at `--rt off` and `--rt on` (no RT consumer).
- reconstruction: native = gate; MetalFX temporal (unlit chain of ticket 04, RGBA16F HDR): identity with `--upscaler temporal` on
  `oit-planes-4` (the composite is before post; the reactive mask is 20's); MetalFX temporal denoised: excluded from F16 (owner B3) —
  with `--lighting-denoise metalfx` the composite sits before the denoised block (`engine.cpp:2424`) and the product falls back to the
  custom denoiser and native upscale (`metalfx_denoise.cpp:324-334`): identity on `oit-planes-4` with that option; the reactive-1 rule of
  directive A6 and its test are ticket 20's.
- fog/atmosphere/clouds: identity with `--atmosphere on --fog on --clouds on` (render-size HDR: the composite runs at the incoming size).
- mirrored instances: N/A (no draws). runtime activation: a declared scene never defers — `oit-planes-4` without `--pipeline-sync` and
  with `--no-pipeline-archive` (cold compiles) still has the passes from frame 0 (prewarm with `loading = true`) and
  `deferred_frames_total == 0`; the not-ready branch is exercised by the local patch of the gate below; run-time edits, the gate and the
  hitch are 22's. partial render: N/A (12, no geometry).
- async-compute and graph-transients: identity with each flag (the accumulation target is a transient); split encoding N/A (it acts only
  on the indexed Forward pass, decision 11).
- scenes without the feature (directive S9: absence is checked on the visibility path, where the module exists; `visual_check` runs
  the forward path, `tools/visual_check.sh:46-47`, so it is an identity check only): `oit-backdrop`, the five `tools/f16_exact.sh` cases
  (all `--render-path visibility`: Sponza D2, `cornell-restir`, `cornell-clustered-ssr`, `manylights-restir`, `grid-sky`; their reports,
  01a) and the F15 material scenario `specular-grid-env` (the command of `tools/f15_transport_overflow_check.sh:13` with `--report`): no
  "Transparency" in `--dump-graph` (D2 and `oit-backdrop`), `report.transparency.pass_present == false`, `pipelines.requests` equal to
  the base binary's, 0 px / byte-identical PFM.

Fixtures: ticket 04's rigs `oit-planes-4`, `oit-quads`, `oit-backdrop` and their `/bg=1` twins, capture command of ticket 04 (1280×720,
8 frames, frame 7, seed 1, `--pipeline-sync`, no lighting flag, RGBA16F chain); cost: `oit-planes-4` at `--resolution 1920x1080 --frames
256 --warmup 128 --gpu-timing-serial --no-vsync`.

Reference: the engine's own `/bg=1` capture (no blended instance at all) — the composite must be the identity where no row exists.

Gates (no decision-12 id applies: OIT-1 / OIT-2 are 09b's):
- [ ] `oit-planes-4` and `oit-quads` captures == their `/bg=1` captures, 0 ULP (`cmp` of the PFM), plain and with each matrix column above
      — negative control `--oit-debug rows`: the same capture must differ on every pixel of the active region (rows 0 → C 0, T 0 → black). — open at the final battery (attempt 6): the `--upscaler temporal` and `--lighting-denoise metalfx` matrix columns are not runnable on this device (09a.a10-a15, evidence gap of the F16 handoff); the plain, apple9, `--rt on`, atmosphere, async and transients columns and the `--oit-debug rows` control PASS (18.09a.a2-a26)
- [x] Featureless scenes on the visibility path (S9; the scenes of the path-matrix line above): pass absent, `pass_present == false`,
      0 px / `cmp`-identical PFM, pipeline descriptors byte-identical — negative control: `oit-planes-4` has the two passes in
      `--dump-graph` and `pass_present: true`.
- [x] API + shader validation (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`) on `oit-planes-4`: 0 messages, `fallbackDraws == 0`, `GPU
      allocations 0` in measured frames (O7).
- [ ] Requests and readiness (R20, m10): `oit-backdrop`, the five `f16_exact.sh` cases and `specular-grid-env` (visibility path, S9)
      request no Transparency pipeline and allocate nothing for it (the report's `pipelines.requests` and `memory.categories` equal the
      base binary's); `oit-planes-4` declared at load with `--pipeline-sync` has `deferred_frames_total ==
      0` and the passes from frame 0 — negative control: the same declared run with the prewarm replaced by a non-blocking request and
      `--no-pipeline-archive` (local patch, recorded) reports `deferred_frames_total > 0` and still 0 validation messages (the passes are
      absent, never empty). — open at the final battery (attempt 6): open: the negative control (`requestAll(false)` local patch, manual step 26.09a.d3) was not run (row 26: COVERED-PIN by `tests/test_blend_gate.cpp:1052`, device effect unobserved); the positive half PASSES on a6 (18.09a.d1 / d2 `deferred_frames_total 0`, absence keys of 18.1)
Ticket acceptance:
- [x] The cache logs no sample-length refusal (ticket 07): declared 56 == `imageblockSampleLength()` of the tile and resolve pipelines.
- [ ] Cost of "Transparency" + "Transparency composite" with no draw at 1920×1080 measured and recorded in `docs/perf-log.md`, compared with
      the decision-13 row "present, negligible coverage" (<= 0.40 ms, <= 20 MiB via `memory.categories`; its fixture belongs to 22). — open at the final battery (attempt 6): no separate no-draw measurement: decision-13 cost row 2 (`Transparency pass present, negligible coverage`, one 64x64 px blended quad at 1080p) +0.134 ms / +0.166 MiB against 0.4 ms / 20 MiB, met (`docs/perf-log.md:1731`, `build/f16-final-a6/costs/summary.md`)

Feasibility: F16-S3 measured clear + resolve of 4 rows at 1080p, 32×16, RGBA16F: 0.045 ms (`pass_ms.F1K4_32x16.RGBA16F.b2f.P0`); the
in-place composite reads 8 B/pixel of accumulation and writes only covered pixels (≈ 16.6 MB read at 1080p); the depth store adds 8.3 MB.
Identity: 0 ULP within the resolve module of the rig (the pass inputs are unchanged; the composite is a select); scenes without blended
instances: 0 px on `visual_check`, F13/F14 corpus and `f15_check` states unchanged, Sponza D2 inside the band, descriptors byte-identical,
`tools/f16_exact.sh` byte-identical to `build/f16-baseline/exact` and `exact-apple9`.
Determinism: bit-reproducible (no draw, arithmetic on constants).
Cost: estimate 0.10–0.20 ms at 1080p (0.045 measured + composite + stores); memory 16.6 MiB accumulation (transient) at 1080p backing, 0
persistent. No struct growth. D2 band once (`engine.cpp` and the graph key change): `tools/f16_band.py` defaults (5-replica paired
rotation, median of the per-replica GPU p95 deltas <= 0.10 ms, absolute <= 16.67 ms, quiet gate).
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min); `python3 -I tools/f16_check.py
--run --expect red --out build/f16-check/t09a --only oit-planes-4 --only oit-planes-4/bg=1 --only oit-quads --only oit-quads/bg=1 --only
oit-backdrop` (≈1 min GPU; the runner holds the lock and passes `--pipeline-sync`), then `--extra=…` reruns for each matrix column (≈6
min); validation run with `--validate` (≈3 min); harvest + targeted archive update (`--harvest-pipelines`, `tools/filter_pipeline_harvest.py
RAW --constant 28 --skip-present shaders/pipelines.mtl4-json`, `tools/merge_pipeline_harvests.py`, `jq -S`), `tools/archive_check.sh
build/release build/reference-f16-base`, `tools/hitch_check.sh build/release` via `python3 tools/gpu_lock.py` (≈10 min); absence: `python3 tools/gpu_lock.py zsh
tools/f16_exact.sh build/release build/f16-exact/t09a` (reports per case, 01a; `cmp` against `build/f16-baseline/exact`, ≈ 2 min) and
the `specular-grid-env` run with `--report` and `--dump-graph` (seconds); `visual_check` ×4 (plain and each graph debug flag: `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`;
≈12 min); `python3 -I tools/f16_band.py run --out build/f16-band/t09a --arm base=build/f16-base/phosphor --arm new=build/release/phosphor`
(≈25 min, quiet, AC); battery pause between blocks (`tools/battery_pause.py --rest 120 --low 40 --high 60`).
Timebox and fallback: one day. If the graph refuses the in-place read-modify-write of the HDR, or `access::read_write` on the RGBA32Float
HDR (no precedent in `shaders/`: `rg access::read_write shaders` finds nothing) fails validation, the composite writes a new texture
"Transparency composed HDR" with the incoming descriptor (pattern `reflection_passes.cpp:476-479`), declared cost +0.15 ms at 1080p.
Out of this ticket: transparent draws, row insertion, OIT-1 / OIT-2 (09b); overflow mark and counters (10); reactive mask and the MetalFX
temporal denoised reactive-1 rule (20a); the BLEND gate (06), its driver, the toggle and deferred draws (22); lighting (14a); fog (17).

## Findings recorded while writing

1. The graph stores a read-only depth whenever a later pass reads it (`tbdr_passes.cpp:255-273`, tests `tests/test_tbdr_passes.cpp:336,369`),
   and post and MetalFX read the depth after the pass: the spec now says "loaded and stored" (writer finding C-m10).
2. The composite writes the next version of the same HDR resource (in place): the identity of uncovered pixels is structural.
3. `--debug-split-encoding` is at `src/app/engine.cpp:2476`.

## Round 1 changes

- OIT lane: m3 (the composite declares its HDR read), M2 / A6 (MetalFX denoised column: excluded, product fallback identity checked, the
  reactive-1 rule is 20's), M5b (presence from `blendedInstanceCount()`), B3 / A1 (band text), M1 (resolve written on the eight named
  members); the composite clamps at 0 (spec, decision 07 5b); pipelines carry `TRANSPARENCY_FRAGMENT` (N6).
- Dependencies (N17): blocked by 01, 03, 04, 07, 08.

## Round 2 changes

- OIT review B1 / directives R7, R20: `passReady()` (clear, resolve, composite final) and `present()` = effective ∧ applied blended
  instances ∧ passReady; content without readiness makes the passes absent and is counted in `transparency.deferred_frames_total`; 22
  composes `transparencyReady()` from it to open 06's gate; `requestAll(bool loading)` is the request entry 22 calls. The empty-encoder
  case of B1 cannot occur.
- OIT review m10: pipelines are requested only for a declared scene (prewarm, `loading = true`) or on first demand; featureless scenes
  request nothing (gate with negative control).
- OIT review m15: `transparency_->version()` is the module's only graph-key member; 22 adds none.
- Blocks renamed for the split tickets (20a); Blocked by split into 01a / 01b (R6). Directive R19: the matrix runs (`--rt on`,
  `--upscaler temporal`, `--lighting-denoise metalfx`, `--atmosphere on --fog on --clouds on` on the environment-0 OIT rig) are accepted by
  `src/core/launch_options.cpp:1332-1373,1391`.
- Planner decisions 2 and 4 (round 2): `requestAll` fires on declared or held blended materials; the composite uses 02's
  "Transparency composite arguments" table.

## Round 3 changes

- OIT review m10 / M8 / directive S9: the featureless-scene gate and the request check run on the visibility path (`oit-backdrop`, the
  five `f16_exact.sh` cases including Sponza D2, the F15 material scenario `specular-grid-env`); `visual_check` stays an identity check
  (forward path, no transparency code).
- OIT review m11: construction allocates nothing; the module's persistent buffers are created at the first `requestAll` (declaration or
  first activation), matching 22's allocation rule; the request check also compares `memory.categories`.
- OIT review m12 / directive S13: Blocks regenerated (12, 20b, 24, 33b, 45, 46 named; 10 and 23b removed: their lines do not name 09a).
  Blocked by adds 02 and 06 (names used directly, both transitive).
