# 37: Decal tile mask pass
Roadmap: F16.4   Blocked by: 36 — decal table (`extractDecals`) and `decal_math.h` (`decalTileRect`); 02 — `GPUDecal`, `GPUDecalFrame`
(80 B), `FrameConstants::decalFrame` (192 -> 200 B), `DECAL_TILE`, `DECAL_MASK_WORDS`, `DECAL_MAX`; 03 — `--decals`, `--debug-decals N`,
`--debug-decals-corrupt mask`, report object `decals` (`count_last`, `tiles_touched_last`, `dropped_last`, `rejected_last`,
`deferred_frames_total`, `checks`, `check_failures`) and `memory.categories`; 04 — bench class `TransparencyValidation` (the rigs below
are added to it) and `tools/f16_check.py` (keys and runner); 01a — `tools/gpu_lock.py`, `tools/quiet_gate.py` and the rotation of
`tools/f16_band.py` used by the budget measurement; 01b — the base references `build/reference-f16-base` and
`build/f16-baseline/exact` used by the identity proof
Blocks: 38b1, 39, 41, 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device (wave 7, 2026-11-25: 7cea38dd + 5f6f918f, runner side 37b 4147440c; residues W5-R2, W7-R2, W7-R5): the doctest, MSL-syntax and Python gates are green on the merged tree; no box is ticked — the twelve decal-mask keys with the mask control, GPU / CPU-twin agreement, absence, identity and the budget rig wait for the final battery. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): 12/12 keys met (`decal-mask-64` with its `mask` control failing, both resolutions, resize, render scale 0.75, near, behind, appear and appear-nosync, forced Apple9, async, transients, temporal); 22.37.c1 (API layer, no-sync activation) and 22.37.c2 (shader validation) PASS, 0 GPU allocations on `decal-mask-64`, `-appear` and `-scale`; cost row 9 met (tile mask 0.014 ms against 0.05 ms, 0.190 MiB against 1 MiB); verified on M5 for its gates. Planning status before writing: ready (round 3 corrected) — one to one and a half agent-days, argued exception to the one-day rule (directive S14): one
contract (the mask pass and its frame block) whose presence rule, self-check and rigs cannot be verified apart. Named split point if the
day is exceeded: 37a = shader, pass class, presence / readiness, frame block, rigs and the `--debug-decals` self-check (every acceptance
item except the budget); 37b = the budget rotation on `cost-decals` and the targeted archive update (+2 descriptors). Nothing built yet.

Objective: while the scene has at least one decal row, `--decals on`, neither `--tile-resolve` nor `--adaptive-shading`, AND both
pipelines of the pass are final, a compute pass "Decal tile mask" writes one 64-bit mask per 16x16 tile of the render area, bit i set
when row i's projected box may cover the tile. Correctness (directive R23): every mask is a superset of the exact per-pixel coverage
(0 missing bits) and equals the CPU evaluation of the same header on every tile outside a one-tile margin band at each rectangle's
border, at every render size the frame takes (resize, render scale). Without decals, or while the pipelines compile, the pass, its
buffers' consumers and its readback are absent from the graph (directive R20); no pass ever binds a non-final pipeline.

## Contracts touched
- New `shaders/decals.metal` (base module, includes `renderer/decal_math.h`: first MSL compilation of that header):
  `kernel decal_rects` (<= `DECAL_MAX` threads: eight corners of each row through the frame's view-projection -> `decalTileRect` -> one
  tile rectangle per row, 16 B, in a 1 KiB scratch buffer) and `kernel decal_tile_mask` (one thread per tile of the frame's
  `tilesX x tilesY` grid: `for (i = 0; i < min(count, DECAL_MAX); ++i)` integer rectangle tests -> two `uint` words per tile at
  `masks[2 * (ty * tilesX + tx)]`, low word = rows 0-31; one atomic add into a counter word when the mask is non-zero). Hard loop
  bounds; no threadgroup waits. Under `--debug-decals-corrupt mask` (frame-block flag bit 0, set by the host) the kernel clears the
  lowest set bit of every 7th non-zero tile (the control below).
- New `src/platform/metal/decal_passes.h/.cpp`: `DecalPasses::prepareFrame` writes the rows and the frame block through
  `context.frameUploads()` (the pattern of `src/platform/metal/scene_renderer.cpp:215-238`); masks, scratch, counter and the readback
  buffer of `--debug-decals` through `context.memory()` (category Other), allocated at scene load when the scene declares a decal,
  else at first activation, as a counted structure change, never per frame; `addToGraph`, `masksRef()`, `frameAddress()` (0 when
  absent), `present()`, `version()`.
- Presence and readiness (review round 2 M1, directive R20; precedent: the compute-pipeline rule "binding a null compute pipeline
  crashes the driver", `src/platform/metal/feature_pipelines.h:50`, and the `isFinal` gate of `walk_`,
  `src/platform/metal/visibility_renderer.cpp:220`): the two compute pipelines `decal_rects` and `decal_tile_mask` are requested through
  `PipelineCache::request` at scene load when the scene declares a decal, else at the first frame with a decal row (never at startup
  for scenes without decals: their request list is unchanged). `DecalPasses::present()` = `count > 0 && options.decals && !tileResolve &&
  !adaptiveShading && pipelines_.isFinal(decalRects_) && pipelines_.isFinal(decalTileMask_)`. While a decal row exists but the
  predicate is false only because a pipeline is not final, the pass is absent, `decalFrame` stays 0 (no consumer applies decals) and
  `decals.deferred_frames_total` (03) counts the frame. From ticket 38b1 on, `present()` is 38b1's all-or-nothing readiness (these two
  pipelines AND every site handle with `DECALS`; 41 adds `decal_rows_resolve`), so the mask exists exactly in the frames in which decals
  are applied. `pipelines_.compute(h)` is never called on a non-final handle (`src/platform/metal/pipeline_cache.cpp:788-790` returns
  the registry object, null until final).
- `GPUDecalFrame` (02, field names and offsets as frozen there; nothing added here): `decals` (0) = GPU address of this frame's rows
  (upload ring; from ticket 41 the output of "Decal rows" when that pass is present), `tileMasks` (8) = this slot's mask buffer,
  `count` (16), `tilesX` (20), `tilesY` (24), `flags` (28) (bit 0 = corrupt-mask control), `rayDx` (32), `mipScale` (44), `rayDy` (48),
  `width` (60), `ray00` (64) = the unnormalised camera ray of pixel centre (0, 0), `height` (76). This ticket is the ONE writer of every
  field (review round 3 m1, directive S13): the ray basis comes from the portable pure function `decalRayBasis(invViewProjection,
  width, height)` added by this ticket to `src/renderer/decal_scene.h` (36's header, `phosphor_core`): the centre (x + 0.5, y + 0.5) of
  pixel (x, y) of the render target (y down) maps to NDC x_ndc = 2 (x + 0.5) / width − 1, y_ndc = 1 − 2 (y + 0.5) / height (NDC y up),
  and d(x, y) = xyz of `invViewProjection · (x_ndc, y_ndc, 0, 1)`; with the reverse-Z infinite projection NDC depth 0 is the plane at
  infinity, so d is a world-space direction (w = 0) LINEAR in x and y, and `ray00` = d(0, 0), `rayDx` = d(1, 0) − d(0, 0), `rayDy` =
  d(0, 1) − d(0, 0) give `ray(x, y) = ray00 + x rayDx + y rayDy` up to float rounding (02's convention: pixel centres, no further half
  pixel). `invViewProjection` = the inverse of `FrameConstants::viewProjection` at the render size, computed once per frame in double
  and cast; `mipScale` = `exp2(mipBias)` of the frame (1 without temporal upscale). `DecalPasses::prepareFrame` calls it. Ticket 39 is
  the first reader of the ray basis and `mipScale` and pins `decalRayBasis` by its doctest (the pixel (17, 9) case); 39 writes none of
  these fields.
- `FrameConstants::decalFrame` (02, `src/renderer/gpu_types.h:515` assert becomes 200): the frame block's GPU address while the pass
  is present, else 0, set in the `FrameConstants` built at `src/app/engine.cpp:1648-1660` and copied by `SceneRenderer::prepareFrame`
  (`scene_renderer.cpp:231-235`). The view-projection is `FrameConstants::viewProjection`, the jittered matrix that rasterised the
  visibility buffer and that the resolve uses (`shaders/visibility_resolve.metal:145`), so jitter is covered.
- `src/app/engine.cpp`: `extractDecals` next to `extractLights` (`:1515`) only when `options_.decals`; pass declared in
  `declareFrameGraph` (`:2372`) after the scene passes (`renderer_->addPassesToGraph`, `:2398-2404`: "Scene transforms" precedes it,
  which 41 needs) and before `rt_->addPassesToGraph` (`:2406`) and the geometry (`:2410`), only while `decals_->present()`. `GraphKey`
  (`src/app/engine.h:293-316`) gains `u64 decalResources = decals_->version()`; the version flips with presence (row count 0 <-> > 0,
  `--decals`, readiness false <-> true) and with a mask capacity change (below), never with the row count alone. Under
  `--tile-resolve` or `--adaptive-shading` `DecalPasses` is not created, `decalFrame` stays 0 and `decals.inactive_reason` carries 03's
  value `"tile resolve"` / `"adaptive shading"` (directive N3, rule owned by 38b1; no launch refusal).
- Render size, resize and render scale: the frame's tile grid is `tilesX = ceil(renderWidth / 16)`, `tilesY = ceil(renderHeight / 16)`
  of the render area of that frame (`renderWidth`, `renderHeight` passed to the scene and linear capture at `engine.cpp:1753`, `:1873`;
  render scale and dynamic resolution change them without a graph recompile), written per frame into the frame block and the dispatch
  size. Capacity of each slot's mask buffer: `decalMaskWords(backingWidth, backingHeight) = 2 x ceil(backingWidth / 16) x
  ceil(backingHeight / 16)` words, the backing being `renderBackingWidth_ x renderBackingHeight_` (`engine.cpp:1608`), the largest render
  area of the drawable size. A drawable resize changes `GraphKey::width/height` (graph recompile); `DecalPasses` then re-sizes its
  buffers only if the capacity grows (counted structure change, `version()` flips); a render size inside the capacity reuses them.
  `decalMaskWords` lives next to `decalRayBasis` in the portable `src/renderer/decal_scene.h` (so the doctest builds on Linux; the
  Metal-side `decal_passes.h` only calls it) as a pure function with a doctest (`tests/test_decal_scene.cpp`: 1280x720 -> 7200 words,
  1920x1080 -> 16320, 1x1 -> 2, 1281x721 -> 81 x 46 x 2 = 7452).
- Function constant: none (`DECALS` belongs to the consumers; this pass is absent, not specialised).
- Pipeline descriptors: 2 compute, `decal_rects` and `decal_tile_mask`, no constants. Targeted archive update: run `decal-mask-64`
  with `--harvest-pipelines RAW`, normalise as `tools/harvest_pipelines.sh`, then `tools/filter_pipeline_harvest.py RAW --function
  decal_rects --function decal_tile_mask --skip-present shaders/pipelines.mtl4-json --output KEPT` (the `--function` switch exists,
  `tools/filter_pipeline_harvest.py:108`), merge with `tools/merge_pipeline_harvests.py`, `jq -S`. Expected growth: +2 descriptors (phase
  budget 2663 -> <= 2876).
- Graph pass "Decal tile mask" (compute): writes "Decal tile masks" (buffer, `ImportPerFrame`) and "Decal counters" (buffer,
  `ImportPerFrame | ImportOutput`, which keeps the pass alive before 38b1 adds readers: culling rule
  `src/rendergraph/render_graph.cpp:423-448`) at `StageDispatch`; rows and frame block are upload-ring memory (not graph resources) in
  this ticket. The two dispatches are chained by an encoder barrier Dispatch -> Dispatch (the F5 scene-pass rule). Consumers order
  themselves at Dispatch (38b1) and at Fragment (38c: legal on the consumer side of a queue barrier, no producer inside a render encoder).
  When ticket 41 adds the separate compute pass "Decal rows" (present only with an attached decal and its final pipeline), this pass
  reads its output at `StageDispatch` instead of the uploaded rows; nothing else changes here.
- Readback pass for the self-check (review round 2 m17): graph pass "Decal mask snapshot", `PassType::Blit`, declared right after
  "Decal tile mask" only when `--debug-decals N` is set (the option is part of the graph key through `decals_->version()`, so normal runs
  never contain it): reads "Decal tile masks", the rectangle scratch and "Decal counters" (`Usage::CopySrc`, `StageBlit`), writes the
  shared readback buffer "Decal mask readback" (`Usage::CopyDst`, `StageBlit`, `ImportPerFrame | ImportOutput`), copying
  `decalMaskWords(render size)` words + 64 rectangles + the counter. Precedent: "Lobe guide snapshot"
  (`src/platform/metal/direct_lighting_passes.cpp:265`). The CPU reads the slot's buffer after that frame's shared-event value is
  reached (the `--debug-gpu-scene` pattern) every N frames.
- Report schema 13 (field names from 03): `decals.count_last` (rows uploaded), `decals.tiles_touched_last` (counter of the last
  completed frame, read back from the counter word), `decals.dropped_last`, `decals.rejected_last` (from `DecalTable`),
  `decals.deferred_frames_total` (frames with a decal row whose pass was absent because a pipeline was not final), `decals.checks`,
  `decals.check_failures`; `memory.categories` shows the decal buffers under Other.
- Self-check `--debug-decals N` (03; pattern `--debug-gpu-scene N`), evaluated by the CPU on the snapshot, three tests (directive R23,
  review round 2 M4: no bit equality across the projection's division, `src/renderer/cull_math.h:31-42`):
  (a) superset of the exact per-pixel coverage — written from the specification in `decal_passes.cpp`'s check, not from
  `decal_math.h`: for every row and every pixel centre of the render area whose camera ray (02's convention, double precision)
  intersects the row's box with t > near (slab test against the three row planes in double), the tile bit of that pixel must be set;
  0 missing bits. The candidate pixels of a row are the pixels of its double-precision projected bounding rectangle grown by two tiles
  (computed in the check; the whole render area for a box that crosses the eye plane);
  (b) agreement with the CPU twin outside the margin band: the CPU evaluates `decalTileRect` of `decal_math.h` (contraction off) for every
  row; on every tile whose Chebyshev distance to the CPU rectangle's border ring is > 1 tile, the GPU bit equals the CPU bit; tiles of
  the band (the ring of tiles at distance <= 1 tile from the CPU rectangle's edge, inside or outside) may differ and their count is
  reported as `band` (information, never a failure);
  (c) the counter equals the number of non-zero masks.
  Line `DECALS check frame F | PASS|FAIL missing M outside-band O band B`, exit 1 on FAIL (M > 0 or O > 0 or (c) false). Control
  `--debug-decals-corrupt mask` (03) must FAIL.
- Consumers of the changed data: none until 38b1; the mask and the frame block are new data.

## F16 path matrix
- meshlet | indexed overflow: N/A — the pass does not depend on the geometry path (its consumers do: 38b1, 38c).
- forced Apple9 (N2): no preset-dependent pass is involved (the pass reads only the view-projection and the rows), so the evidence is
  the self-check itself: `decal-mask-64` with `--force-family apple9 --pipeline-sync --debug-decals 1`: every frame PASS,
  `fallbackDraws == 0`, `hardware.effective_capabilities == apple9`; no image exists to compare.
- `--rt on/off`: N/A — no ray-tracing input or output.
- reconstruction: masks are at render resolution. Tests: 1280x720 and 1920x1080 native; `--post --upscaler temporal` (unlit
  visibility path, jittered projection; accepted: no lighting flag, `src/core/launch_options.cpp:1360`) with `--debug-decals 1`: PASS.
  Reactive mask: N/A (nothing shaded here). MetalFX denoised: N/A (excluded from F16, owner B3).
- render size: `decal-mask-64` with `--resize-every 20` (graph recompiles, capacity re-check) and with `--post --upscaler native
  --render-scale 0.75` (the scale applies only with `--post`, `src/app/engine.cpp:1577`; render area 960x540 inside a 1280x720 backing),
  each with `--debug-decals 1`: every frame PASS.
- fog / atmosphere / clouds: N/A — no shading.
- mirrored instances: N/A — world-space boxes; mirrored boxes are covered by doctest 4 of ticket 36.
- runtime activation (review round 2 M1): `decal-mask-appear` (no decal for frames 0-59, one from frame 60) twice: (1) with
  `--pipeline-sync`: the pass absent before, present from frame 60 (the compile runs on the render thread at the request,
  `src/platform/metal/pipeline_cache.cpp:467-478`), one graph compile; (2) WITHOUT `--pipeline-sync` and with `--no-pipeline-archive`
  (cold compiles; the request becomes visible only at a later `PipelineCache::beginFrame()`, so at least frame 60 is deferred by
  construction): no crash, exit 0 with `EXIT 0`, 0 API-validation lines, `decals.deferred_frames_total >= 1`, "Decal tile mask" present
  in the last frame's `passes[]`, `--debug-decals 1` PASS on every frame in which the pass is present. Both: the allocation is counted as
  a structure change, 0 GPU allocations in the measured frames 64-127 (`--warmup 64 --frames 64`). The hitch rule of runtime activation
  is ticket 38c's (decal toggle through 04's generic `tools/f16_activation_check.sh`, directive R26).
- partial render: N/A — compute only.
- async-compute and graph-transients: `decal-mask-64` with `--debug-async-compute` and with `--debug-graph-transients`, each with
  `--debug-decals 1`: both self-checks green. Split encoding: N/A (acts only on the indexed Forward pass, `src/app/engine.cpp:2476`).
- scenes without the feature: pass absent from the report's pass list on every bench of `visual_check` and on Sponza D2;
  `decals.count_last == 0`; 0 px; no `decal_*` pipeline requested (`PIPELINES` request count equal to the base).

## Fixture (rigs added to `TransparencyValidation` of ticket 04, selected with `--bench 2 --material-scenario NAME`; names frozen here)
Mask rigs: floor y = 0, x,z in [-4, 4] (32 x 32 quads), base colour (0.5, 0.5, 0.5), roughness 0.8, no texture; no light;
environment 0 (accepted with every lighting flag off: `src/core/launch_options.cpp:1391`); camera position (0, 2.5, 4.0), target
(0, 0, 0), fovY 60 deg, near 0.1. Mode U of the decal lane (`--rt off --shadows off --lighting legacy --gi off --reflections off --ao off
--lighting-denoise off`: no lighting module, the pass does not depend on lighting); `--fixed-timestep`, seed 1, 32 frames.
- `decal-mask-64`: 64 decals, k = 8 j + i (i, j = 0..7): centre ((i - 3.5) 0.9, 0, (j - 3.5) 0.9), size (0.6 + 0.05 (k mod 4), 0.6,
  0.5), rotation R_y(5.625 deg x k) R_x(-90 deg), sort order k, colour channel only, colour (1, 0, 0), opacity 1. 1280x720 and
  1920x1080 (`decal-mask-64-1080`).
- `decal-mask-near`: one decal, centre (0, 2.5, 4.0) (the eye), size (4, 4, 4): rule 2 of 36 (FULL): every tile must carry bit 0.
- `decal-mask-behind`: one decal, centre (0, 2.5, 9.0), size (1, 1, 1): every corner is behind the eye (largest view-axis coordinate
  -3.55 m), rule 1 of 36 (EMPTY): no tile may carry a bit; the pass still runs (count 1).
- `decal-mask-appear`: `decal-mask-64`'s first decal only, created at frame 60.
- `cost-decals` (budget fixture of decision 13's decal row, the ONE rig for 37-41 and 45): 1920x1080; the room of ticket 45 (floor
  y = 0, walls at z = -3 and x = +-6, albedo 0.5, roughness 0.5, sun towards normalize(-0.45, 0.55, 0.70), 3 W/m^2, environment 0.5 —
  accepted with 45's `--lighting-denoise custom`, `src/core/launch_options.cpp:1391`); camera (0, 1, 5) -> (0, 1, 0), fovY 60 deg, near
  0.1. At the back wall (8 m) one pixel is 9.2376 m / 1080 = 8.5533 mm. 64 decals, k = 8 j + i, centre ((i - 3.5) x 1.2830, 2.81 +
  (j - 3.5) x 0.6415, -3.0), size (1.0264, 0.57735, 0.5) (= 120 x 67.5 px, 8100 px each), identity rotation (projects along world z),
  constant parameters with all six channels on: colour (0.8, 0.3, 0.2, 1), roughness 0.3, metallic 0.5, occlusion 0.7, normal (no
  texture: flat), emissive (0.1, 0.1, 0.1), opacity 1, sort order k. Coverage 64 x 8100 = 518 400 px = 25.0 % of the screen; every box
  lies on the wall above the floor (lowest box edge y = 0.276 m, highest 5.344 m < 5.62 m, the top of the visible wall; |x| <= 5.003 m
  < 6) and touches no other surface. A arm `cost-decals/bg=1` = the same rig without the 64 decal entities (decision 13's `/bg` twin).
  Cost arguments (ticket 45's common command without the binary, `--material-scenario` and `--report`, which each arm (`--arm
  NAME=BINARY[,ARG…]`) and the band tool append; review round 3 m7: the file holds no binary), written one per line into
  `build/f16-args/cost-decals.args` for 01a's `--scene-args FILE`: `--scene procedural --bench 2 --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir
  --gi ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections off --ao off --lighting-denoise custom --fog on --post --upscaler native
  --resolution 1920x1080 --frames 256 --warmup 384 --fixed-timestep --offscreen --no-ui --no-vsync --gpu-timing-serial --pipeline-sync`
  (launcher check, R19: `--lighting restir` and `--gi ddgi` with `--rt on` (`:1371-1372`), GI with a non-legacy lighting mode (`:1424-1425`),
  environment 0.5 with reflections off and `--lighting-denoise custom` (`:1391`): accepted).

## Reference
CPU evaluation in the engine (`--debug-decals`): (a) the exact per-pixel coverage of each box by pixel-centre rays in double precision,
written from the specification (not from `decal_math.h`); (b) the same header evaluated on the CPU, compared outside the one-tile
margin band only (R23). No noise. Modelled approximation: bounding rectangle, not the exact footprint; the excess is reported as `set
bits / covered tiles` on `decal-mask-64` (information). Independent validation: `decal-mask-near` / `-behind` have known answers
(all / none), and the corruption control.

## Gates (frozen before measurement; ids from decisions/12)
No decision-12 gate names the mask; its correctness is gated through DEC-2 and DEC-3 in 38b1. Ticket acceptance:
- [x] `--debug-decals 1`: every frame PASS (0 missing bits against the exact per-pixel coverage; GPU == CPU twin on every tile outside
      the one-tile margin band; counter consistent) on `decal-mask-64` (both resolutions, `--resize-every 20`, `--render-scale 0.75`),
      `decal-mask-near`, `decal-mask-behind`, `decal-mask-appear` — negative control: `--debug-decals-corrupt mask` on `decal-mask-64`,
      expected FAIL lines with `outside-band O > 0` and exit 1 (every 7th non-zero tile loses a bit; at 1280x720 each footprint is about
      6 x 6 tiles, so most of those tiles are interior tiles of their rectangle, outside the band, where the CPU twin still has the bit).
      The `band` count of every PASS run is published (expected 0 or a few tiles; it is information, R23).
- [x] `decal-mask-near`: `decals.tiles_touched_last == tilesX * tilesY`; `decal-mask-behind`: `tiles_touched_last == 0`.
- [x] Activation without `--pipeline-sync` (M1 above): no crash, exit 0, 0 validation lines, `deferred_frames_total >= 1`, pass present
      at the end, self-check PASS on every present frame.
- [x] Budget (decision 13, verbatim from the row "Decals, 64 decals covering 25 % of the screen"): "tile mask <= 0.05 ms; <= 1 MiB",
      on `cost-decals` at 1920x1080 with the band tool's rotation (directive R24: 5 replicas, order reversed every replica, one quiet-gate
      window; arms `cost-decals/bg=1` and `cost-decals`): statistic = median over the replicas of the per-replica p50 of the pass "Decal
      tile mask" (absent in A by construction); the per-replica minimum of the pass is published next to it; memory = B minus A of the
      Other category in `memory.categories` (`bytes_max`). This is the ticket's own measurement of decision 13's estimate; 45 measures the
      row of record on the final tree.
- [x] API + shader validation clean (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`) on `decal-mask-64`.
- [x] `GPU allocations` during measured frames: 0 (also on `decal-mask-appear` and with `--render-scale 0.75`).
- [x] Report fields present and equal to the CPU table (`count_last`, `dropped_last`, `rejected_last`).
- [x] Doctest of `decalMaskWords` (values above).

## Feasibility
(a) is strict and holds by construction: the rectangle bounds the projection of all eight corners and is padded by one pixel (36), and
36's doctest 5 shows 0 misses on 2 000 boxes x cameras; a GPU rounding difference at a rectangle edge moves the edge by at most one
tile, and the padding keeps the covered pixel centres inside. (b) cannot fail by construction at a decision boundary: the rectangle edge
is `floor` of a quotient (division by w), which the GPU may evaluate with a different rounding (`cull_math.h:31-42`), so a straddling
edge flips by one tile, which is exactly the margin band; outside the band both sides test integers against the same row. Budget:
8160 tile threads x 64 integer rectangle tests + 64 x 8 projections; estimate 0.02-0.04 ms. Declared risk (review round 2 m17): a small
separate compute encoder sits in either a ~6-15 us or a ~60 us state (CLAUDE.md, OPT-0 traps); in the slow state the p50 approaches
or exceeds 0.05 ms. The budget is judged on the p50 that decision 13 names; the per-replica minima are published so that a miss caused
by the encoder state is visible, and a miss goes to the owner with the fallback below (never a changed statistic).

## Identity
New data only. Existing images: 0 px (pass absent). Resolve module: not involved.

## Determinism
Bit-reproducible per binary and size (integer rectangles from contraction-free maths; the counter is a sum, order independent); the
GPU-CPU agreement is bounded by the margin band, not asserted bit for bit (R23).

## Cost
Estimate above; measured with `--no-vsync --gpu-timing-serial`, per-pass time "Decal tile mask". Memory at 1080p: masks 120 x 68 x 8 B
= 65 KiB per frame slot (x 3 slots) + scratch 1 KiB + counter + readback (debug only): < 0.3 MiB of the 1 MiB budget; rows (8 KiB) and
the frame block (80 B) live in the upload ring. D2 band: N/A by construction (pass absent on Sponza, no `decal_*` pipeline requested,
no shader Sponza runs changes); proof: the D2 `PIPELINES` line has the base request and hit counts, 0 misses, and `tools/f16_exact.sh`
gives 5 PFM byte-identical to `build/f16-baseline/exact` (the metallib bytes change by the new kernels, so the archive is rebuilt from
the updated script). Struct growth: none here (`FrameConstants` 192 -> 200 B is 02's, flagged there).

## Commands (one GPU process at a time under `/tmp/phosphor-gpu-verification.lock`; a busy lock means wait, never kill)
```
cmake --build build/release -j 8 && ctest --test-dir build/release -R "decal" --output-on-failure            # ~2 min, no GPU
F16="uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --out build/f16-check"
$F16 --run --expect green --only decal-mask-64 --only decal-mask-64-1080 --only decal-mask-near --only decal-mask-behind --only decal-mask-appear   # ~2 min GPU
$F16 --run --expect green --only decal-mask-64-apple9 --only decal-mask-64-async --only decal-mask-64-transients \
     --only decal-mask-64-temporal --only decal-mask-64-resize --only decal-mask-64-scale                                  # ~2 min GPU
$F16 --run --expect red   --only decal-mask-64-corrupt       # control: must FAIL (runner exit 3 if it does not)
# activation without --pipeline-sync (M1; not a runner key: the runner always adds --pipeline-sync), ~20 s
MTL_DEBUG_LAYER=1 python3 tools/gpu_lock.py build/release/phosphor --scene procedural --bench 2 --material-scenario decal-mask-appear \
  --render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi off --reflections off --ao off \
  --lighting-denoise off --resolution 1280x720 --warmup 64 --frames 64 --fixed-timestep --no-ui --no-vsync --no-pipeline-archive \
  --debug-decals 1 --report build/f16-t37/appear-nosync.json
jq '.decals.deferred_frames_total, .decals.check_failures, [.passes[].name] | index("Decal tile mask")' build/f16-t37/appear-nosync.json
# budget (R24): the band tool's rotation on the cost rig (01a's --scene-args / --statistic p50 / --pass, all defined by 01a), ~12 min, quiet window
python3 -I tools/f16_band.py run --out build/f16-band/t37-cost --scene-args build/f16-args/cost-decals.args --statistic p50 --pass "Decal tile mask" \
  --arm bg=build/release/phosphor,--material-scenario,cost-decals/bg=1 --arm decals=build/release/phosphor,--material-scenario,cost-decals
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 python3 tools/gpu_lock.py build/release/phosphor <decal-mask-64 command of the runner plan> --no-pipeline-archive   # ~20 s
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base   # 0 px, ~3 min; again with EXTRA_ARGS=--debug-async-compute / --debug-graph-transients
python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t37 && for f in build/f16-baseline/exact/*.pfm; do cmp $f build/f16-exact/t37/${f:t}; done   # ~2 min
python3 tools/gpu_lock.py tools/archive_check.sh build/release build/reference-f16-base && python3 tools/gpu_lock.py tools/hitch_check.sh build/release   # ~10 min
python3 tools/battery_pause.py --rest 120 --low 40 --high 60                             # between blocks
```
The runner keys above are registered by this ticket in `tools/f16_check.py` (verdict = the `DECALS check` lines and the report
fields; `-corrupt` with `--expect red`); every runner capture uses `--pipeline-sync` (the runner adds it and checks
`fallbackDraws == 0`). Cost runs are never runner keys and never single runs (R24). Every command line above was checked against the
refusal rules of `src/core/launch_options.cpp` (R19): mode U has no lighting flag, so `--upscaler temporal` is accepted (`:1360`) and
the `--material-scenario` environment rule holds with environment 0 (`:1391`). GPU total about 40 min with validation, the budget
rotation and regressions.

## Timebox and fallback
One to one and a half agent-days (review round 2 m16: new shader file, pass class with presence and readback, CPU self-check with
double-precision coverage, 7 rigs, archive update, ~40 min GPU). Not split in this round (no directive names a split; see Proposed
additions). If the pass exceeds 0.05 ms after one optimisation round: record the number with the per-replica minima, mark the budget
item partial and return it to the owner with the alternative "masks of free decals built on the CPU and uploaded with the frame ring
(65 KiB)", which changes the pass table of the spec and is therefore not adopted silently.

## Effect on existing checks
`visual_check`, F13/F14 corpus, `f15_check`, Sponza D2, scenes without decals: no decal pass, no decal descriptor requested, 0 px.
Proof: the regressions above + `tests/test_pipeline_script` + the archive diff showing only the two added descriptors. The F13/F14
corpus and `f15_check` are not re-run by this ticket (no shader they run changes; their evidence of record is 46 rows 8-9).

## Out of this ticket
Consumers and `DECALS`: 38b1, 38c. "Decal rows" for attached decals: 41. D2 band and phase budgets: 45. Runtime-activation hitch: 38c.

## Proposed additions (for the planner)
- None. (The pass-level statistic `--pass NAME` is 01a's, "Round 2 late addition"; the split point is named in the Status line,
  directive S14.)

## Round 1 changes
- m1: the stale "not in 02 / amendment of 02" text removed; `GPUDecalFrame` (80 B) and `FrameConstants::decalFrame` are 02's, with
  02's field names; the ray basis follows 02 (`ray00` = ray of pixel centre (0, 0), `ray(x, y) = ray00 + x rayDx + y rayDy`, review m2).
- M3, N15: the control kind `mask`, `--debug-decals N` and the report fields (`dropped_last`, `rejected_last`, ...) come from 03; the
  former "proposed additions" are now 03's.
- M4, N17: blocked by 01, 02, 03, 04, 36, each with its reason.
- m13: tile grid per frame from the render area, capacity from the backing size, recomputation at graph recompile, `--resize-every`
  and `--render-scale` cases and the `decalMaskWords` doctest.
- m5: one budget rig, `cost-decals`, frozen here with 45's room, camera and command; `decal-cost-64` removed; footprints changed to
  120 x 67.5 px because the 90 x 90 px grid does not fit the visible wall (reported to the planner for ticket 45).
- m16: the separate spec pass "Decal rows" (41) feeds this pass when present; this pass reads the uploaded rows otherwise.
- N2: forced Apple9 judged by the self-check (no preset-dependent pass, no image).
- `decal-appear` of this ticket renamed `decal-mask-appear` (38b1 owns `decal-appear`).

## Round 2 changes
- Review round 2 M1 / directive R20: presence requires `isFinal(decal_rects) && isFinal(decal_tile_mask)` (from 38b1 the full
  readiness); until then the pass is absent, `decalFrame` = 0 and `decals.deferred_frames_total` counts the frame; graph key flips with
  readiness; the activation case runs without `--pipeline-sync` (and with `--no-pipeline-archive`) and must not crash.
- Review round 2 M4 / directive R23: bit equality GPU == CPU replaced by (a) superset of the exact per-pixel coverage (strict, 0
  missing bits) and (b) equality with the CPU twin outside a one-tile margin band at rectangle borders; band count published;
  feasibility rewritten (no "padding removes the boundary" claim); the control's expected failure is the outside-band count.
- Review round 2 m17: the readback is the named Blit pass "Decal mask snapshot" with its accesses; the budget statistic is the
  per-replica pass p50 with the minima published, and the bimodal small-encoder risk is accepted explicitly in Feasibility and the
  fallback.
- Review round 2 m4 / directive R24: the budget is measured with the band tool's rotation (5 replicas, `/bg=1` A arm), never a single
  run or a runner key; it uses 01a's `--scene-args` / `--statistic p50`, and the pass-level `--pass` option is requested from 01a.
- Review round 2 m16: re-estimated at 1-1.5 agent-days (not split).
- Directive R4 / R6: Blocked by names 01a (lock, quiet gate, band rotation) and 01b (base references) separately.
- Directive R19: every command checked against `src/core/launch_options.cpp` (`:1360`, `:1371-1372`, `:1391`, `:1424-1425`); `inactive_reason`
  values are 03's (`"tile resolve"`, `"adaptive shading"`, R27). Directive R26: activation hitch through 04's generic script (38c).

## Round 3 changes
- Review round 3 m1 / directive S13 (one ray-basis writer): this ticket writes `ray00`, `rayDx`, `rayDy` and `mipScale` through the new
  portable `decalRayBasis` (`src/renderer/decal_scene.h`; NDC depth 0 is the plane at infinity of the reverse-Z infinite projection,
  so the basis is linear in the pixel indices); 39 only reads the fields and pins the function by doctest. `decalMaskWords` moves to
  the same portable header so its doctest builds on Linux.
- Review round 3 m7: the cost-argument file holds no binary (the `<binary>` token is removed; each arm carries it); `--pass` is cited as
  01a's option (its round-2 late addition), and the stale request under Proposed additions is removed.
- Review round 3 m8 / directive S13: Blocks = the reverse of the Blocked-by lines (38b1, 39, 41, 45, 46); 38c reaches the mask through
  38b1.
- Directive S14: the 1–1.5-day size is argued in the Status line, split point 37a / 37b named.
- Checklist re-run: (2) file:line re-verified (`feature_pipelines.h:50`, `visibility_renderer.cpp:220`, `pipeline_cache.cpp:467-478,
  788-790`, `engine.cpp:1515,1577,1608,1648-1660,1753,1873,2372,2398-2406,2476`, `render_graph.cpp:423-448`,
  `direct_lighting_passes.cpp:265`); (11) every command re-checked against `src/core/launch_options.cpp` (`:1360`, `:1371-1372`,
  `:1391`, `:1424-1425`; R19); (13) Blocked by unchanged (36, 02, 03, 04, 01a, 01b, each with its reason).

## Wave 4 notes (planner, 2026-11-24)
- W4-R4: `renderer/cull_math.h:51` and `renderer/transform_math.h:29` both define `PHOSPHOR_FP_STRICT` without a guard and with
  different MSL bodies; `decal_math.h` (36) uses cull_math's. If a shader of this ticket includes `decal_math.h` together with
  `transform_math.h`, the brief must give one guarded definition first (never a weakened warning; new-file `-Werror`).
- W4-R9: `decals.rejected_last` also counts `NoTransform` (03's row).
