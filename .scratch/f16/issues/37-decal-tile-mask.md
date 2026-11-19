# 37: Decal tile mask pass
Roadmap: F16.4   Blocked by: 36 — decal table (`extractDecals`) and `decal_math.h` (`decalTileRect`); 02 — `GPUDecal`, `GPUDecalFrame`
(80 B), `FrameConstants::decalFrame` (192 -> 200 B), `DECAL_TILE`, `DECAL_MASK_WORDS`, `DECAL_MAX`; 03 — `--decals`, `--debug-decals N`,
`--debug-decals-corrupt mask`, report object `decals` (`count_last`, `tiles_touched_last`, `dropped_last`, `rejected_last`, `checks`,
`check_failures`) and `memory.categories`; 04 — bench class `TransparencyValidation` (the rigs below are added to it) and
`tools/f16_check.py` (keys and runner); 01 — `tools/gpu_lock.py`, `tools/quiet_gate.py`, the base references
`build/reference-f16-base` and `tools/f16_exact.sh` + `build/f16-baseline/exact` used by the identity proof
Blocks: 38b1, 38c (consumers of the mask), 41 (adds the separate "Decal rows" pass that this pass then reads), 45 (row 8, rig `cost-decals`)
Status: ready (round 1 corrected)

Objective: while the scene has at least one decal row and `--decals on`, a compute pass "Decal tile mask" writes one 64-bit mask per
16x16 tile of the render area, bit i set when row i's projected box may cover the tile; the masks equal the CPU evaluation of the same
header bit for bit and contain the exact coverage, at every render size the frame takes (resize, render scale). Without decals the
pass, its buffers and its pipelines do not exist.

## Contracts touched
- New `shaders/decals.metal` (base module, includes `renderer/decal_math.h`: first MSL compilation of that header):
  `kernel decal_rects` (<= `DECAL_MAX` threads: eight corners of each row through the frame's view-projection -> `decalTileRect` -> one
  tile rectangle per row, 16 B, in a 1 KiB scratch buffer) and `kernel decal_tile_mask` (one thread per tile of the frame's
  `tilesX x tilesY` grid: `for (i = 0; i < min(count, DECAL_MAX); ++i)` integer rectangle tests -> two `uint` words per tile at
  `masks[2 * (ty * tilesX + tx)]`, low word = rows 0-31; one atomic add into a counter word when the mask is non-zero). Hard loop
  bounds; no threadgroup waits. Under `--debug-decals-corrupt mask` (frame-block flag bit, set by the host) the kernel clears the
  lowest set bit of every 7th non-zero tile (the control below).
- New `src/platform/metal/decal_passes.h/.cpp`: `DecalPasses::prepareFrame` writes the rows and the frame block through
  `context.frameUploads()` (the pattern of `src/platform/metal/scene_renderer.cpp:215-238`); masks, scratch, counter and the readback
  buffer of `--debug-decals` through `context.memory()` (category Other), allocated at scene load when the scene declares a decal,
  else at first activation, as a counted structure change, never per frame; `addToGraph`, `masksRef()`, `frameAddress()` (0 when
  absent), `version()`.
- `GPUDecalFrame` (02, field names and offsets as frozen there; nothing added here): `decals` (0) = GPU address of this frame's rows
  (upload ring; from ticket 41 the output of "Decal rows" when that pass is present), `tileMasks` (8) = this slot's mask buffer,
  `count` (16), `tilesX` (20), `tilesY` (24), `flags` (28) (bit 0 = corrupt-mask control), `rayDx` (32), `mipScale` (44), `rayDy` (48),
  `width` (60), `ray00` (64) = the unnormalised camera ray of pixel centre (0, 0), `height` (76). This ticket writes every field:
  the ray basis from the inverse of `FrameConstants::viewProjection` at the render size (`ray(x, y) = ray00 + x rayDx + y rayDy` for
  pixel indices x, y: pixel centres, no further half pixel), `mipScale` = `exp2(mipBias)` of the frame (1 without temporal upscale);
  ticket 39 is the first reader of the ray basis and `mipScale`.
- `FrameConstants::decalFrame` (02, `src/renderer/gpu_types.h:515` assert becomes 200): the frame block's GPU address, 0 without
  decals, set in the `FrameConstants` built at `src/app/engine.cpp:1648-1660` and copied by `SceneRenderer::prepareFrame`
  (`scene_renderer.cpp:231-235`). The view-projection is `FrameConstants::viewProjection`, the jittered matrix that rasterised the
  visibility buffer and that the resolve uses (`shaders/visibility_resolve.metal:145`), so jitter is covered.
- `src/app/engine.cpp`: `extractDecals` next to `extractLights` (`:1515`) only when `options_.decals`; pass declared in
  `declareFrameGraph` (`:2372`) after the scene passes (`renderer_->addPassesToGraph`, `:2398-2404`: "Scene transforms" precedes it,
  which 41 needs) and before `rt_->addPassesToGraph` (`:2406`) and the geometry (`:2410`). `GraphKey` (`src/app/engine.h:293-316`)
  gains `u64 decalResources = decals_->version()`; the version flips with presence (count 0 <-> > 0 or `--decals`) and with a mask
  capacity change (below), never with the row count alone. Presence also requires that neither `--tile-resolve` nor
  `--adaptive-shading` is set (directive N3, rule owned by 38b1: decals are not applied there and `decals.inactive_reason` says why);
  under either flag `DecalPasses` is not created, `decalFrame` stays 0 and this pass is absent (no launch refusal).
- Render size, resize and render scale (review m13): the frame's tile grid is `tilesX = ceil(renderWidth / 16)`,
  `tilesY = ceil(renderHeight / 16)` of the render area of that frame (`renderWidth`, `renderHeight` passed to the scene and linear
  capture at `engine.cpp:1753`, `:1873`; render scale and dynamic resolution change them without a graph recompile), written per frame
  into the frame block and the dispatch size. Capacity of each slot's mask buffer: `decalMaskWords(backingWidth, backingHeight) =
  2 x ceil(backingWidth / 16) x ceil(backingHeight / 16)` words, the backing being `renderBackingWidth_ x renderBackingHeight_`
  (`engine.cpp:1608`), the largest render area of the drawable size. A drawable resize changes `GraphKey::width/height` (graph
  recompile); `DecalPasses` then re-sizes its buffers only if the capacity grows (counted structure change, `version()` flips); a render
  size inside the capacity reuses them. `decalMaskWords` lives in `decal_passes.h` as a pure function with a doctest
  (`tests/test_decal_scene.cpp`: 1280x720 -> 7200 words, 1920x1080 -> 16320, 1x1 -> 2, 1281x721 -> 81 x 46 x 2 = 7452).
- Function constant: none (`DECALS` belongs to the consumers; this pass is absent, not specialised).
- Pipeline descriptors: 2 compute, `decal_rects` and `decal_tile_mask`, no constants, requested through `PipelineCache` at first
  activation (never at startup: the request list of every existing scene is unchanged). Targeted archive update: run `decal-mask-64`
  with `--harvest-pipelines RAW`, normalise as `tools/harvest_pipelines.sh`, then `tools/filter_pipeline_harvest.py RAW --constant 29
  --function decal_rects --function decal_tile_mask --skip-present shaders/pipelines.mtl4-json --output KEPT` (the `--function`
  switch already exists, `tools/filter_pipeline_harvest.py:108`; no pipeline of this rig carries constant 29), merge with
  `tools/merge_pipeline_harvests.py`, `jq -S`. Expected growth: +2 descriptors (phase budget 2663 -> <= 2876).
- Graph pass "Decal tile mask" (compute): writes "Decal tile masks" (buffer, `ImportPerFrame`) and "Decal counters" (buffer,
  `ImportPerFrame | ImportOutput`, which keeps the pass alive before 38b1 adds readers: culling rule
  `src/rendergraph/render_graph.cpp:423-448`) at `StageDispatch`; rows and frame block are upload-ring memory (not graph resources) in
  this ticket. The two dispatches are chained by an encoder barrier Dispatch -> Dispatch (the F5 scene-pass rule). Consumers order
  themselves at Dispatch (38b1) and at Fragment (38c: legal on the consumer side of a queue barrier, no producer inside a render encoder).
  Spec pass table (`spec.md:450-451`): when ticket 41 adds the separate compute pass "Decal rows" (present only with an attached
  decal), this pass reads its output at `StageDispatch` instead of the uploaded rows; nothing else changes here.
- Report schema 13 (field names from 03): `decals.count_last` (rows uploaded), `decals.tiles_touched_last` (counter of the last
  completed frame, read back from the counter word), `decals.dropped_last`, `decals.rejected_last` (from `DecalTable`),
  `decals.checks`, `decals.check_failures`; `memory.categories` shows the decal buffers under Other.
- Self-check `--debug-decals N` (03; pattern `--debug-gpu-scene N`): every N frames the masks are copied to the shared readback buffer;
  the CPU recomputes them with `decal_math.h` (expected equal bit for bit: same header, contraction off) and tests them against exact
  per-tile coverage by double-precision box clipping; line `DECALS check frame F | PASS|FAIL`, exit 1 on FAIL. Control
  `--debug-decals-corrupt mask` (03, N15) must FAIL.
- Consumers of the changed data: none until 38b1; the mask and the frame block are new data.

## F16 path matrix
- meshlet | indexed overflow: N/A — the pass does not depend on the geometry path (its consumers do: 38b1, 38c).
- forced Apple9 (N2): no preset-dependent pass is involved (the pass reads only the view-projection and the rows), so the evidence is
  the self-check itself: `decal-mask-64` with `--force-family apple9 --pipeline-sync --debug-decals 1`: every frame PASS,
  `fallbackDraws == 0`, `hardware.effective_capabilities == apple9`; no image exists to compare.
- `--rt on/off`: N/A — no ray-tracing input or output.
- reconstruction: masks are at render resolution. Tests: 1280x720 and 1920x1080 native; `--post --upscaler temporal` (unlit
  visibility path, jittered projection) with `--debug-decals 1`: PASS. Reactive mask: N/A (nothing shaded here). MetalFX denoised:
  N/A (excluded from F16, owner B3).
- render size: `decal-mask-64` with `--resize-every 20` (graph recompiles, capacity re-check) and with `--post --upscaler native --render-scale 0.75` (the scale applies only with `--post`, `src/app/engine.cpp:1577`)
  (render area 960x540 inside a 1280x720 backing), each with `--debug-decals 1`: every frame PASS (review m13).
- fog / atmosphere / clouds: N/A — no shading.
- mirrored instances: N/A — world-space boxes; mirrored boxes are covered by doctest 4 of ticket 36.
- runtime activation: scenario `decal-mask-appear` (no decal for frames 0-59, one from frame 60): report shows the pass absent before,
  one graph compile at frame 60, the pass present after; the allocation is counted as a structure change, 0 GPU allocations in the
  measured frames 64-127 (`--warmup 64 --frames 64`). The hitch rule of runtime activation is ticket 38c's (decal toggle through
  22's `tools/f16_activation_check.sh`).
- partial render: N/A — compute only.
- async-compute and graph-transients: `decal-mask-64` with `--debug-async-compute` and with `--debug-graph-transients`, each with
  `--debug-decals 1`: both self-checks green. Split encoding: N/A (acts only on the indexed Forward pass, `src/app/engine.cpp:2476`).
- scenes without the feature: pass absent from the report's pass list on every bench of `visual_check` and on Sponza D2;
  `decals.count_last == 0`; 0 px.

## Fixture (rigs added to `TransparencyValidation` of ticket 04, selected with `--bench 2 --material-scenario NAME`; names frozen here)
Mask rigs: floor y = 0, x,z in [-4, 4] (32 x 32 quads), base colour (0.5, 0.5, 0.5), roughness 0.8, no texture; no light;
environment 0 (accepted with every lighting flag off: `src/core/launch_options.cpp:1391`); camera position (0, 2.5, 4.0), target
(0, 0, 0), fovY 60 deg, near 0.1. Mode `-unlit` of the lane conventions (`--rt off --shadows off --lighting legacy --gi off
--reflections off --ao off --lighting-denoise off`: the pass does not depend on lighting); `--fixed-timestep`, seed 1, 32 frames.
- `decal-mask-64`: 64 decals, k = 8 j + i (i, j = 0..7): centre ((i - 3.5) 0.9, 0, (j - 3.5) 0.9), size (0.6 + 0.05 (k mod 4), 0.6,
  0.5), rotation R_y(5.625 deg x k) R_x(-90 deg), sort order k, colour channel only, colour (1, 0, 0), opacity 1. 1280x720 and 1920x1080.
- `decal-mask-near`: one decal, centre (0, 2.5, 4.0) (the eye), size (4, 4, 4): rule 2 of 36 (FULL): every tile must carry bit 0.
- `decal-mask-behind`: one decal, centre (0, 2.5, 9.0), size (1, 1, 1): every corner is behind the eye (largest view-axis coordinate
  -3.55 m), rule 1 of 36 (EMPTY): no tile may carry a bit; the pass still runs (count 1).
- `decal-mask-appear`: `decal-mask-64`'s first decal only, created at frame 60.
- `cost-decals` (budget fixture of decision 13's decal row, the ONE rig for 37-41 and 45, review m5): 1920x1080; the room of ticket
  45 (floor y = 0, walls at z = -3 and x = +-6, albedo 0.5, roughness 0.5, sun towards normalize(-0.45, 0.55, 0.70), 3 W/m^2,
  environment 0.5 — accepted with 45's `--lighting-denoise custom`); camera (0, 1, 5) -> (0, 1, 0), fovY 60 deg, near 0.1. At the
  back wall (8 m) one pixel is 9.2376 m / 1080 = 8.5533 mm. 64 decals, k = 8 j + i, centre ((i - 3.5) x 1.2830, 2.81 + (j - 3.5) x
  0.6415, -3.0), size (1.0264, 0.57735, 0.5) (= 120 x 67.5 px, 8100 px each), identity rotation (projects along world z), constant
  parameters with all six channels on: colour (0.8, 0.3, 0.2, 1), roughness 0.3, metallic 0.5, occlusion 0.7, normal (no texture:
  flat), emissive (0.1, 0.1, 0.1), opacity 1, sort order k. Coverage 64 x 8100 = 518 400 px = 25.0 % of the screen; every box lies
  on the wall above the floor (lowest box edge y = 0.276 m, highest 5.344 m < 5.62 m, the top of the visible wall; |x| <= 5.003 m < 6)
  and touches no other surface. A arm `cost-decals/bg=1` = the same rig without the 64 decal entities (decision 13's `/bg` twin).
  Command = ticket 45's common command (`--rt on --shadows rt --lighting restir --gi ddgi --gi-grid 16x8x16 --gi-rays 64
  --reflections off --ao off --lighting-denoise custom --fog on --post --upscaler native --resolution 1920x1080 --frames 256
  --warmup 384 --fixed-timestep --offscreen --no-ui --no-vsync --gpu-timing-serial --pipeline-sync`). Note: the 8 x 8 grid of
  90 x 90 px footprints first written in 45 does not fit (720 px of rows against 657 px of wall visible above the floor); same area,
  120 x 67.5 px footprints.

## Reference
CPU evaluation in the engine (`--debug-decals`): (a) the same header (bit equality), (b) exact coverage by clipping each box against
the tile frustum in double precision, written from the specification in `decal_passes.cpp`'s check, not from `decal_math.h`.
No noise. Modelled approximation: bounding rectangle, not the exact footprint; the excess is reported as
`set bits / exact bits` on `decal-mask-64` (information). Independent validation: `decal-mask-near` / `-behind` have known answers
(all / none), and the corruption control.

## Gates (frozen before measurement; ids from decisions/12)
No decision-12 gate names the mask; its correctness is gated through DEC-2 and DEC-3 in 38b1. Ticket acceptance:
- [ ] `--debug-decals 1`: every frame PASS on `decal-mask-64` (both resolutions, `--resize-every 20`, `--render-scale 0.75`),
      `decal-mask-near`, `decal-mask-behind`, `decal-mask-appear` (GPU == CPU bit for bit; superset of exact coverage, 0 missing bits)
      — negative control: `--debug-decals-corrupt mask` on `decal-mask-64`, expected FAIL lines and exit 1 (every 7th non-zero tile
      loses a bit that the exact coverage needs, since each tile it touches is covered by the decal of that bit or by the rectangle
      padding: the CPU equality fails on the first such tile regardless).
- [ ] `decal-mask-near`: `decals.tiles_touched_last == tilesX * tilesY`; `decal-mask-behind`: `tiles_touched_last == 0`.
- [ ] Budget (decision 13, verbatim from the row "Decals, 64 decals covering 25 % of the screen"): "tile mask <= 0.05 ms; <= 1 MiB",
      on `cost-decals` at 1920x1080: p50 of the pass "Decal tile mask" (256 frames, quiet window); memory = B minus A of
      `rendering.engine_resource_bytes_last` (`src/diagnostics/bench_report.cpp:340`) and of the Other category in `memory.categories`.
- [ ] API + shader validation clean (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`) on `decal-mask-64`.
- [ ] `GPU allocations` during measured frames: 0 (also on `decal-mask-appear` and with `--render-scale 0.75`).
- [ ] Report fields present and equal to the CPU table (`count_last`, `dropped_last`, `rejected_last`).
- [ ] Doctest of `decalMaskWords` (values above).

## Feasibility
Equality (a): the kernel and the CPU run one header with contraction off; the F5/F6 culling checks rely on the same property; integer
rectangles are compared, and a rectangle edge that the GPU's reassociation could move sits on a pixel boundary inside the one-pixel
padding of 36, so the CPU check compares rectangles, not floats at a decision boundary (the rule of `cull_math.h:35-42`): if a GPU
rectangle ever differs from the CPU one the check reports which row and by how much (a defect to explain, not a tolerance). Budget:
8160 tile threads x 64 integer rectangle tests + 64 x 8 projections; estimate 0.02-0.04 ms, at risk from the measured bimodal cost
of small encoders (compare per-round minima, CLAUDE.md OPT-0 traps).

## Identity
New data only. Existing images: 0 px (pass absent). Resolve module: not involved.

## Determinism
Bit-reproducible (integer rectangles from contraction-free maths; the counter is a sum, order independent).

## Cost
Estimate above; measured with `--no-vsync --gpu-timing-serial`, per-pass time "Decal tile mask", p50 of 256 frames, on a quiet machine.
Memory at 1080p: masks 120 x 68 x 8 B = 65 KiB per frame slot (x 3 slots) + scratch 1 KiB + counter + readback (debug only): < 0.3 MiB
of the 1 MiB budget; rows (8 KiB) and the frame block (80 B) live in the upload ring. D2 band: N/A by construction (pass absent on
Sponza, no shader Sponza runs changes); proof: the D2 `PIPELINES` line has the base request and hit counts, 0 misses, and
`tools/f16_exact.sh` gives 5 PFM byte-identical to `build/f16-baseline/exact` (the metallib bytes change by the new kernels, so the
archive is rebuilt from the updated script). Struct growth: none here (`FrameConstants` 192 -> 200 B is 02's, flagged there).

## Commands (one GPU process at a time under `/tmp/phosphor-gpu-verification.lock`; a busy lock means wait, never kill)
```
cmake --build build/release -j 8 && ctest --test-dir build/release -R "decal" --output-on-failure            # ~2 min, no GPU
F16="uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --out build/f16-check"
$F16 --run --expect green --only decal-mask-64 --only decal-mask-64-1080 --only decal-mask-near --only decal-mask-behind --only decal-mask-appear   # ~2 min GPU
$F16 --run --expect green --only decal-mask-64-apple9 --only decal-mask-64-async --only decal-mask-64-transients \
     --only decal-mask-64-temporal --only decal-mask-64-resize --only decal-mask-64-scale                                  # ~2 min GPU
$F16 --run --expect red   --only decal-mask-64-corrupt       # control: must FAIL (runner exit 3 if it does not)
python3 tools/quiet_gate.py --tag build/f16-t37/cost.json -- python3 tools/gpu_lock.py sh -c \
  'for A in cost-decals/bg=1 cost-decals; do build/release/phosphor --scene procedural --bench 2 --material-scenario $A <ticket 45 common command> --report build/f16-t37/$A.json; done'   # ~2 min, quiet window
jq '.passes[] | select(.name=="Decal tile mask") | .gpu_ms.p50' build/f16-t37/cost-decals.json
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 python3 tools/gpu_lock.py build/release/phosphor <decal-mask-64 command of the runner plan> --no-pipeline-archive   # ~20 s
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base   # 0 px, ~3 min; again with EXTRA_ARGS=--debug-async-compute / --debug-graph-transients
python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t37 && for f in build/f16-baseline/exact/*.pfm; do cmp $f build/f16-exact/t37/${f:t}; done   # ~2 min
python3 tools/gpu_lock.py tools/archive_check.sh build/release build/reference-f16-base && python3 tools/gpu_lock.py tools/hitch_check.sh build/release   # ~10 min
python3 tools/battery_pause.py --rest 120 --low 40 --high 60                             # between blocks
```
The runner keys above are registered by this ticket in `tools/f16_check.py` (verdict = the `DECALS check` lines and the report
fields; `-corrupt` with `--expect red`); every capture uses `--pipeline-sync` (the runner adds it and checks `fallbackDraws == 0`).
The cost runs are not runner keys (the `cost-` prefix is excluded, ticket 45). GPU total about 25 min with validation and regressions.

## Timebox and fallback
Half a day. If the pass exceeds 0.05 ms after one optimisation round: record the number, mark the budget item partial and return it to
the owner with the alternative "masks of free decals built on the CPU and uploaded with the frame ring (65 KiB)", which changes the
pass table of the spec and is therefore not adopted silently.

## Effect on existing checks
`visual_check`, F13/F14 corpus, `f15_check`, Sponza D2, scenes without decals: no decal pass, no decal descriptor requested, 0 px.
Proof: the regressions above + `tests/test_pipeline_script` + the archive diff showing only the two added descriptors.

## Out of this ticket
Consumers and `DECALS`: 38b1, 38c. "Decal rows" for attached decals: 41. D2 band and phase budgets: 45. Runtime-activation hitch: 38c.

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
- Line citations re-verified: `engine.cpp:1515,1608,1648-1660,1753,1873,2372,2398-2406,2410,2476`, `engine.h:293-316`,
  `scene_renderer.cpp:215-238`, `gpu_types.h:515`, `visibility_resolve.metal:145`, `render_graph.cpp:423-448`,
  `filter_pipeline_harvest.py:108`, `launch_options.cpp:1391`, `bench_report.cpp:340`.
