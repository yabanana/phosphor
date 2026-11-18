# 37: Decal tile mask pass
Roadmap: F16.4   Blocked by: 36 — table and `decal_math.h`; 02 — `GPUDecal` and the mask constants, PLUS an amendment of 02 for the
decal frame block and its address in `FrameConstants` (not frozen there: finding); 03 — `--decals on|off`, report object `decals`
(the index lists 36 only: finding)
Blocks: 38b, 38c (consumers of the mask), 41 (adds the row-resolve step to this pass)
Status: ready once 36, 02, 03 land

Objective: while the scene has at least one decal row and `--decals on`, a compute pass "Decal tile mask" writes one 64-bit mask per
16x16 tile of the render area, bit i set when row i's projected box may cover the tile; the masks equal the CPU evaluation of the same
header bit for bit and contain the exact coverage. Without decals the pass, its buffers and its pipelines do not exist.

## Contracts touched
- New `shaders/decals.metal` (base module, includes `renderer/decal_math.h`: first MSL compilation of that header):
  `kernel decal_rects` (<= 64 threads: eight corners of each row through the frame's view-projection -> one tile rectangle per row,
  16 B, in a 1 KiB scratch) and `kernel decal_tile_mask` (one thread per tile: `for (i = 0; i < min(count, DECAL_MAX); ++i)` integer
  rectangle tests -> two `uint` words per tile at `masks[2 * (ty * tilesX + tx)]`, low word = rows 0-31; one atomic add into a
  counter word when the mask is non-zero). Hard loop bounds; no threadgroup waits.
- New `src/platform/metal/decal_passes.h/.cpp`: `DecalPasses::prepareFrame` (rows and the frame block through
  `context.frameUploads()`, the pattern of `src/platform/metal/scene_renderer.cpp:215-238`; mask / scratch / counter / readback buffers
  through `context.memory()`, category Other, allocated at scene load when the scene declares a decal, else at first activation as a
  counted structure change, never per frame), `addToGraph`, `masksRef()`, `frameAddress()` (0 when absent), `version()`.
- `src/app/engine.cpp`: `extractDecals` next to `extractLights` (`:1515`) only when `options_.decals`; the frame-block address into
  the `FrameConstants` built at `:1648-1658` (copied by `SceneRenderer::prepareFrame`, `scene_renderer.cpp:232-235`); pass declared in
  `declareFrameGraph` (`:2372`) after the scene passes (`:2400`: "Scene transforms" must precede it for 41) and before the geometry
  (`:2410`). `GraphKey` (`src/app/engine.h:293-316`) gains `u64 decalResources = decals_->version()` (flips with presence and capacity).
- Structs (02, not redefined): `GPUDecal`, `DECAL_TILE = 16`, `DECAL_MASK_WORDS = 2`, `DECAL_MAX = 64`. NOT in 02 as written, so this
  ticket stops and returns to 02 for them (02's own rule): one 8-byte GPU address `FrameConstants::decalFrame` (192 -> 200 B, assert
  at `src/renderer/gpu_types.h:515`) and a per-frame block `GPUDecalFrame` holding row count, tilesX, tilesY, flags, the GPU addresses
  of rows and masks (and, for 39, the pixel-ray basis and the mip scale). The view-projection is `FrameConstants::viewProjection`, the matrix that rasterised the
  visibility buffer and that the resolve inverts (`shaders/visibility_resolve.metal:146`), so jitter is covered.
- Function constant: none (`DECALS` belongs to the consumers; this pass is absent, not specialised).
- Pipeline descriptors: 2 compute, `decal_rects` and `decal_tile_mask`, no constants, requested through `PipelineCache` at first
  activation (never at startup: the request list of every existing scene is unchanged). Targeted archive update: harvest
  `decal-mask-64` with `--harvest-pipelines`, keep the two descriptors by function name, merge with
  `tools/merge_pipeline_harvests.py`, `jq -S`; if `tools/filter_pipeline_harvest.py` only selects by `--constant`, it gains
  `--function NAME` here. Expected growth: +2 descriptors.
- Graph pass "Decal tile mask" (compute): writes "Decal tile masks" (buffer, `ImportPerFrame`) and "Decal counters" (buffer,
  `ImportPerFrame | ImportOutput`, which keeps the pass alive before 38b adds readers: culling rule `render_graph.cpp:423-448`) at
  `StageDispatch`; rows and frame block are upload-ring memory (not graph resources). The two dispatches are chained by an encoder
  barrier Dispatch -> Dispatch (the F5 scene-pass rule). Consumers order themselves at Dispatch (38b) and at Fragment (38c: legal on the
  consumer side of a queue barrier, no producer inside a render encoder).
- Report schema 13 (03): `decals.count_last`, `decals.tiles_touched_last` (counter of the last completed frame), `decals.dropped_last`,
  `decals.rejected_last` (the last two are proposed additions).
- Self-check `--debug-decals N` (proposed addition, pattern `--debug-gpu-scene N`): every N frames the masks are copied to a shared
  buffer; the CPU recomputes them with `decal_math.h` (expected equal bit for bit: same header, contraction off) and tests them against
  exact per-tile coverage by double-precision box clipping; line `DECALS check frame F | PASS|FAIL`, exit 1 on FAIL.
  `--debug-decals-corrupt mask` (the GPU clears the lowest set bit of every 7th tile) must FAIL.
- Consumers of the changed data: none until 38b; the mask is new data.

## F16 path matrix
- meshlet | indexed overflow: N/A — the pass does not depend on the geometry path (its consumers do: 38b, 38c).
- forced Apple9: `decal-mask-64` with `--force-family apple9 --pipeline-sync --debug-decals 1`: PASS lines, `fallbackDraws == 0`.
- `--rt on/off`: N/A — no ray-tracing input or output.
- reconstruction: masks are at render resolution. Tests: 1280x720 and 1920x1080 native; `--upscaler temporal` (unlit visibility path,
  jittered projection) with `--debug-decals 1`: PASS. Reactive mask: N/A (nothing shaded here). MetalFX denoised: N/A (same mask).
- fog / atmosphere / clouds: N/A — no shading.
- mirrored instances: N/A — world-space boxes; mirrored boxes are covered by doctest 4 of ticket 36.
- runtime activation: scenario `decal-appear` (no decal for frames 0-59, one from frame 60): report shows the pass absent before,
  one graph compile at frame 60, the pass present after; allocation counted as a structure change, 0 GPU allocations in the
  measured frames 64-127.
- partial render: N/A — compute only.
- async-compute and graph-transients: `decal-mask-64` with `--debug-async-compute` and with `--debug-graph-transients`, each with
  `--debug-decals 1`: both self-checks green. Split encoding: N/A (acts only on the indexed Forward pass).
- scenes without the feature: pass absent from the report's pass list on every bench of `visual_check` and on Sponza D2;
  `decals.count_last == 0`; 0 px.

## Fixture (rigs added to `TransparencyValidation` of ticket 04, selected with `--bench 2 --material-scenario NAME`; names frozen here)
Camera position (0, 2.5, 4.0), target (0, 0, 0), fovY 60 deg, near 0.1; `--fixed-timestep`, seed 1, 32 frames, no lights needed.
- `decal-mask-64`: floor y = 0, x,z in [-4, 4]; 64 decals, k = 8 j + i (i, j = 0..7): centre ((i - 3.5) 0.9, 0, (j - 3.5) 0.9),
  size (0.6 + 0.05 (k mod 4), 0.6, 0.5), rotation R_y(5.625 deg x k) R_x(-90 deg), sort order k. 1280x720 and 1920x1080.
- `decal-mask-near`: one decal, centre (0, 2.5, 4.0), size (4, 4, 4): every tile must carry bit 0.
- `decal-mask-behind`: one decal, centre (0, 2.5, 9.0), size (1, 1, 1): no tile may carry a bit; the pass still runs (count 1).
- `decal-cost-64` (budget fixture, 1920x1080): wall z = 0, x in [-6, 6], y in [-3.5, 3.5]; camera (0, 0, 5) -> (0, 0, 0), fovY 60 deg;
  64 decals at ((i - 3.5) 0.6, (j - 3.5) 0.6, 0), size (0.481, 0.481, 0.5), identity rotation: 25 % of the screen.

## Reference
CPU evaluation in the engine (`--debug-decals`): (a) the same header (bit equality), (b) exact coverage by clipping each box against
the tile frustum in double precision, written from the specification in `decal_passes.cpp`'s check, not from `decal_math.h`.
No noise. Modelled approximation: bounding rectangle, not the exact footprint; the excess is reported as
`set bits / exact bits` on `decal-mask-64` (information). Independent validation: `decal-mask-near` / `-behind` have known answers
(all / none), and the corruption control.

## Gates (frozen before measurement; ids from decisions/12)
No decision-12 gate names the mask; its correctness is gated through DEC-2 and DEC-3 in 38b. Ticket acceptance:
- [ ] `--debug-decals 1`: every frame PASS on the four fixtures at both resolutions (GPU == CPU bit for bit; superset of exact
      coverage, 0 missing bits) — negative control: `--debug-decals-corrupt mask`, expected FAIL lines and exit 1.
- [ ] `decal-mask-near`: `decals.tiles_touched_last == tilesX * tilesY`; `decal-mask-behind`: `tiles_touched_last == 0`.
- [ ] Budget (decision 13, verbatim): "tile mask <= 0.05 ms; <= 1 MiB" on `decal-cost-64` at 1920x1080.
- [ ] API + shader validation clean (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`) on `decal-mask-64`.
- [ ] `GPU allocations` during measured frames: 0.
- [ ] Report fields present and equal to the CPU table (`count_last`, `dropped_last`, `rejected_last`).

## Feasibility
Equality (a): the kernel and the CPU run one header with contraction off and no fast builtin; the F5/F6 culling checks rely on the
same property. Budget: 8160 tile threads x 64 integer rectangle tests + 64 x 8 projections; estimate 0.02-0.04 ms, at risk from the
measured bimodal cost of small encoders (compare per-round minima).

## Identity
New data only. Existing images: 0 px (pass absent). Resolve module: not involved.

## Determinism
Bit-reproducible (integer rectangles from contraction-free maths; the counter is a sum, order independent).

## Cost
Estimate above; measured with `--no-vsync --gpu-timing-serial`, per-pass time "Decal tile mask", p50 of 256 frames, on a quiet machine.
Memory at 1080p: masks 120 x 68 x 8 B = 65 KiB per frame slot + scratch 1 KiB + rows 8 KiB + readback (debug only): < 0.3 MiB of the
1 MiB budget. D2 band: N/A by construction (pass absent on Sponza; proof: pass list and descriptor identity). Struct growth: none here.

## Commands (one GPU process at a time under `/tmp/phosphor-gpu-verification.lock`; a busy lock means wait, never kill)
```
F16="uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --out build/f16-check"
$F16 --run --expect green --only decal-mask-64 --only decal-mask-near --only decal-mask-behind --only decal-appear   # ~2 min
$F16 --run --expect green --only decal-mask-64-apple9 --only decal-mask-64-async --only decal-mask-64-transients     # ~1 min
$F16 --run --expect red   --only decal-mask-64-corrupt       # control: must FAIL (runner exit 3 if it does not)
$F16 --run --expect green --only decal-cost-64-mask          # 1920x1080, 384 frames, quiet machine, ~1 min
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base   # 0 px, ~3 min; again with EXTRA_ARGS=--debug-async-compute / --debug-graph-transients
python3 tools/gpu_lock.py tools/archive_check.sh build/release build/reference-f16-base && python3 tools/gpu_lock.py tools/hitch_check.sh build/release   # ~10 min
python3 tools/battery_pause.py --rest 120 --low 40 --high 60                             # between blocks
```
Every capture uses `--pipeline-sync` (the runner adds it and checks `fallbackDraws == 0`).

## Timebox and fallback
Half a day. If the pass exceeds 0.05 ms after one optimisation round: record the number, mark the budget item partial and return it to
the owner with the alternative "masks of free decals built on the CPU and uploaded with the frame ring (65 KiB)", which changes the
pass table of the spec and is therefore not adopted silently.

## Effect on existing checks
`visual_check`, F13/F14 corpus, `f15_check`, Sponza D2, scenes without decals: no decal pass, no decal descriptor requested, 0 px.
Proof: the three regressions above + `tests/test_pipeline_script` + the archive diff showing only the two added descriptors.

## Out of this ticket
Consumers and `DECALS`: 38b, 38c. Row resolve for attached decals: 41. D2 band and phase budgets: 45.

## Proposed additions (for the planner)
- Options `--debug-decals N` and `--debug-decals-corrupt KIND` are not in the spec's option list (`spec.md:340-343`); ticket 03 should
  reserve them (kinds used by 37-41: mask, after-guides, no-overflow, quad-derivatives, normal-lerp, order, attach).
- Report fields `decals.dropped_last`, `decals.rejected_last` (the spec lists `count`, `tiles touched` only).
