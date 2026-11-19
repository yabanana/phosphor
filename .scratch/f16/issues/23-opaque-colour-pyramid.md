# 23: Opaque colour pyramid pass
Roadmap: F16.2   Blocked by: 02 — the frozen layout file and the function-constant budget (no constant is
used here, but `gpu_types.h` is edited)   Blocks: 24 (presence), 25 (twin validated against this pass), 26
Status: ready — written 2026-11-18, nothing built or run

Objective: a compute pass "Opaque colour pyramid" builds, from the lit and fogged opaque image of the frame,
an RGBA16F mip chain with a declared filter; it exists only while something asks for it, its levels can be
captured, and scenes that do not ask for it keep their graph, their images (0 px) and their time.

Contracts touched:
- NEW `src/renderer/opaque_pyramid_math.h` (portable, shared C++/MSL, scalars only):
  `opaquePyramidLevels(w, h) = floor(log2(max(w, h))) + 1`, `opaquePyramidLevelSize(size0, l) = max(size0 >> l, 1)`
  (Metal's rule, as `hizLevelSize`, `src/renderer/meshlet_cull_math.h:103`), weights `{1, 3, 3, 1} / 8`,
  `kOpaquePyramidMaxValue = 65504.0f`. Doctests in NEW `tests/test_opaque_pyramid.cpp` (level counts for
  1280x720 = 11 and 1920x1080 = 11, sizes, weights sum 1, constant image stays constant, impulse response).
- NEW `GPUOpaquePyramidParams` in `src/renderer/gpu_types.h` (next to `GPUHiZParams`): `u32 srcSize[2],
  dstSize[2], dstLevel, levels, pad[2]`, `static_assert(sizeof == 32)`. No existing struct changes. Ticket 02
  owns the F16 section of that file ("a ticket that needs another field comes back here"): this struct is an
  addition to its table, asked before coding. Consumers read the level count from
  `GPUTransparencyParams::pyramidLevels` (offset 112, 0 = absent; frozen by ticket 02), which this ticket fills.
- NEW `shaders/opaque_pyramid.metal`, two kernels, 16x16 threadgroups, every loop bounded:
  - `opaque_pyramid_level0`: for each pixel of the logical render size reads the incoming HDR with integer
    coordinates (never normalised against the backing size, rule of `shaders/reflection_common.h:250`) and
    writes level 0: `min(max(rgb, 0), 65504)`, non-finite -> 0, alpha 1.
  - `opaque_pyramid_reduce`: destination texel `(x, y)` of level `l` =
    `sum_{r,c in -1..2} w[r+1] w[c+1] * src(clamp(2x+c, 0, sw-1), clamp(2y+r, 0, sh-1))` read from level
    `l-1` with `read(coord, level)` (precedent `shaders/hiz.metal:53-61`), `w = {1,3,3,1}/8`, rows summed
    first, float32 arithmetic, one write per texel (the hardware rounds to half).
- NEW `src/platform/metal/opaque_pyramid.{h,cpp}` (`OpaquePyramid`, modelled on
  `src/platform/metal/hiz_builder.cpp:81-170`): requests both pipelines through `PipelineCache::request`
  (compute, no function constant), owns the parameter buffer (one 32-byte entry per level, created through
  `context.memory()`), `ready()`, `addToGraph(graph, hdr, logicalWidth, logicalHeight) -> TextureRef`,
  `version()`.
- Graph: one pass, `PassType::Compute`: `read(hdr, ShaderRead, StageDispatch)`;
  `pyramid = createTexture("Opaque colour pyramid", {RGBA16Float, W0, H0, 1, levels})` — `TextureDesc::mipLevels`
  exists (`src/rendergraph/render_graph.h:100`), the executor honours it
  (`src/platform/metal/metal_graph_executor.cpp:51`) and sizes it (`src/rendergraph/render_graph.cpp:72-81`); no
  transient in `src/` uses it yet — `pyramid = write(pyramid, ShaderWrite, StageDispatch)`. The graph has no
  per-level access: the chain is `levels` dispatches inside this one pass, each reduce preceded by
  `barrierAfterEncoderStages(StageDispatch, StageDispatch, VisibilityOptionDevice)` with the texture bound as
  source and destination (precedent `hiz_builder.cpp:158-167`). The texture needs `TextureUsageShaderRead` for
  its own level reads: usage is the union of declared accesses (`metal_graph_executor.cpp:234-243`), so the pass
  also declares the read (same-pass read + write precedent: `reflection_passes.cpp:390`); first step of the
  ticket: confirm on a doctest of the graph that a created transient may be written and read by its pass.
- Insertion: `src/app/engine.cpp:2420-2424`, after `visibility_->replaceColor(atmosphere_->addToGraph(...))`
  and before the MetalFX denoised block. Source = `visibility_->color()`
  (`src/platform/metal/visibility_renderer.h:104`): fog, else clouds, else atmosphere, else the reflection
  composite, else subsurface, else "Linear HDR". Level 0 size = `graphKey_.logicalWidth/Height`
  (`src/app/engine.h:310`). The HDR chain is not replaced by this pass.
- Presence: declared only while requested. Requesters: the raster-transport presence of ticket 24
  (`rasterTransmissionCount > 0`) and, in this ticket, `--debug-opaque-pyramid` (NEW flag,
  `src/core/launch_options.cpp` next to `:192-193`; requires the visibility path). Graph key: `GraphKey`
  (`src/app/engine.h:293-316`) gains `u64 pyramidResources = OpaquePyramid::version()`; ticket 09/22 may
  fold it into `TransparencyPasses::version()` (decision 11).
- Capture seam: `--capture-linear-signal opaque` (13: the pass's source HDR) and `opaque-pyramid` (14) with
  NEW `--capture-linear-level N` (`src/core/launch_options.cpp:737-748`, comment `launch_options.h:516`,
  selection `src/app/engine.cpp:2435-2440`); both refused without the pyramid being requested.
- Pipelines and archive: 2 compute descriptors (`opaque_pyramid_level0`, `opaque_pyramid_reduce`); targeted
  update with `--function` (below). `shaders/pipelines.mtl4-json` grows by 2 of the <= 213 allowed.
- Report (schema 13, object `transparency`, owned by ticket 03): `pyramid_levels`, `pyramid_width`,
  `pyramid_height`, `pyramid_bytes` (0 when absent). Support table: none (ticket 24).
- Consumers of the pyramid: the Transparency fragment (tickets 26-29, `StageFragment`, trilinear sampler,
  clamp to edge), the linear capture, `tools/f16_raster_reference.py` (ticket 25).

Fixture: `pyr-checker` (rig of the validation bench of ticket 04; until 04 lands the same content is the
F15 scenario `transmission-factor-tint`, `src/testbench/transmission_validation.cpp:74-106`, run with
`--debug-opaque-pyramid`): no transparent surface needed. Backdrop = emissive quads on a black base at
z = -3 m, radiance `L(x, y) = 2.0 if (floor((x + 4.8) / 0.4) + floor((y + 1.2) / 0.4)) even, else 1.0`,
x in [-4.8, 4.8], y in [-1.2, 5.2]; declared environment 0.5; no analytic light. Camera (0, 1, 4) -> (0, 1, 0),
fov_y 60 degrees (`src/scene/components.h:98`). 1280x720 and 1920x1080 (odd level sizes 45 -> 22 and
135 -> 67 are exercised), `--frames 4 --warmup 0 --fixed-timestep`, seed 1, `--lighting legacy --rt off
--reflections ssr` (the background is the declared environment only while the reflection module is ready,
`src/app/engine.cpp:1717`), `--upscaler native`.

F16 path matrix:
- meshlet: `pyr-checker`, levels 0..10 captured and compared with the twin.
- indexed overflow: same rig with `--debug-meshlets 1 --debug-meshlets-corrupt count` (exit 1 by design,
  `tools/f15_transport_overflow_check.sh:4-5`): the pass reads the HDR after the overflow fallback
  (`visibility_renderer.cpp:615`); test = twin applied to that run's own `opaque` capture.
- forced Apple9: `--force-family apple9 --pipeline-sync`, levels equal to the native run (0 ULP: no Apple10
  feature is used).
- --rt on/off: `--rt on --shadows rt --lighting restir` once: the source is then RGBA32F at backing size;
  test = twin on that run's `opaque` capture.
- reconstruction: native (above); MetalFX temporal (unlit path, `--upscaler temporal`, RGBA16F jittered
  source): pyramid equals the twin of the jittered `opaque` capture; reactive mask untouched (0 ULP on
  `--capture-linear-signal reactive`). MetalFX denoised: N/A + reason: ticket 21 decides whether the pyramid
  may exist in that mode; here the request is refused with `--lighting-denoise metalfx`.
- fog/atmosphere/clouds: `--atmosphere on --fog on --clouds on`: source is "Fog physical RGBA32 HDR"
  (`atmosphere_passes.cpp:424`, render size); twin on that capture (the sky disc exercises the 65504 clamp).
- mirrored instances: N/A — image-space pass, no instance data.
- runtime activation: `--debug-opaque-pyramid` toggled by the hitch script of ticket 22 (or
  `tools/hitch_check.sh build/release 300 --debug-opaque-pyramid`): one graph compile, `hitches 0`,
  `GPU allocations 0` in measured frames.
- partial render: N/A — compute pass, no parameter buffer.
- async-compute and graph-transients: `EXTRA_ARGS="--debug-opaque-pyramid --debug-async-compute"` and
  `--debug-graph-transients` on `tools/visual_check.sh` bench 2: validation silent, levels unchanged. Split
  encoding: N/A (acts only on the indexed Forward pass).
- scenes without the feature: every existing check without the flag: pass name absent from `--dump-graph`
  and from report `passes`, `pyramid_bytes` 0, 0 px.

Reference: `tools/f16_raster_reference.py pyramid` (ticket 25: numpy float32 twin of the two kernels applied
to the engine's `opaque` capture; deterministic, no noise). Independent validation of the twin is ticket
25's (constant image, impulse response, partition of unity); here the portable header's doctests give the
same three properties for the weights.

Gates (decision 12 has no gate for the pyramid itself; RAS-1 gates it through the model in ticket 26):
- [ ] no decision-12 gate applies — see "Proposed additions" (PYR-1) for the numeric level-equality bound.
Ticket-specific acceptance (no threshold needed):
- [ ] doctests of `opaque_pyramid_math.h` and the graph doctest (transient with `mipLevels` written and read by
      one pass) pass on Linux and macOS.
- [ ] `pyr-checker`: every level captured; negative control `--debug-opaque-pyramid-corrupt box` (NEW: the reduce
      uses the 2x2 box) must differ from the twin on level 1 by more than the PYR-1 bound.
- [ ] absence: `tools/visual_check.sh` 8 benches 0 px; graph dump of Sponza D2 has no pyramid pass; descriptor
      count of scenes without the flag unchanged (`archive_check` "full": no miss, no new compile).
- [ ] validation layers silent with the flag (API + shader validation; `tools/visual_check.sh` EXTRA_ARGS).
- [ ] budget of decision 13: Opaque colour pyramid at 1080p <= 0.50 ms, <= 24 MiB.

Feasibility: 1920x1080 RGBA16F is 15.82 MiB, the full chain 21.09 MiB (ratio 4/3) plus heap alignment: under
24 MiB. Work: 2.07 M level-0 texels copied and 0.69 M reduce texels x 16 reads = 11 M reads; the Hi-Z build
(same structure, 1 read per 4 texels) is far below 0.1 ms; estimate 0.15-0.30 ms, measured here. The reduce
of level l reads only level l-1, ordered by the Dispatch->Dispatch barrier that Hi-Z already relies on.

Identity: 0 px (8 bit) on every existing check without the flag, both resolve modules (exact and fast) since
no shading code changes; with the flag the HDR chain is untouched: 0 ULP on `--capture-linear-signal hdr`.
Determinism: bit-reproducible (two runs, every level byte-identical).
Cost: estimate 0.15-0.30 ms and 21.1 MiB at 1080p, budget <= 0.50 ms / <= 24 MiB (decision 13). D2 band:
the pass is absent on Sponza D2 and no shader that Sponza runs changes; the band is still run once with
`python3 -I tools/f16_band.py run --out build/f16-band/t23 --arm base=build/f16-base/phosphor --arm
new=build/release/phosphor` (ticket 01; median of three GPU p95 deltas <= 0.10 ms, 0 allocations). Struct
growth: one new 32-byte parameter struct (to be added to the frozen table of ticket 02); `GraphKey` +8 bytes
(host only).

Commands (one GPU process at a time under `/tmp/phosphor-gpu-verification.lock`; every capture uses
`--pipeline-sync` and the report must show `fallbackDraws == 0`):
- `cmake --build build/linux && ctest --test-dir build/linux -R "opaque_pyramid|render_graph"`;
  `cmake --build build/linux --target metal_syntax_check` (2 min, no GPU).
- capture, per level N in 0..10 (about 5 s each):
  `python3 tools/gpu_lock.py build/release/phosphor $SCN pyr-checker --render-path visibility --geometry-path
  mesh --rt off --shadows off --lighting legacy --gi off --reflections ssr --ao off --post --upscaler native
  --resolution 1280x720` (`$SCN` = the scenario selector of ticket 04, as in ticket 14) `
  --frames 4 --warmup 0 --fixed-timestep --no-ui --no-vsync --pipeline-sync --debug-opaque-pyramid
  --capture-linear build/f16/pyr/level$N.pfm --capture-linear-frame 3 --capture-linear-signal opaque-pyramid
  --capture-linear-level $N --report build/f16/pyr/report$N.json`; once more with `--capture-linear-signal opaque`.
- `python3 -I tools/f16_raster_reference.py pyramid build/f16/pyr/opaque.pfm --compare build/f16/pyr` (CPU).
- archive: run once with `--harvest-pipelines build/f16/pyr/raw.json`, normalise with
  `jq -S '.libraries |= map(.path = "@PHOSPHOR_METALLIB@")'`, then
  `python3 tools/filter_pipeline_harvest.py RAW --constant 28 --function opaque_pyramid_level0 --function
  opaque_pyramid_reduce --skip-present shaders/pipelines.mtl4-json --output KEPT`,
  `python3 tools/merge_pipeline_harvests.py --output MERGED shaders/pipelines.mtl4-json KEPT`,
  `jq -S . MERGED > shaders/pipelines.mtl4-json`; `tools/archive_check.sh build/release build/reference-release`,
  `tools/hitch_check.sh build/release`.
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` (also with `EXTRA_ARGS=--debug-async-compute` and
  `EXTRA_ARGS=--debug-graph-transients`), about 6 min each, validation layers on.
- timing (quiet machine, display on): 1920x1080, `--frames 256 --warmup 128 --gpu-timing-serial --no-vsync`,
  with and without `--debug-opaque-pyramid`, three interleaved pairs inside one window of `tools/quiet_gate.py`
  (ticket 01); read the pass's own `passes[]` entry and the frame p50 delta. Battery: about 15 min of
  GPU in total; pause below 40 %.

Timebox and fallback: 1 day. If a transient with a mip chain cannot be written level by level inside one
pass (graph or driver), fallback fixed now: the pyramid becomes a persistent texture owned by
`OpaquePyramid` and imported per frame (the Hi-Z arrangement, `mesh_renderer.cpp:460-463`), same kernels,
memory counted in RenderTargets; reported as a deviation.

Out of this ticket: who requests the pass in product scenes (24); the sampling rule, level-of-detail formula
and the twin's validation (25, 26); the opaque view depth written beside level 0 (27b); MetalFX denoised
(21); the per-feature cost table (45).

Effect on existing checks: `tools/visual_check.sh`, the F13/F14 corpus, `tools/f15_check.py` (all keys, default
`--transmission auto`) and Sponza D2 never set the flag and have no raster transport: the pass is absent (proved
by the graph dump and by `pyramid_bytes == 0` in each report), 0 px, 0 ms; the two new pipelines are requested
only when the pass is requested, so `PIPELINES requests` of those runs is unchanged.

## Proposed additions (for the planner)
- PYR-1 (not in decision 12): level 0 equals the clamped source within 1 half-float unit in the last place;
  level l >= 1 equals the twin applied to the engine's own level l-1 with relative error <= 2^-10 and absolute
  floor 2^-14 (one half rounding of a float32 sum of 16 products). Negative control: 2x2 box reduce.
