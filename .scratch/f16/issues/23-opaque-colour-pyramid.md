# 23: Opaque colour pyramid pass
Roadmap: F16.2   Blocked by: 01 — GPU lock, `build/reference-f16-base`, the band tool's rotation (budget timing); 02 —
`GPUOpaquePyramidParams` (32 B) is frozen in its table (◆ row) and `GPUTransparencyParams::pyramidLevels` (offset 112), which this
ticket fills; 03 — the capture-signal names `opaque` and `opaque-pyramid` (N12), the options `--debug-opaque-pyramid`,
`--debug-opaque-pyramid-corrupt`, `--capture-linear-level` and the report fields `transparency.pyramid_*` (Proposed additions);
04 — the bench rig `pyr-checker` and the runner keys   Blocks: 24 (presence), 25 (twin validated against this pass), 26
Status: ready (round 1 corrected)

Objective: a compute pass "Opaque colour pyramid" builds, from the lit and fogged opaque image of the frame, an RGBA16F mip chain with
the declared {1, 3, 3, 1}/8 filter; it exists only while something requests it, its levels can be captured, and scenes that do not
request it keep their graph, their images (0 px) and their time. It holds colour only: the opaque depth copy is ticket 23b's (A8).

Contracts touched:
- NEW `src/renderer/opaque_pyramid_math.h` (portable, shared C++/MSL, scalars only): `opaquePyramidLevels(w, h) = floor(log2(max(w,
  h))) + 1`, `opaquePyramidLevelSize(size0, l) = max(size0 >> l, 1)` (Metal's rule, as `hizLevelSize`,
  `src/renderer/meshlet_cull_math.h:103`), weights `{1, 3, 3, 1} / 8`, `kOpaquePyramidMaxValue = 65504.0f`. Doctests in NEW
  `tests/test_opaque_pyramid.cpp` (level counts 1280×720 = 11 and 1920×1080 = 11, sizes, weights sum 1, constant image stays constant,
  impulse response `{9, 3, 3, 1}/64`).
- `GPUOpaquePyramidParams` (`src/renderer/gpu_types.h`, F16 section of ticket 02: `u32 srcSize[2], dstSize[2], dstLevel, levels,
  pad[2]`, `static_assert(sizeof == 32)`): written here, layout owned by 02. Consumers read the level count from
  `GPUTransparencyParams::pyramidLevels` (0 = absent), which this ticket fills through the Transparency module's parameter upload.
- NEW `shaders/opaque_pyramid.metal`, two kernels, 16×16 threadgroups, every loop bounded:
  - `opaque_pyramid_level0`: for each pixel of the logical render size reads the incoming HDR with integer coordinates (never normalised
    against the backing size, rule of `shaders/reflection_common.h:249-250`) and writes level 0: `min(max(rgb, 0), 65504)`, non-finite
    → 0, alpha 1.
  - `opaque_pyramid_reduce`: destination texel `(x, y)` of level `l` = `sum_{r,c in -1..2} w[r+1] w[c+1] * src(clamp(2x+c, 0, sw-1),
    clamp(2y+r, 0, sh-1))` read from level `l-1` with `read(coord, level)` (precedent `shaders/hiz.metal:53-61`), `w = {1,3,3,1}/8`,
    rows summed first, float32 arithmetic, one write per texel (the hardware rounds to half).
- NEW `src/platform/metal/opaque_pyramid.{h,cpp}` (`OpaquePyramid`, modelled on `src/platform/metal/hiz_builder.cpp:81-170`): requests
  both pipelines through `PipelineCache::request` (compute, no function constant), owns the parameter buffer (one 32-byte entry per level,
  created through `context.memory()` at construction), `setRequested(bool)`, `present()`, `ready()`, `addToGraph(graph, hdr, logicalWidth,
  logicalHeight) -> TextureRef`, `levels()`, `bytes()`, `version()` (incremented when presence flips).
- Graph: one pass, `PassType::Compute`: `read(hdr, ShaderRead, StageDispatch)`; `pyramid = createTexture("Opaque colour pyramid",
  {RGBA16Float, W0, H0, 1, levels})` — `TextureDesc::mipLevels` exists (`src/rendergraph/render_graph.h:100`), the executor honours it
  (`src/platform/metal/metal_graph_executor.cpp:51`) and sizes it (`src/rendergraph/render_graph.cpp:72-81`); no transient in `src/` uses
  it yet — `pyramid = write(pyramid, ShaderWrite, StageDispatch)` and `read(pyramid, ShaderRead, StageDispatch)` so that the usage union
  (`metal_graph_executor.cpp:232-244`) gives `ShaderRead` for the level reads (same-pass read + write precedent:
  `src/platform/metal/reflection_passes.cpp:390`). The graph has no per-level access: the chain is `levels` dispatches inside the pass,
  each reduce preceded by `barrierAfterEncoderStages(StageDispatch, StageDispatch, VisibilityOptionDevice)` with the texture bound as
  source and destination (precedent `hiz_builder.cpp:156-167`). First step of the ticket: a doctest of the portable graph proving that a
  created transient with `mipLevels > 1` may be written and read by its own pass (`tests/test_render_graph.cpp`).
- Insertion: `src/app/engine.cpp:2421-2424`, after `visibility_->replaceColor(atmosphere_->addToGraph(...))` and after ticket 23b's
  "Opaque depth copy", before the MetalFX denoised block. Source = `visibility_->color()` (`src/platform/metal/visibility_renderer.h:104`):
  fog, else clouds, else atmosphere, else the reflection composite, else subsurface, else "Linear HDR". Level 0 size =
  `graphKey_.logicalWidth/Height` (`src/app/engine.h:310`). The HDR chain is not replaced by this pass.
- Presence: declared only while requested. Requesters: the raster-transport presence of ticket 24 (per instance, A7) and, in this
  ticket, `--debug-opaque-pyramid` (option of ticket 03; requires the visibility path). Graph key: `GraphKey`
  (`src/app/engine.h:293-316`) gains `u64 pyramidResources = OpaquePyramid::version()` (filled at `engine.cpp:1885-1905`).
- Capture seam: `--capture-linear-signal opaque` (the pass's source HDR) and `opaque-pyramid` with `--capture-linear-level N` (names
  owned by ticket 03, N12; selection added to the capture chain `src/app/engine.cpp:2432-2438`; the level capture binds a texture view of
  level N, `MTL::Texture::newTextureView`, created once per capture); both refused while the pyramid is not requested.
- Corruption switch `--debug-opaque-pyramid-corrupt box` (option of ticket 03): `opaque_pyramid_reduce` uses the 2×2 box
  `{0, 1, 1, 0}/2` instead of `{1, 3, 3, 1}/8` (a function-constant-free run-time branch on a parameter word, `pad[0]`, read only by this
  kernel).
- Pipelines and archive: 2 compute descriptors (`opaque_pyramid_level0`, `opaque_pyramid_reduce`); targeted update with `--function`
  (Commands); +2 descriptors of the archive budget (decision 13: 2663 → <= 2876).
- Report (schema 13, object `transparency`, fields owned by ticket 03): `pyramid_levels`, `pyramid_width`, `pyramid_height`,
  `pyramid_bytes` (0 when absent).
- Consumers of the pyramid: the Transparency fragment (tickets 26–29, `StageFragment`, trilinear sampler, clamp to edge), the linear
  capture, `tools/f16_raster_reference.py` (ticket 25).

Fixture: `pyr-checker` (rig of the validation bench of ticket 04, added by this ticket if 04 has not reserved it): no transparent
surface. Backdrop = emissive quads on a black base at z = -3 m, radiance `L(x, y) = 2.0 if (floor((x + 4.8) / 0.4) + floor((y + 1.2) /
0.4)) even, else 1.0`, x in [-4.8, 4.8], y in [-1.2, 5.2]; declared environment 0.5; no analytic light. Camera (0, 1, 4) → (0, 1, 0),
fov_y 60 degrees (`src/scene/components.h:98`). 1280×720 and 1920×1080 (odd level sizes 45 → 22 and 135 → 67 are exercised),
`--frames 4 --warmup 0 --fixed-timestep`, seed 1, `--rt off --shadows off --lighting legacy --gi off --reflections off --ao off
--lighting-denoise off --upscaler native`. Screen pixels outside the backdrop show the no-geometry background (`src/app/engine.cpp:1717`,
dark without the reflection module): irrelevant here, the twin is applied to whatever the `opaque` capture holds.

F16 path matrix:
- meshlet: `pyr-checker`, levels 0..10 captured and compared with the twin.
- indexed overflow: `pyr-checker` + `--debug-meshlets 1 --debug-meshlets-corrupt count` (the meshlet check exits 1 by design,
  `tools/f15_transport_overflow_check.sh:4-5`): the pass reads the HDR after the overflow fallback (`visibility_renderer.cpp:615`); test =
  twin applied to that run's own `opaque` capture.
- forced Apple9: `--force-family apple9 --pipeline-sync`: levels 0 ULP against the native run (no preset-dependent pass in this
  configuration, N2; no Apple10 feature used).
- `--rt on/off`: `--rt off` above; once with `--rt on --shadows rt --lighting restir` (source RGBA32F at backing size): twin on that
  run's `opaque` capture.
- reconstruction: native (above). MetalFX temporal on the unlit path (N10: `--post --upscaler temporal`, no lighting option, the
  fixture's options as listed — `--reflections off` is required, `--reflections ssr` is a lighting option and the launcher refuses it
  with the temporal upscaler, `src/core/launch_options.cpp:1332-1333,1360`): pyramid equals the twin of the jittered `opaque` capture;
  reactive mask untouched (0 ULP on `--capture-linear-signal reactive` against the run without the flag). MetalFX denoised: N/A — the
  mode is excluded from F16 (owner B3; ticket 03 refuses `--transmission raster` with `--lighting-denoise metalfx`, A6, and this ticket
  asks 03 to refuse `--debug-opaque-pyramid` there too).
- fog/atmosphere/clouds: `--atmosphere on --fog on --clouds on`: source is "Fog physical RGBA32 HDR" (`atmosphere_passes.cpp:424`,
  render size); twin on that capture (the sky disc exercises the 65504 clamp).
- mirrored instances: N/A — image-space pass, no instance data.
- runtime activation: N/A here — the only requester of this ticket is a launch flag, which cannot change inside a run (m15); the
  appearance of the pass with the first raster-transport instance is tested by ticket 24 with ticket 22's activation script.
- partial render: N/A — compute pass, no parameter buffer.
- async-compute and graph-transients: `EXTRA_ARGS="--debug-opaque-pyramid --debug-async-compute"` and `--debug-graph-transients` on
  `tools/visual_check.sh` bench 2: validation silent, levels unchanged (0 ULP against the plain run).
- split encoding: N/A (acts only on the indexed Forward pass).
- scenes without the feature: every existing check without the flag: pass name absent from `--dump-graph` and from report `passes`,
  `pyramid_bytes` 0, 0 px.

Reference: `tools/f16_raster_reference.py pyramid` (ticket 25: numpy float32 twin of the two kernels applied to the engine's `opaque`
capture; deterministic, no noise). Independent validation of the twin is ticket 25's (constant image, impulse response, partition of
unity); here the portable header's doctests give the same three properties for the weights.

Gates (decision 12 has no gate for the pyramid; RAS-1 gates it through the model in tickets 26–27b):
- [ ] no decision-12 gate applies — the numeric level-equality bound is proposed as PYR-1 below, not invented here.
Ticket-specific acceptance:
- [ ] doctests of `opaque_pyramid_math.h` and the graph doctest pass on Linux and macOS.
- [ ] `pyr-checker`: every level captured; level 0 equals `float16(clamp(opaque))` exactly (0 ULP after the twin's half rounding);
      levels 1..10 compared with the twin and the maximum relative difference reported per level — negative control
      `--debug-opaque-pyramid-corrupt box`: on level 1 at least 10 % of the texels must differ from the twin by more than 2^-10 relative
      (on the checker every texel within one cell edge of a boundary changes by 1/8 of the 2.0/1.0 contrast or more, about 11 % of the
      texels at 35.6 px cells).
- [ ] absence: `tools/visual_check.sh` 8 benches 0 px; graph dump of Sponza D2 has no pyramid pass; descriptor count of scenes without
      the flag unchanged (`archive_check` "full": no miss, no new compile).
- [ ] validation layers silent with the flag (API + shader validation; `tools/visual_check.sh` with `EXTRA_ARGS`).
- [ ] budget of decision 13: "Opaque colour pyramid at 1080p <= 0.50 ms, <= 24 MiB" — GPU p50 of the pass's own `passes[]` entry
      (pyramid only: the depth copy is 23b's row) and `pyramid_bytes`.

Feasibility: 1920×1080 RGBA16F is 15.82 MiB, the full chain 21.09 MiB (ratio 4/3) plus heap alignment: under 24 MiB (the depth copy has
its own row, decision 13). Work: 2.07 M level-0 texels copied and 0.69 M reduce texels × 16 reads = 11 M reads; the Hi-Z build (same
structure) is far below 0.1 ms; estimate 0.15–0.30 ms. The reduce of level l reads only level l-1, ordered by the Dispatch → Dispatch
barrier Hi-Z already relies on.

Identity: 0 px (8 bit) on every existing check without the flag, both resolve modules (exact and fast), no shading code changes; with
the flag the HDR chain is untouched: 0 ULP on `--capture-linear-signal hdr`.
Determinism: bit-reproducible (two runs, every level byte-identical).
Cost: estimate 0.15–0.30 ms and 21.1 MiB at 1080p, budget <= 0.50 ms / <= 24 MiB (decision 13). D2 band: the pass is absent on Sponza
D2 and no shader Sponza runs changes; the band is still run once with `tools/f16_band.py` at its default (owner H1: 5-replica paired
rotation, median of the per-replica GPU p95 deltas <= 0.10 ms, absolute <= 16.67 ms, quiet gate), because `PipelineCache` gains two
requests in the binary. Struct growth: none beyond ticket 02's frozen table; `GraphKey` +8 bytes (host only).

Commands (one GPU process at a time under `python3 tools/gpu_lock.py`; every capture uses `--pipeline-sync` and the report must show
`fallbackDraws == 0`):
- `cmake --build build/linux && ctest --test-dir build/linux -R "opaque_pyramid|render_graph"`;
  `cmake --build build/linux --target metal_syntax_check` (2 min, no GPU).
- capture, per level N in 0..10 (about 5 s each): `python3 tools/gpu_lock.py build/release/phosphor --scene procedural --bench 2
  --material-scenario pyr-checker --render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi off
  --reflections off --ao off --lighting-denoise off --post --upscaler native --resolution 1280x720 --frames 4 --warmup 0 --fixed-timestep
  --no-ui --no-vsync --offscreen --pipeline-sync --debug-opaque-pyramid --capture-linear build/f16/pyr/level$N.pfm
  --capture-linear-frame 3 --capture-linear-signal opaque-pyramid --capture-linear-level $N --report build/f16/pyr/report$N.json`; once
  more with `--capture-linear-signal opaque`; the control run with `--debug-opaque-pyramid-corrupt box` for level 1.
- `python3 -I tools/f16_raster_reference.py pyramid build/f16/pyr/opaque.pfm --compare build/f16/pyr` (CPU).
- the matrix variants through `tools/f16_check.py --run --only pyr-checker --only pyr-checker@overflow --only pyr-checker@apple9 --only
  pyr-checker@rt --only pyr-checker@temporal --only pyr-checker@f14 --out build/f16/t23` (about 3 min GPU).
- archive: run once with `--harvest-pipelines build/f16/pyr/raw.json`, normalise with `jq -S '.libraries |= map(.path =
  "@PHOSPHOR_METALLIB@")'`, then `python3 tools/filter_pipeline_harvest.py RAW --constant 28 --function opaque_pyramid_level0 --function
  opaque_pyramid_reduce --skip-present shaders/pipelines.mtl4-json --output KEPT`, `python3 tools/merge_pipeline_harvests.py --output
  MERGED shaders/pipelines.mtl4-json KEPT`, `jq -S . MERGED > shaders/pipelines.mtl4-json`; `tools/archive_check.sh build/release
  build/reference-release`, `tools/hitch_check.sh build/release`.
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` (also with `EXTRA_ARGS=--debug-async-compute`
  and `EXTRA_ARGS=--debug-graph-transients`), about 6 min each, validation layers on.
- timing (quiet machine, display on, AC power): `pyr-checker` 1920×1080 `--frames 256 --warmup 128 --gpu-timing-serial --no-vsync`,
  arms with and without `--debug-opaque-pyramid` in the rotation of `tools/f16_band.py` (arm extra arguments, ticket 01); read the pass's
  own `passes[]` entry. D2 band: `python3 -I tools/f16_band.py run --out build/f16-band/t23 --arm base=build/f16-base/phosphor --arm
  new=build/release/phosphor` (default replicas and statistic). Battery: about 25 min of GPU in total; `tools/battery_pause.py --rest 120
  --low 40 --high 60` between blocks.

Timebox and fallback: 1 day. If a transient with a mip chain cannot be written level by level inside one pass (graph or driver),
fallback fixed now: the pyramid becomes a persistent texture owned by `OpaquePyramid` and imported per frame (the Hi-Z arrangement,
`src/platform/metal/mesh_renderer.cpp:459-463`), same kernels, memory counted in RenderTargets; reported as a deviation.

Out of this ticket: who requests the pass in product scenes (24); the sampling rule, level-of-detail formula and the twin's validation
(25, 26); the opaque depth copy (23b); the per-feature cost table (45).

Effect on existing checks: `tools/visual_check.sh`, the F13/F14 corpus, `tools/f15_check.py` (all keys, default `--transmission auto`)
and Sponza D2 never set the flag and have no raster transport: the pass is absent (proved by the graph dump and by `pyramid_bytes == 0`
in each report), 0 px, 0 ms; the two new pipelines are requested only when the pass is requested, so `PIPELINES requests` of those runs
is unchanged.

## Proposed additions (for the planner)
- PYR-1 (not in decision 12): level 0 equals the clamped source rounded to half (0 ULP); level l >= 1 equals the twin applied to the
  engine's own level l-1 with relative error <= 2^-10 and absolute floor 2^-14 (one half rounding of a float32 sum of 16 products).
  Negative control: 2×2 box reduce (`--debug-opaque-pyramid-corrupt box`).
- Ticket 03 (N15): options `--debug-opaque-pyramid` (visibility path only; refused with `--lighting-denoise metalfx`),
  `--debug-opaque-pyramid-corrupt box`, `--capture-linear-level N`; capture names `opaque`, `opaque-pyramid`; report fields
  `transparency.pyramid_levels`, `pyramid_width`, `pyramid_height`, `pyramid_bytes`.

## Round 1 changes
M2 (fixture and temporal variant run with `--reflections off`, unlit path, N10), M5 / N12 (capture names only, no ids), M10 / A1
(band at the tool's default, H1 wording), m4 (Blocks / Blocked by aligned; 01, 03, 04 added per N17), m9 (report fields listed for 03),
m15 (runtime activation moved to ticket 24 with ticket 22's script), A6 (denoised mode refused), A8 / B1 (no depth written beside
level 0; budget row of the pyramid only); PYR-1 control now has a numeric expected value.
