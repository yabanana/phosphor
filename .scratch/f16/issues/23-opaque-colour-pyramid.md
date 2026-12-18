# 23: Opaque colour pyramid pass (PYR-1)
Roadmap: F16.2   Blocked by: 01a — GPU lock, the band tool's rotation (budget timing); 01b — `build/reference-f16-base`; 02 —
`GPUOpaquePyramidParams` (32 B) is frozen in its table, including the corruption word this ticket reads (see Contracts; requested from
02 in round 2); 03 — the capture-signal names `opaque` and `opaque-pyramid` (N12), the options `--debug-opaque-pyramid`,
`--debug-opaque-pyramid-corrupt box`, `--capture-linear-level` and the report fields `transparency.pyramid_*` and
`transparency.pyramid_deferred_frames_total`; 04 — the bench class (rig `pyr-checker`), `tools/f16_check.py` (the PYR-1 key, its
`--variant overflow` / `--family apple9` switches; directive S5: `--variant overflow` is 04's own and waits for nothing of 13b, and
`pyr-checker` has no transparent instance, so 13b is not an edge); 25 — the independent pyramid twin `tools/f16_raster_reference.py pyramid` that PYR-1
compares against (decision 12: "an independent twin of the {1,3,3,1}/8 filter")   Blocks: 24, 26, 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device (wave 7, 2026-11-25: 67684d27 + 706483c5; residues W5-R2, W7-R3, W7-R5): the doctest, MSL-syntax and Python gates are green on the merged tree; no box is ticked — PYR-1 on the eight keys with the box control, the level-0 preconditions, presence / absence, identity, the budget and the archive update wait for the final battery. Planning status before writing: ready (round 3 corrected). Size (directive S14, review m12; exception argued, split point named): one portable header, two
compute kernels of a few lines each (the Hi-Z reduce pattern), one module modelled on `hiz_builder`, one capture kernel and its size
rule, one graph doctest; the PYR-1 key and its seven variants are runner invocations of one key kind (about 6 min GPU), the presence run
is 20 s — about one agent-day. Split point if it overruns: the variants other than `@overflow` / `@apple9`, the presence run and the budget
rotation move to a "23c: pyramid matrix, presence and budget" ticket; the pass, the capture path and PYR-1 on `pyr-checker@levels` stay
here. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): 18.1 PYR-1 8 / 8 keys met (`pyr-checker@levels` box control fails the gate; levels, overflow, apple9, rt, temporal, f14, async, transients), ctest 182/182 (pyramid math and graph doctests), row 4 0 px x4; cost row 5 (`Opaque colour pyramid` at 1080p) 0.075 ms and 21.093 MiB against 0.5 ms / 24 MiB, met in the 2026-12-06 rerun on the same binary (24.5 of window 3 hit its step timeout); PARTIAL: the non-synchronous presence run, the absence set and the validation-layer runs of the pyramid keys have no battery step (the keys run with `--pipeline-sync` and without validation)

Objective: a compute pass "Opaque colour pyramid" builds, from the lit and fogged opaque image of the frame, an RGBA16F mip chain with
the declared {1, 3, 3, 1}/8 filter; it enters the graph only while something requests it AND both its pipelines are final (directive
R20); PYR-1 of decision 12 is gated on its levels through the runner; scenes that do not request it keep their graph, their images
(0 px) and their time. It holds colour only: the opaque depth copy is ticket 23b's (A8).

Contracts touched:
- NEW `src/renderer/opaque_pyramid_math.h` (portable, shared C++/MSL, scalars only): `opaquePyramidLevels(w, h) = floor(log2(max(w,
  h))) + 1`, `opaquePyramidLevelSize(size0, l) = max(size0 >> l, 1)` (Metal's rule, as `hizLevelSize`,
  `src/renderer/meshlet_cull_math.h:103`), weights `{1, 3, 3, 1} / 8`, `kOpaquePyramidMaxValue = 65504.0f`. Doctests in NEW
  `tests/test_opaque_pyramid.cpp` (level counts 1280×720 = 11 and 1920×1080 = 11, sizes, weights sum 1, constant image stays constant,
  impulse response `{9, 3, 3, 1}/64`).
- `GPUOpaquePyramidParams` (`src/renderer/gpu_types.h`, F16 section of ticket 02: `u32 srcSize[2]` (0), `dstSize[2]` (8), `dstLevel`
  (16), `levels` (20), then the corruption word, `static_assert(sizeof == 32)`): written here, layout owned by 02 (R1). The
  `--debug-opaque-pyramid-corrupt box` switch is read from a NAMED word, never from a pad: requested from 02 in round 2 as `u32 corrupt`
  (24) replacing `pad[0]` (`OPAQUE_PYRAMID_CORRUPT_NONE = 0`, `OPAQUE_PYRAMID_CORRUPT_BOX = 1`), `u32 pad` (28) — now in 02's table
  (02:88, :302).
- Consumers read the level count from `OpaquePyramid::levels()`; the copy into `GPUTransparencyParams::pyramidLevels` (offset 112) is
  done by ticket 26, the first consumer, through the Transparency module's parameter upload (glass review m4: this ticket does not touch
  `TransparencyPasses`, so it does not depend on 09a).
- NEW `shaders/opaque_pyramid.metal`, two kernels, 16×16 threadgroups, every loop bounded:
  - `opaque_pyramid_level0`: for each pixel of the logical render size reads the incoming HDR with integer coordinates (never normalised
    against the backing size, rule of `shaders/reflection_common.h:249-250`) and writes level 0: `min(max(rgb, 0), 65504)`, non-finite
    → 0, alpha 1. The non-finite test is an integer test on the bit pattern (`(as_type<uint>(x) & 0x7f800000u) == 0x7f800000u`), never
    `isfinite` / `isnan`, because the library is built in fast math (`cmake/App.cmake:91-92`), where the compiler may fold float
    classification away (review m13).
  - `opaque_pyramid_reduce`: destination texel `(x, y)` of level `l` = `sum_{r,c in -1..2} w[r+1] w[c+1] * src(clamp(2x+c, 0, sw-1),
    clamp(2y+r, 0, sh-1))` read from level `l-1` with `read(coord, level)` (precedent `shaders/hiz.metal:53-61`), `w = {1,3,3,1}/8`,
    rows summed first, float32 arithmetic, one write per texel (the hardware rounds to half). With `corrupt == OPAQUE_PYRAMID_CORRUPT_BOX`
    the weights are the 2×2 box `{0, 1, 1, 0}/2` (a run-time branch on the parameter word, read only by this kernel; no function
    constant, so the archive entry is the same descriptor).
- NEW `src/platform/metal/opaque_pyramid.{h,cpp}` (`OpaquePyramid`, modelled on `src/platform/metal/hiz_builder.cpp:81-170`): requests
  both pipelines through `PipelineCache::request` (compute, no function constant) at the first frame with `requested()` (never at
  startup, so scenes without a requester request nothing), owns the parameter buffer (one 32-byte entry per level, created through
  `context.memory()` at construction), `setRequested(bool)`, `requested()`, `ready()` = `PipelineCache::isFinal(level0) &&
  isFinal(reduce)` (`src/platform/metal/pipeline_cache.h:104`), `present()` = `requested() && ready()`, `addToGraph(graph, hdr,
  logicalWidth, logicalHeight) -> TextureRef` (invalid ref while not present), `levels()`, `bytes()`, `version()` (incremented when
  `present()` flips: it therefore flips once more when the pipelines become final), `deferredFrames()`.
- Presence rule (directive R20, the `isFinal` precedent `src/platform/metal/visibility_renderer.cpp:220`; a null compute pipeline
  crashes the driver, `src/platform/metal/feature_pipelines.h:50`): the pass enters the graph only when `present()`; a frame with
  `requested() && !ready()` has no pyramid pass, its consumers treat the pyramid as absent (26: raster-transport draws deferred and counted
  in `transparency.deferred_draws`), and the frame is counted in `transparency.pyramid_deferred_frames_total` (03). No pass ever binds a
  non-final pipeline.
- Graph: one pass, `PassType::Compute`: `read(hdr, ShaderRead, StageDispatch)`; `pyramid = createTexture("Opaque colour pyramid",
  {RGBA16Float, W0, H0, 1, levels})` — `TextureDesc::mipLevels` exists (`src/rendergraph/render_graph.h:100`), the executor honours it
  (`src/platform/metal/metal_graph_executor.cpp:51`) and sizes it (`src/rendergraph/render_graph.cpp:72-81`); no transient in `src/` uses
  it yet — `pyramid = write(pyramid, ShaderWrite, StageDispatch)` and `read(pyramid, ShaderRead, StageDispatch)` so that the usage union
  (`metal_graph_executor.cpp:232-244`) gives `ShaderRead` for the level reads (same-pass read + write precedent:
  `src/platform/metal/reflection_passes.cpp:390`). The graph has no per-level access: the chain is `levels` dispatches inside the pass,
  each reduce preceded by `barrierAfterEncoderStages(StageDispatch, StageDispatch, VisibilityOptionDevice)` with the texture bound as
  source and destination (precedent `hiz_builder.cpp:156-167`). First step of the ticket: a doctest of the portable graph proving that a
  created transient with `mipLevels > 1` may be written and read by its own pass (`tests/test_render_graph.cpp`).
- Insertion: `src/app/engine.cpp:2421`, after `if(atmosphere_) visibility_->replaceColor(atmosphere_->addToGraph(...))` (`:2420`) and
  after ticket 23b's "Opaque depth copy", before the MetalFX denoised block (`:2424`). Source = `visibility_->color()`
  (`src/platform/metal/visibility_renderer.h:104`): fog, else clouds, else atmosphere, else the reflection composite, else subsurface,
  else "Linear HDR". Level 0 size = `graphKey_.logicalWidth/Height` (`src/app/engine.h:310`). The HDR chain is not replaced by this pass.
- Requesters: the raster-transport presence of ticket 24 (per instance, A7) and, in this ticket, `--debug-opaque-pyramid` (option of
  ticket 03; requires the visibility path, refused with `--transparency off` and with `--lighting-denoise metalfx`, 03's table). Graph
  key: `GraphKey` (`src/app/engine.h:293-316`) gains `u64 pyramidResources = OpaquePyramid::version()` (filled at
  `engine.cpp:1885-1904`; a change takes the existing recompile path `:1905-1910`).
- Capture seam: `--capture-linear-signal opaque` (the pass's source HDR) and `opaque-pyramid` with `--capture-linear-level N` (names
  owned by ticket 03, N12; selection added to the capture chain `src/app/engine.cpp:2432-2438`). Level capture path (review m3, directive
  S13: owned by this ticket): today the slot is sized at the render size (`linearCapture_->prepareFrame(…, renderWidth, renderHeight, …)`,
  `src/app/engine.cpp:1873`; `slot.width = width`, `src/platform/metal/linear_capture.cpp:108`) and a source narrower than the slot throws
  (`linear_capture.cpp:135-138`), so a level-N capture (N >= 1) could never pass. Changes, all in this ticket:
  - `src/app/engine.cpp:1873`: with signal `opaque-pyramid`, `prepareFrame` receives the level-N size `opaquePyramidLevelSize(renderWidth,
    N)` × `opaquePyramidLevelSize(renderHeight, N)` (the portable header above; level 0 is the logical render size, so N = 0 is unchanged).
  - `src/platform/metal/linear_capture.{h,cpp}`: `LinearCapture::Config` gains `u32 level` (from `--capture-linear-level`, 0 otherwise);
    with signal `opaque-pyramid` the constructor (`linear_capture.cpp:51-58`) requests a second compute descriptor `capture_linear_hdr_level`
    (no function constant) instead of `capture_linear_hdr`, whose descriptor and use stay byte-identical for every other signal; the
    graph source stays the WHOLE mip chain (`addToGraph(graph, pyramidRef)`, one `TextureRef`, read at `StageDispatch`, no per-level graph
    access) and the level is chosen inside the kernel; the size check of `:135-138` compares the slot with the level's size
    `max(source->width() >> level, 1)` × `max(source->height() >> level, 1)`; the per-frame extent upload (`:112-115`) writes four words
    `{width, height, level, 0}` for the level kernel (two words, unchanged, for the existing one).
  - `shaders/linear_capture.metal`: NEW `kernel void capture_linear_hdr_level(constant uint4& extentLevel [[buffer(0)]], device float4*
    output [[buffer(1)]], texture2d<float, access::read> source [[texture(0)]], uint2 pixel [[thread_position_in_grid]])`: `if (any(pixel
    >= extentLevel.xy)) return; output[pixel.y * extentLevel.x + pixel.x] = source.read(pixel, extentLevel.z);` — a level read by mip index
    (precedent `shaders/hiz.metal:60-63`), no texture view and no new allocation; `capture_linear_hdr` is not edited.
  - A capture frame on which the pass is absent (not requested, or not yet final without `--pipeline-sync`) exits 1 naming the signal
    (03's run-time rule: never a black capture); a level N >= `levels` exits 1 too (refused at run time, the level count depends on the
    render size).
- Pipelines and archive: 3 compute descriptors (`opaque_pyramid_level0`, `opaque_pyramid_reduce`, and the capture kernel
  `capture_linear_hdr_level`, requested only with `--capture-linear-signal opaque-pyramid`); targeted update with `--function` (Commands);
  +3 descriptors of the archive budget (decision 13: 2663 → <= 2876).
- Report (schema 13, object `transparency`, fields owned by ticket 03): `pyramid_levels`, `pyramid_width`, `pyramid_height`,
  `pyramid_bytes` (0 when absent), `pyramid_deferred_frames_total`.
- Runner (04's `tools/f16_check.py`, decals review M6, directive R25): key `pyr-checker@levels` of kind "pyramid" — eleven `opaque-pyramid`
  captures (levels 0..10) and one `opaque` capture of the same frame, evaluated by `tools/f16_raster_reference.py pyramid --compare`
  (25) against the PYR-1 row of `THRESHOLDS` (copied verbatim from decision 12); its negative control is the same key with
  `--debug-opaque-pyramid-corrupt box`, which must fail PYR-1. Variants `@overflow`, `@apple9`, `@rt`, `@temporal`, `@f14`, `@async`,
  `@transients` (engine-argument suffixes, Commands).
- Consumers of the pyramid: the Transparency fragment (tickets 26–29, `StageFragment`, trilinear sampler, clamp to edge), the linear
  capture (level path above), `tools/f16_raster_reference.py` (ticket 25). Consumers of the changed capture code: every
  `--capture-linear` user keeps `capture_linear_hdr` and its two-word extent (byte-identical descriptor; proved by `archive_check` "full"
  and the unchanged `hdr` captures of the identity runs).

Fixture: `pyr-checker` (rig of the validation bench of ticket 04, added by this ticket): no transparent surface. Backdrop = UNLIT
(`MATERIAL_FLAG_UNLIT`, library material, 04's convention) quads at z = -3 m, colour `L(x, y) = 2.0 if (floor((x + 4.8) / 0.4) +
floor((y + 1.2) / 0.4)) even, else 1.0` on R = G = B, x in [-4.8, 4.8], y in [-1.2, 5.2]; **declared environment 0** (glass review B1:
the pyramid needs no environment; with 0 the launcher rule `src/core/launch_options.cpp:1391` accepts `--reflections off
--lighting-denoise off`, so the unlit path and its MetalFX-temporal variant stay available); no analytic light. Camera (0, 1, 4) →
(0, 1, 0), fov_y 60 degrees (`src/scene/components.h:98`). 1280×720 and 1920×1080 (odd level sizes 45 → 22 and 135 → 67 are exercised),
`--frames 4 --warmup 0 --fixed-timestep`, capture frame 3, seed 1, `--rt off --shadows off --lighting legacy --gi off --reflections off
--ao off --lighting-denoise off --upscaler native`. Screen pixels outside the backdrop show the no-geometry background (0.02, 0.025, 0.035)
(`src/app/engine.cpp:1717`: no reflection module): the twin is applied to whatever the `opaque` capture holds. Cells are 35.6 px wide at
1280×720 (89 px/m at 7 m).

F16 path matrix:
- meshlet: `pyr-checker@levels` (PYR-1).
- indexed overflow: `pyr-checker@overflow` (04's `--variant overflow` switch = `--debug-meshlets 1 --debug-meshlets-corrupt count`; the
  meshlet check exits 1 by design, `tools/f15_transport_overflow_check.sh:4-5`, accepted by the runner's overflow rule; directive S5 /
  review m4: no transparent instance in the rig, nothing of 13b is needed): the pass reads the HDR after the overflow fallback
  (`visibility_renderer.cpp:615`); PYR-1 on that run's own `opaque` capture.
- forced Apple9: `pyr-checker@apple9` (`--force-family apple9 --pipeline-sync`): PYR-1 on its own captures, and every level 0 ULP against
  the native run (no preset-dependent pass in this configuration, N2; no Apple10 feature used).
- `--rt on/off`: `--rt off` above; `pyr-checker@rt` (`--rt on --shadows rt --lighting restir`; source RGBA32F at backing size; accepted:
  `--lighting restir` needs `--rt on`, `launch_options.cpp:1371-1373`, and the rig's environment is 0, `:1391`): PYR-1 on that run's
  captures.
- reconstruction: native (above). MetalFX temporal on the unlit path (`pyr-checker@temporal`: `--post --upscaler temporal`, no lighting
  option, N10/N21 — `--reflections ssr` would be a lighting option the launcher refuses with the temporal upscaler,
  `src/core/launch_options.cpp:1332-1333,1360`): PYR-1 on the jittered `opaque` capture; reactive mask untouched (0 ULP on
  `--capture-linear-signal reactive` against the run without the flag). MetalFX denoised: N/A — excluded from F16 (owner B3); 03 refuses
  `--debug-opaque-pyramid` with `--lighting-denoise metalfx` (glass review m16, now in 03's table).
- fog/atmosphere/clouds: `pyr-checker@f14` (`--atmosphere on --fog on --clouds on`; atmosphere needs no RT): source is "Fog physical
  RGBA32 HDR" (`atmosphere_passes.cpp:424`, render size); PYR-1 on that capture (the sky exercises the 65504 clamp).
- mirrored instances: N/A — image-space pass, no instance data.
- runtime activation: the pass appears with the first raster-transport instance: tested by ticket 24's `route-toggle` through 04's
  `tools/f16_activation_check.sh` (R26), which is also the run that exercises this ticket's deferred frames (no `--pipeline-sync`); here
  the only requester is a launch flag, which cannot change inside a run.
- partial render: N/A — compute pass, no parameter buffer.
- async-compute and graph-transients: `pyr-checker@async` (`--debug-async-compute`) and `@transients` (`--debug-graph-transients`):
  validation silent, levels 0 ULP against the plain run.
- split encoding: N/A (acts only on the indexed Forward pass).
- scenes without the feature (directive S9, on the visibility path): the Sponza D2 command (decision 13, `--render-path visibility`),
  `tools/f15_check.py --run --expect green --only base-grid-sun --only specular-grid-env --only transmission-rtoff` (F15 material
  scenarios) and `tools/f13_f14_check.py --run --only fog-slicing --only fog-homogeneous-oracle` (F13/F14 corpus subset): pass name absent
  from `--dump-graph` and from report `passes`, `pyramid_bytes` 0, `pyramid_deferred_frames_total` 0, no pyramid descriptor requested,
  0 px against 01b; `tools/visual_check.sh` 0 px stays the forward-path regression, not the absence proof.

Reference: `tools/f16_raster_reference.py pyramid` (ticket 25: numpy float32 twin of the two kernels, written from decision 12 and this
text, never from the MSL, applied to the engine's own previous level as PYR-1 states; deterministic, no noise). Independent validation of
the twin is ticket 25's (constant image, impulse response, partition of unity, on synthetic images); here the portable header's doctests
give the same three properties for the weights.

Gates (frozen; decision 12, verbatim; directive R3):
- [x] PYR-1 pyramid — reference: an independent twin of the {1,3,3,1}/8 filter applied to the engine's own previous level; metric: level
      0 vs the clamped source rounded to half; level l >= 1 vs the twin; threshold: level 0: 0 ULP; levels >= 1: relative <= 2^-10 with
      absolute floor 2^-14 — negative control: 2×2 box reduce (`--debug-opaque-pyramid-corrupt box`; expected failing value: on level 1
      about 11 % of the texels — every texel within one cell edge of a 2.0 / 1.0 boundary at 35.6 px cells — differ from the twin by 1/8
      of the contrast or more, i.e. relative errors of several per cent, far above 2^-10). Key `pyr-checker@levels`, and its variants
      `@overflow`, `@apple9`, `@rt`, `@temporal`, `@f14`, `@async`, `@transients` (each evaluated on its own captures).
Ticket-specific acceptance:
- [x] doctests of `opaque_pyramid_math.h` and the graph doctest pass on Linux and macOS. — final battery (attempt 6): ctest 182/182 on macOS (row 2.1, a2eb6287); no Linux run in this battery
- [ ] presence (R20): a run of `pyr-checker` with `--debug-opaque-pyramid` and `--no-pipeline-archive`, WITHOUT `--pipeline-sync`, 60
      frames: no crash, 0 validation messages, the pass absent on the first frames and present afterwards (graph dump per frame of the
      report's `passes`), `pyramid_deferred_frames_total` > 0 and equal to the number of frames without the pass, exactly one extra
      `FrameGraphCompile` when the pipelines become final — negative control: the same run with `--pipeline-sync` reports
      `pyramid_deferred_frames_total == 0`. — open at the final battery (attempt 6): no battery key or step runs the non-synchronous presence run: `tools/f16_pyramid_check.py` runs its arms with `--pipeline-sync` and asserts `pyramid_deferred_frames_total` 0
- [ ] absence (directive S9): the visibility-path set of the matrix — Sponza D2 graph dump without a pyramid pass, the F15 and F13/F14
      runs' reports with `pyramid_bytes == 0` and unchanged `PIPELINES requests`; descriptor count of scenes without the flag unchanged
      (`archive_check` "full": no miss, no new compile); `tools/visual_check.sh` 8 benches 0 px (regression) — negative control: the same
      Sponza command with `--debug-opaque-pyramid` must show the pass in `--dump-graph` (the absence check can fail). — open at the final battery (attempt 6): the Sponza D2 dump, the F15 / F13-F14 `pyramid_bytes == 0` reports and the flagged-Sponza control have no step; only the flag-off arm of `f16_pyramid_check.py` (levels, bytes, deferred 0) and row 4 (0 px x4) cover part of it
- [ ] level capture path (review m3): `pyr-checker@levels` captures every level 0..10 at its own size (1280×720 → 640×360 → … → 1×1;
      1920×1080 → … → 1×1, the odd sizes 45 → 22 and 135 → 67 included) without the size exception; the `hdr` capture of `pyr-checker`
      is byte-identical before / after this ticket (the existing kernel untouched) — negative control: the level-1 capture with the slot
      left at the render size (the pre-change rule, local patch, recorded, not committed) must throw `invalid_argument` and exit 1. — open at the final battery (attempt 6): `pyr-checker@levels` captures all levels without the size exception (18.1 PASS, `box` control fails) but the hdr capture before / after this ticket and the local-patch negative control (level-1 slot at the render size) have no step
- [ ] validation layers silent with the flag (API + shader validation; `tools/visual_check.sh` with `EXTRA_ARGS`). — open at the final battery (attempt 6): no step runs the `pyr-checker` keys under API + shader validation (`tools/f16_pyramid_check.py` sets no validation environment; 22.1 validates the capture keys only)
- [x] budget of decision 13: "Opaque colour pyramid at 1080p <= 0.50 ms, <= 24 MiB" — GPU p50 of the pass's own `passes[]` entry in the
      B arm of the band tool's rotation (pyramid only: the depth copy is 23b's row) and `pyramid_bytes`. — final battery (attempt 6): met in the 2026-12-06 rerun on the same binary (`docs/perf-log.md:1731-1740`, row 5: 0.075 ms, 21.093 MiB); 24.5 of window 3 hit its 7200 s step timeout

Feasibility: PYR-1 level 0 is a clamp and one half rounding on both sides — exact UNDER TWO PRECONDITIONS (review m13), checked on the
first capture of `pyr-checker@rt` and `@f14` (the RGBA32F sources; on the RGBA16F unlit chain level 0 is a copy): (i) the GPU's float →
half conversion on the texture write rounds to nearest even, as the twin's numpy `astype(float16)` does (MSL's default conversion
rounding; not measured yet); (ii) the non-finite → 0 rule survives the fast-math build (guaranteed by the bit-pattern test above, not by
`isfinite`). The check: level 0 against the twin at 0 ULP on those two captures before any other level is evaluated; a mismatch stops the
ticket for a rounding analysis (the precondition is a fact to establish, never a reason to relax PYR-1). A level >= 1 texel is a float32 sum of 16 products of
half inputs rounded once to half (relative 2^-11) on the engine side and evaluated in float32 by the twin: the difference is one half
rounding plus float32 summation order (below 2^-20), inside 2^-10 with the 2^-14 floor for near-zero texels. Memory: 1920×1080 RGBA16F is
15.82 MiB, the full chain 21.09 MiB (ratio 4/3) plus heap alignment: under 24 MiB (the depth copy has its own row, decision 13). Work: 2.07 M
level-0 texels copied and 0.69 M reduce texels × 16 reads = 11 M reads; the Hi-Z build (same structure) is far below 0.1 ms; estimate
0.15–0.30 ms. The reduce of level l reads only level l-1, ordered by the Dispatch → Dispatch barrier Hi-Z already relies on.

Identity: 0 px (8 bit) on every existing check without the flag, both resolve modules (exact and fast), no shading code changes; with
the flag the HDR chain is untouched: 0 ULP on `--capture-linear-signal hdr`.
Determinism: bit-reproducible (two runs, every level byte-identical).
Cost: estimate 0.15–0.30 ms and 21.1 MiB at 1080p, budget <= 0.50 ms / <= 24 MiB (decision 13), measured through the band tool's rotation
(R24: arms `pyr-checker` 1920×1080 without the flag = A, with `--debug-opaque-pyramid` = B; no debug check in either arm, R18; the flag
only forces presence). D2 band: the pass is absent on Sponza D2 and no shader Sponza runs changes; the band is still run once with
`tools/f16_band.py` at its default (owner H1: 5-replica paired rotation, median of the per-replica GPU p95 deltas <= 0.10 ms, absolute
<= 16.67 ms, quiet gate), because the binary gains two pipeline sources. Struct growth: none beyond ticket 02's frozen table; `GraphKey`
+8 bytes (host only).

Commands (one GPU process at a time; captures with `--pipeline-sync` except the presence run, the report must show `fallbackDraws == 0`;
the runner takes the GPU lock itself and is never wrapped in `gpu_lock.py`):
- `cmake --build build/linux && ctest --test-dir build/linux -R "opaque_pyramid|render_graph"`;
  `cmake --build build/linux --target metal_syntax_check` (2 min, no GPU; covers `linear_capture.cpp`).
- absence (S9): `python3 tools/gpu_lock.py build/release/phosphor <Sponza D2 arguments> --frames 8 --dump-graph build/f16-check/t23/d2.dot
  --report build/f16-check/t23/d2.json`; `uv run ... python -I tools/f15_check.py --run --expect green --only base-grid-sun --only
  specular-grid-env --only transmission-rtoff --out build/f15-t23`; `python3 -I tools/f13_f14_check.py --run --only fog-slicing --only
  fog-homogeneous-oracle --out build/f13f14-t23` (about 8 min GPU).
- PYR-1 and its control: `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --expect green
  --only pyr-checker@levels --out build/f16-check/t23` (12 captures + 12 control captures of about 5 s each, 2 min GPU); the per-capture
  command the runner prints is `build/release/phosphor --scene procedural --bench 2 --material-scenario pyr-checker --render-path
  visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off
  --post --upscaler native --resolution 1280x720 --frames 4 --warmup 0 --fixed-timestep --no-ui --no-vsync --offscreen --pipeline-sync
  --debug-opaque-pyramid --capture-linear <dir>/level$N.pfm --capture-linear-frame 3 --capture-linear-signal opaque-pyramid
  --capture-linear-level $N --report <dir>/report$N.json` (and the `opaque` capture).
- the matrix variants: `... tools/f16_check.py --run --expect green --only pyr-checker@overflow --only pyr-checker@apple9 --only
  pyr-checker@rt --only pyr-checker@temporal --only pyr-checker@f14 --only pyr-checker@async --only pyr-checker@transients --out
  build/f16-check/t23` (about 4 min GPU).
- presence run: `python3 tools/gpu_lock.py build/release/phosphor <the pyr-checker command without --pipeline-sync and without the
  capture> --frames 60 --no-pipeline-archive --report build/f16-check/t23/presence.json` (20 s), then its `--pipeline-sync` twin.
- archive: run once with `--harvest-pipelines build/f16/pyr/raw.json`, normalise with `jq -S '.libraries |= map(.path =
  "@PHOSPHOR_METALLIB@")'`, then `python3 tools/filter_pipeline_harvest.py RAW --constant 28 --function opaque_pyramid_level0 --function
  opaque_pyramid_reduce --function capture_linear_hdr_level --skip-present shaders/pipelines.mtl4-json --output KEPT` (`--constant` is a
  required argument of the tool, `tools/filter_pipeline_harvest.py:107`; `--function` keeps the three constant-free kernels, `:108`), `python3
  tools/merge_pipeline_harvests.py --output MERGED shaders/pipelines.mtl4-json KEPT`, `jq -S . MERGED > shaders/pipelines.mtl4-json`;
  `tools/archive_check.sh build/release build/reference-release`, `tools/hitch_check.sh build/release`.
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` (also with `EXTRA_ARGS=--debug-async-compute`
  and `EXTRA_ARGS=--debug-graph-transients`), about 6 min each, validation layers on.
- budget (quiet machine, display on, AC power): `python3 -I tools/f16_band.py run --out build/f16-band/t23-pyramid --arm
  a=build/release/phosphor --arm b=build/release/phosphor` with the arm extra arguments of 01a (A: the `pyr-checker` command at 1920×1080
  `--frames 256 --warmup 128 --gpu-timing-serial --no-vsync` without capture; B: the same plus `--debug-opaque-pyramid`); read the pass's
  own `passes[]` entry of the B arm. D2 band: `python3 -I tools/f16_band.py run --out build/f16-band/t23 --arm
  base=build/f16-base/phosphor --arm new=build/release/phosphor` (default replicas and statistic). Battery: about 30 min of GPU in total;
  `tools/battery_pause.py --rest 120 --low 40 --high 60` between blocks.

Timebox and fallback: 1 day. If a transient with a mip chain cannot be written level by level inside one pass (graph or driver),
fallback fixed now: the pyramid becomes a persistent texture owned by `OpaquePyramid` and imported per frame (the Hi-Z arrangement,
`src/platform/metal/mesh_renderer.cpp:459-463`), same kernels, memory counted in RenderTargets; reported as a deviation. PYR-1 is not
relaxed by the fallback.

Out of this ticket: who requests the pass in product scenes (24); filling `GPUTransparencyParams::pyramidLevels`, the sampling rule and the
level-of-detail formula (26); the twin itself and its synthetic validation (25); the opaque depth copy (23b); the per-feature cost table
(45).

Effect on existing checks: `tools/visual_check.sh`, the F13/F14 corpus, `tools/f15_check.py` (all keys, default `--transmission auto`)
and Sponza D2 never set the flag and have no raster transport: the pass is absent (proved by the graph dump and by `pyramid_bytes == 0`
in each report), 0 px, 0 ms; the two new pipelines are requested only when the pass is requested, so `PIPELINES requests` of those runs
is unchanged.

## Proposed additions (for the planner)
- None. (The round-2 request is applied: 02's table has `GPUOpaquePyramidParams::corrupt` at 24 and the `OPAQUE_PYRAMID_CORRUPT_*`
  constants; the Contracts text above cites them.)

## Round 1 changes
M2 (fixture and temporal variant run with `--reflections off`, unlit path, N10), M5 / N12 (capture names only, no ids), M10 / A1
(band at the tool's default, H1 wording), m4 (Blocks / Blocked by aligned; 01, 03, 04 added per N17), m9 (report fields listed for 03),
m15 (runtime activation moved to ticket 24 with ticket 22's script), A6 (denoised mode refused), A8 / B1 (no depth written beside
level 0; budget row of the pyramid only); PYR-1 control now has a numeric expected value.

## Round 2 changes
- Glass review M1 / directive R3 / decals review M6 / R25: PYR-1 is GATED verbatim (level 0: 0 ULP; levels >= 1: relative <= 2^-10,
  floor 2^-14; control `box`) as the runner key `pyr-checker@levels` and its variants; the former "no decision-12 gate" text and the
  PYR-1 proposal are removed. Dependency 25 added (the twin PYR-1 needs); the edge 25 ← 23 is removed in 25 (glass review m4, R5: the
  `pyramid --compare` acceptance moved here).
- Glass review B1 / R11: `pyr-checker` declares environment 0 (unlit backdrop), so `--reflections off --lighting-denoise off` is accepted
  by `launch_options.cpp:1391` and the fixture is what it says; the MetalFX-temporal variant stays on the unlit path.
- Glass review m4: `GPUTransparencyParams::pyramidLevels` is filled by 26 (first consumer), so no 09a dependency.
- Glass review m16: 03's table now refuses `--debug-opaque-pyramid` with `--lighting-denoise metalfx`; the matrix cites it.
- Directive R20 / decals review M1 (presence before final pipelines): the pass is present only when both pipelines are final;
  `pyramid_deferred_frames_total` (03) counts the other frames; presence acceptance run without `--pipeline-sync`.
- Directive R1: the box switch reads a named word requested from 02 instead of `pad[0]` (Proposed additions).
- R24 / R18: budget measured through the band tool's rotation with a flag-free A arm; no debug check in a timing arm.
- R19: every command checked against `src/core/launch_options.cpp` (`--lighting restir` with `--rt on`; environment 0 with denoise off;
  temporal upscaler without any lighting option).
- Ticket 01 is split (directive R6): "01" in "Blocked by" is now 01a (lock, band tool, `tools/f16_exact.sh`) and / or 01b (baselines).

## Round 3 changes
- Review m3 / directive S13: the level capture path is owned here and named in Contracts — slot sized at the level (`engine.cpp:1873`),
  level-aware size check (`linear_capture.cpp:135-138`), a new `capture_linear_hdr_level` kernel reading the whole mip chain by mip index
  (no texture view), the existing capture kernel and descriptor byte-identical; acceptance with a failing control; +1 descriptor.
- Review m13: PYR-1 level 0's "0 ULP" rests on two preconditions (RNE float → half on the texture write; non-finite → 0 under fast math,
  now a bit-pattern test), checked on the first `@rt` / `@f14` capture before anything else.
- Review m4 / directive S5: `--variant overflow` is 04's own; `pyr-checker` has no transparent instance; 13b is not an edge.
- Review m12 / directive S14: size exception argued in the Status line, split point (23c) named.
- Directive S9: absence on the visibility path (Sponza D2, F15 material scenarios, F13/F14 fog cases) with a failing control; the stale
  02 proposal is removed (applied).

