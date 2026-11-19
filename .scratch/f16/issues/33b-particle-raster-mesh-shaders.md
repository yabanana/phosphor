# 33b: Particle raster with mesh shaders into the Transparency pass (PAR-4, PAR-4b)
Roadmap: F16.3   Blocked by: 33a — the appearance contract, the reference and the red keys; 09a / 09b — the Transparency pass, its
accumulation target, the blending-array insertion function, the composite and the serving rule for deferred draws (through it 07:
imageblock fields of the pipeline descriptor); 12 — the counted transparent-triangle word and the cap constant (A3, m14); 32 — the draw
order list; 31a — pool and counters; 03 — option value `--debug-particles-corrupt skip-group` and the report field
`particles.drawn_last`; 01, 04 — GPU lock, baselines, runner   Blocks: 35a, 35b, 45
Status: ready (round 1 corrected). Split of ticket 33 (directive N16): this part is the engine raster.

Objective: particles of the pool are drawn by one indirect mesh draw into the Transparency pass, after the blended surfaces, in the draw
order of ticket 32, as view-plane-aligned quads with the analytic soft disc, alpha-blended (blending-array insertion) or additive (a row with
transmittance 1), counted against the 4 M transparent-triangle cap; the linear capture equals the reference of 33a (PAR-4) and the drawn
count equals the reference count (PAR-4b). Particles are unlit, unfogged and without soft fade in this ticket (35a, 35b).

Contracts touched:
- NEW `shaders/particles_raster.metal` (glob `cmake/App.cmake:53`): `particle_mesh` — no object stage, `PARTICLE_GROUP` = 32 threads per
  threadgroup (one SIMD-group), thread `t` emits the 4 vertices and 2 triangles of particle `order[base + group × 32 + t]`
  (`metal::mesh<…, 128, 64, topology::triangle>`), `group = tg.y × grid.x + tg.x` from a 2D grid, as `meshlet_mesh_direct`
  (`shaders/meshlet.metal:618-632`); `base` and `n` (the drawn range of 33a's cap rule) are read from the argument block; a thread whose
  index is outside `[0, n)` or whose particle is near-culled emits a degenerate quad; `valid = in range && not near-culled`; one atomic add
  per threadgroup of `simd_sum(valid)` to the drawn counter (M8: only the quads actually emitted are counted, not `primitives / 2`); one
  thread sets the primitive count (the pattern of `meshlet.metal:610-613`). `particle_fs` — includes `renderer/oit_layout.h` and calls the
  insertion function that ticket 09b owns (never a copy of it); every imageblock member is in raster order group 0 by 09b's struct (A4).
  Corruption `skip-group` (through `GPUParticleParams::corrupt`, ticket 02): threadgroup 0 emits nothing and counts nothing.
- `shaders/particles.metal`: kernel `particle_draw_args` (one thread): reads `alive`, the frame's transparent triangle count `S` of ticket
  12 (written in "Meshlet candidates" or by the indexed path) and the cap constant of ticket 12 (4 M, decision 03); `n = min(alive,
  max(0, cap − S) / 2)`, `base = alive − n`; `groups = ceil(n / 32)`, arguments `{min(groups, 32768), ceil(groups / 32768), 1}` — the
  2D-grid rule (`meshlet.metal:155-159`; CLAUDE.md "Mesh grids without an object stage need 2D grids"); adds `2 × (alive − n)` to ticket 12's
  capped counter (`transparency.capped_triangles`). The grid formula lives in `particle_math.h` (`particleGridArgs`) with a doctest; with the
  maximum capacity 1 048 576 the grid is at most 32768 × 1. The cap rule is a portable helper `particleCapRange(alive, S, cap)` with a
  doctest equal to 33a's self-test (e).
- Pipelines: one Mesh descriptor `{"", "particle_mesh", "particle_fs"}`, `mesh = {0, 32, 0, 0}` (`src/pipeline/pipeline_desc.h:54-59`; the
  no-object precedent is `src/platform/metal/mesh_renderer.cpp:63-66`), colour output and imageblock fields exactly those of the
  Transparency pipelines of ticket 09b, no function constant; one Compute descriptor `particle_draw_args`. Targeted archive update as in
  ticket 31a with `--function particle_mesh --function particle_fs --function particle_draw_args`; +2 descriptors.
- Graph: "Particle order" (32) gains the `particle_draw_args` dispatch, the read of ticket 12's triangle-count buffer (`StageDispatch`) and
  the write of "Particle draw arguments" (in the order-lists import; with `--particle-sort off` the dispatch moves to "Particle step"). The
  Transparency pass (module of ticket 09a) declares, when an emitter exists: `b.read(order lists, Usage::IndirectArgs, StageObject |
  StageMesh)`, `b.read(pool current, Usage::ShaderRead, StageObject | StageMesh)`, `b.read(counters, …)` — mesh indirect arguments and
  mesh-stage reads of compute data are ordered at Object|Mesh, never Vertex (`mesh_renderer.cpp:494-498`, `src/renderer/meshlet_layout.h:34-36`),
  a queue barrier hoisted to the start of the standalone encoder; no barrier with a fragment or tile producer inside the encoder
  (`src/rendergraph/barrier_plan.h:62-64,80-81`). The draw is `drawMeshThreadgroups(args address, Size(0,0,0), Size(32,1,1))`
  (`mesh_renderer.cpp:738-739`) after the blended-surface draws, cull mode none (the transparent stream already runs culling off, A2: no
  redundant state change, a validation error).
- Presence: the Transparency module's presence set gains "emitter" (`EmitterTable` not empty and `--particles on`); its `version()` is in
  the graph key by ticket 09a / 22. "Particle step" and "Particle order" drop their `setSideEffect()`: the Transparency pass is their reader.
- Runtime activation: while the mesh pipeline is not final the draw is skipped and counted in `transparency.deferred_draws_total` (schema
  13, ticket 03; the serving rule of ticket 22); the simulation keeps stepping.
- Report: `particles.drawn_last` = the drawn counter of the last frame (field of ticket 03, Proposed additions); `transparency.capped_triangles`
  includes the particles' share (ticket 12's field).
- Reactive mask (decision 04, N10): the composite's rule `max(existing, min(1 − ΠT, 0.9))` (ticket 20) sees particle rows like any row;
  additive rows have transmittance 1 and do not raise it (declared by N10 and ticket 03's `particles` entry).
- Consumers: 35a / 35b extend `particle_mesh` / `particle_fs`; ticket 45 (cost).

Fixtures: those of ticket 33a (`particles-image-sparse`, `particles-image-dense`, `particles-budget`, `particles-cap`, every number there).

F16 path matrix:
- meshlet: the gated captures.
- indexed overflow: sparse key + `--debug-meshlets 1 --debug-meshlets-corrupt count`: pool, order and draw-argument dumps byte-identical
  to the meshlet run, PAR-4 evaluated against the reference with that run's own `--particles off` background.
- forced Apple9: sparse key + `--force-family apple9`: `fallbackDraws == 0`, PAR-4 passes, 0 px (8 bit) against the default-family
  capture (no preset-dependent pass, N2).
- `--rt on/off`: sparse key + `--rt on`: 0 px against `--rt off` (unlit particles, unlit backdrop).
- reconstruction: native = the gated captures. MetalFX temporal (unlit path, N10: `--post --upscaler temporal`, no lighting option):
  `particles-image-sparse@temporal`, capture signal `reactive` (`src/core/launch_options.cpp:748`): the mask equals `min(1 − ΠT, 0.9)` of
  the reference's transmittance on pixels where `1 − ΠT >= 2^-11` (alpha particles), and on pixels covered only by the additive emitter it
  is 0 ULP equal to the `--particles off` capture's mask (declared: additive particles do not raise it, M9 / N10). MetalFX denoised: N/A —
  excluded from F16 (B3); particles composite with reactive 1 there (ticket 20).
- fog / atmosphere / clouds: N/A here — fixtures run with all three off; ticket 35b.
- mirrored instances: N/A — particles are not instances; quads are drawn with cull mode none.
- runtime activation: key `particles-image-late` (emitters created at frame 60, `--warmup 64 --frames 56`, no `--pipeline-sync` on this
  one run): `deferred_draws_total > 0` and constant after the pipeline is final, final image 0 ULP against the `--pipeline-sync` capture of
  the same frame (the simulation does not depend on the draw pipeline).
- partial render: `particles-cap@count` (A3, m14): `particles.drawn_last == 32 768` and `transparency.capped_triangles == 65 536` (exact, the
  contract's values); `particles-budget` (131 072 triangles) and its 1 048 576 variant run twice each: captures byte-identical run to run.
- async-compute and graph-transients: sparse key with each flag: 0 px against the plain capture.
- scenes without the feature: `tools/visual_check.sh` 0 px; a scene with a blended material and no emitter: capture 0 ULP before / after
  this ticket; `--particles off` on the sparse key: 0 ULP against the same scene without emitters.

Reference: `tools/f16_particles_reference.py` (ticket 33a), deterministic (noise 0); PAR-4b count from the same tool (`count`).

Gates (frozen, decision 12, verbatim):
- [ ] PAR-4 image — reference: CPU raster of the read-back pool (`--debug-particles-dump`, analytic disc alpha at pixel centres) composited
      in the engine's draw order; metric: `e` over covered pixels minus a 1-pixel band and a depth-tie band (two particles of one depth
      slice), on fixtures with particle radii >= 32 px; threshold: p99 <= 1 % — negative control: particles composited in pool order when
      depth ordering is on (`--control pool-order`, must exceed the bound). Evaluated on `particles-image-sparse` and
      `particles-image-dense`.
- [ ] PAR-4b small particles — reference: drawn-particle count of the budget fixture (radii of a few pixels have no ROI); metric: equal to
      the alive count after culling; threshold: exact — negative control: one particle group skipped (`--debug-particles-corrupt
      skip-group`: `drawn_last` must be lower than the reference count). Evaluated on `particles-budget@count` (and `particles-cap@count`
      with the contract's `n`).
Ticket acceptance:
- [ ] dense fixture with `--particle-sort off`: `e` p99 and max reported next to the sorted result (declared, not gated, as OIT-5 does for
      unsorted submission).
- [ ] `particles.drawn_last` on the 1 048 576 variant equals the reference count (the 2D grid launched every threadgroup).
- [ ] two runs: captures byte-identical; `gpu_allocations == 0` on `particles-budget` (warm-up 128); `fallbackDraws == 0`; 0 validation
      messages (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`, sparse key, archive off as validation requires); `archive_check`,
      `hitch_check`, `pipelines script` green.

Feasibility: sparse — at most 4 fragments per pixel, so the blending array is exact up to half-float rounding (2^-11 per row, decision
12) and independent of order; the quad is view-plane aligned, so the interpolated `uv` at a pixel centre is the reference's analytic value
up to float rounding. Dense — the stream is back to front by slice, a sorted stream is composited exactly by merging the two farthest rows
(decision 02), and the frozen seed has no two particles in one slice (33a's pre-check); up to 12 merges accumulate at most 12 × 2^-11 =
0.6 % in the worst case, under p99 1 %. PAR-4b: the count is an integer sum of per-thread validity, independent of scheduling. What could
break it: perspective interpolation of `uv` (excluded by the aligned quad), a rim band wider than estimated (then the gate is void and the
fixture is redesigned, never the threshold).

Identity: scenes without emitters 0 px 8 bit and 0 ULP for scenes that already had a Transparency pass; resolve module unchanged.
Determinism: bit-reproducible image with the same seeds, camera and timestep (under `--pipeline-sync`, ticket 31a's rule).
Cost: estimate for `particles-budget` (65 536 alive, 4×4 px, unlit, ordered): mesh stage + fragments + row insertion 0.6–1.2 ms against the
frozen budget "raster + rows <= 1.5 ms" (decision 13), measured as the GPU p50 delta `--particles on` vs `off` minus the simulation and
ordering passes (per-pass times), in the rotation of `tools/f16_band.py` (arm extra arguments). The 1 048 576 case is measured and
reported, not gated. Memory: +16 bytes of arguments. D2 band: not triggered (Sponza has no Transparency pass); proof by descriptors and
pass list. Struct growth: none.
Commands (GPU lock `python3 tools/gpu_lock.py`, one process at a time, `--pipeline-sync` on every capture except the late key; about 30 min
GPU, battery above 40 %, `tools/battery_pause.py` between blocks):
```
cmake --build build/release && ctest --test-dir build/release --output-on-failure
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --expect green \
   --only particles-image-sparse --only particles-image-dense --only particles-budget@count --only particles-cap@count \
   --out build/f16/t33b                                                                       # ~3 min
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --expect green \
   --only particles-image-sparse@overflow --only particles-image-sparse@apple9 --only particles-image-sparse@rt \
   --only particles-image-sparse@temporal --only particles-image-sparse@async --only particles-image-sparse@transients \
   --only particles-image-dense@sort-off --only particles-image-late --out build/f16/t33b
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
EXTRA_ARGS=--debug-async-compute python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
EXTRA_ARGS=--debug-graph-transients python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
tools/archive_check.sh build/release build/reference-release && tools/hitch_check.sh build/release
```
plus the `particles-budget` pair (`--particles on` / `off`) in the band tool's rotation for the cost.
Timebox and fallback: 1 day. If the mesh draw cannot reach the budget, the measured cost is reported as a partial ticket to the owner
(decision 13 rule); a compute raster is not in scope.
Out of this ticket: lighting, fog, soft fade (35a, 35b); collision (34); the reactive value rule and the clips (20); the hitch bound (22);
the cap mechanism for surfaces (12).

Effect on existing checks: `tools/visual_check.sh` (three runs above), the F13/F14 corpus and `tools/f15_check.py` have no emitter: the
particle draw, its pipeline request and its reads are declared only while an emitter exists, so pass list, descriptors and images are
unchanged (0 px, 0 ms); proof by the runs above, `tools/f15_check.py --run --expect green --only base-grid-sun --only specular-grid-env`,
and the additions-only `jq` diff of `shaders/pipelines.mtl4-json`. The F16 keys of tickets 09–14 are re-run (`tools/f16_check.py --run
--expect green` on the OIT keys): 0 ULP, since their scenes have no emitter.

## Proposed additions (for the planner)
- Ticket 03 (N15): `particles.drawn_last` (listed by the directive) and the corruption value `skip-group` of `--debug-particles-corrupt`
  (PAR-4b's control "one particle group skipped").
- Ticket 20: an additive emitter in the particle clip (`clip-particles-light`), so that the declared "additive particles: no reactive"
  is visible in the temporal metrics (M9).
- An image bound for the forced-overflow run with particles is not in decision 12 (this ticket compares dumps exactly and applies PAR-4 to
  that run).

## Round 1 changes
Split of 33 (N16); M8 (PAR-4 with the depth-tie band and PAR-4b as gates, verbatim, with the `skip-group` control; the drawn count is the sum
of per-thread validity, not `primitives / 2`), M9 / N10 (reactive check limited to `1 − ΠT >= 2^-11`; additive-only pixels keep the mask,
declared; clip addition routed to 20), m7 (partial-render column resolved: decision 03 / A3), m14 (particle triangles counted against
ticket 12's cap, `particles-cap` exact check, 12 in the header), N17 (01, 03, 04 in the header).
