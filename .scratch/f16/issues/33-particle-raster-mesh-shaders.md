# 33: Particle raster with mesh shaders into the Transparency pass (PAR-4)
Roadmap: F16.3   Blocked by: 09 — the Transparency pass, its accumulation target, the blending-array insertion function and the composite (and through it 07: imageblock fields of the pipeline descriptor); 32 — the draw order list   Blocks: 35
Status: ready — not started.

Objective: particles of the pool are drawn by one indirect mesh draw into the Transparency pass, after the blended
surfaces, in the draw order of ticket 32, as view-plane-aligned quads with the analytic soft disc, alpha-blended
(blending-array insertion) or additive (a blending row with transmittance 1); the linear capture equals the CPU
raster of the read-back pool composited in sorted order (PAR-4). Particles are unlit, unfogged and without soft
fade in this ticket (ticket 35).

Appearance contract (normative; the reference implements exactly this text):
- life fraction `f = age / lifetime` (computed in the mesh stage; the image path is not bit-gated);
  `(colour, opacity) = mix(colorStart, colorEnd, f)` (`GPUEmitter`, ticket 02; premultiplication happens in the
  fragment), world radius `R = size × mix(1, sizeEnd / sizeStart, f)` (`GPUParticle::size` is the radius at birth).
- quad: centre `x`, corners `x ± R·right ± R·up` with `right`, `up` = rows 0 and 1 of the view matrix
  (view-plane aligned: all four corners share the centre's depth, so the row depth of a particle is one value and
  `uv ∈ [−1, 1]²` is affine on screen). A particle whose centre view depth is below the near plane is not drawn.
- coverage `w(r²) = (1 − r²)²` for `r² = dot(uv, uv) < 1`; the fragment is discarded for `r² >= 1` (a discarded
  fragment leaves the rows unchanged, decision 02).
- alpha particle: row (premultiplied `colour·a`, transmittance `1 − a`) with `a = opacity·w`. Additive particle:
  row (`colour·a`, transmittance 1). Row depth = the fragment depth (reverse-Z). Equal depths: the later
  submission goes in front (decision 02), i.e. the later entry of the draw order.

Contracts touched:
- new `shaders/particles_raster.metal` (glob `cmake/App.cmake:53`): `particle_mesh` — no object stage,
  `PARTICLE_GROUP` = 32 threads per threadgroup, thread `t` emits the 4 vertices and 2 triangles of particle `order[group × 32 + t]`
  (`metal::mesh<…, 128, 64, topology::triangle>`), `group = tg.y × grid.x + tg.x` from a 2D grid, as
  `meshlet_mesh_direct` (`shaders/meshlet.metal:618-632`); out-of-range and near-culled particles emit a
  degenerate quad; one thread sets the primitive count and adds it to an emitted-primitive counter (the pattern
  of `meshlet.metal:610-613`). `particle_fs` — includes `renderer/oit_layout.h` and calls the insertion function
  that ticket 09 owns (never a copy of it); every imageblock member is in raster order group 0 by 09's struct.
- `shaders/particles.metal`: kernel `particle_draw_args` (one thread): `groups = ceil(alive / 32)`, arguments
  `{min(groups, 32768), ceil(groups / 32768), 1}` — the 2D-grid rule (`meshlet.metal:155-159`; CLAUDE.md "Mesh
  grids without an object stage need 2D grids"). The formula lives in `particle_math.h` (`particleGridArgs`) with
  a doctest; with the maximum capacity 1 048 576 the grid is at most 32768 × 1.
- pipelines: one Mesh descriptor `{"", "particle_mesh", "particle_fs"}`, `mesh = {0, 32, 0, 0}`
  (`src/pipeline/pipeline_desc.h:54-59`; the no-object precedent is `src/platform/metal/mesh_renderer.cpp:63-66`),
  colour output and imageblock fields exactly those of the Transparency pipelines of ticket 09, no function
  constant; one Compute descriptor `particle_draw_args`. Targeted archive update as in ticket 31 with
  `--function particle_mesh --function particle_fs --function particle_draw_args`; +2 descriptors.
- graph: "Particle order" (32) gains the `particle_draw_args` dispatch and the write of "Particle draw
  arguments" (in the order-lists import; with `--particle-sort off` the dispatch moves to "Particle step").
  The Transparency pass (module of ticket 09) declares, when an emitter exists: `b.read(order lists,
  Usage::IndirectArgs, StageObject | StageMesh)`, `b.read(pool current, Usage::ShaderRead, StageObject |
  StageMesh)`, `b.read(counters, …)` — mesh indirect arguments and mesh-stage reads of compute data are ordered at
  Object|Mesh, never Vertex (`mesh_renderer.cpp:494-498`, `src/renderer/meshlet_layout.h:34-36`), a queue
  barrier hoisted to the start of the standalone encoder; no barrier with a fragment or tile producer inside the
  encoder (`src/rendergraph/barrier_plan.h:62-64,80-81`). The draw is `drawMeshThreadgroups(args address,
  Size(0,0,0), Size(32,1,1))` (`mesh_renderer.cpp:738-739`) after the blended-surface draws, with cull mode none
  set through the tracked state (`mesh_renderer.cpp:705-718`; a redundant state change is a validation error).
- presence: the Transparency module's presence set gains "emitter" (`EmitterTable` not empty and
  `--particles on`); its `version()` is already in the graph key by ticket 09/22. "Particle step" and "Particle
  order" drop their `setSideEffect()`: the Transparency pass is their reader.
- runtime activation: while the mesh pipeline is not ready the draw is skipped and counted in
  `transparency.deferred_draws_total` (schema 13, ticket 03); the simulation keeps stepping.
- report: `transparency.deferred_draws_total` counts skipped particle draws; `particles.drawn_last` = emitted
  primitives / 2 (proposed field, see below).
- reference tool: new `tools/f16_particles_reference.py` (follows the conventions of `tools/f15_reference.py`:
  written from this ticket's text, numpy only): inputs = the snapshot camera of `--export-reference`, the pool
  and order dumps of ticket 31/32 at the capture frame, the emitter table, and the engine's capture with
  `--particles off` as background; float64; per pixel centre it evaluates every covering particle, sorts by
  exact view depth (ties by draw-order position), composites back to front over the background; `--control
  pool-order` composites in pool order. Unit tests in `tools/test_f16_particles_reference.py`.
- bench and runner: scenarios `particles-image-sparse`, `particles-image-dense`, `particles-budget` in the
  ticket-04 bench table and `tools/f16_check.py` (`SCENARIOS`; `THRESHOLDS["PAR-4"]` copied by 04 from decision 12).

F16 path matrix:
- meshlet: the gated captures.
- indexed overflow: sparse key with `--debug-meshlets 1 --debug-meshlets-corrupt count`: pool, order and
  draw-argument dumps byte-identical to the meshlet run, PAR-4 evaluated against the same reference with that
  run's own `--particles off` background.
- forced Apple9: sparse key with `--force-family apple9`: `fallbackDraws == 0`, PAR-4 passes, 0 px (8 bit)
  against the default-family capture.
- `--rt on/off`: sparse key with `--rt on`: 0 px against `--rt off` (unlit particles, unlit backdrop).
- reconstruction: native = the gated captures. MetalFX temporal (unlit path): one sparse run with `--upscaler
  temporal`, capture signal `reactive` (`src/core/launch_options.cpp:748`): the mask is non-zero exactly on
  covered pixels (the value rule belongs to ticket 20). MetalFX denoised: N/A — owner item B3, ticket 21.
- fog / atmosphere / clouds: N/A here — fixtures run with all three off; ticket 35.
- mirrored instances: N/A — particles are not instances; quads are drawn with cull mode none.
- runtime activation: key `particles-image-late` (emitters created at frame 60, no `--pipeline-sync` on this one
  run): `deferred_draws_total > 0` and constant after the pipeline is ready, final image 0 ULP against the `--pipeline-sync` capture of the same frame.
- partial render: `particles-budget` (131 072 triangles) and its 1 048 576 variant run twice each: captures
  byte-identical run to run and the partial-render handling of ticket 12 holds (its counter is reported); if
  decision 03 is still open when this ticket runs, the result is recorded as open, not as a pass.
- async-compute and graph-transients: sparse key with each flag: 0 px against the plain capture.
- scenes without the feature: `visual_check` 0 px; a scene with a blended material and no emitter: capture
  0 ULP before/after this ticket; `--particles off` on the sparse key: 0 ULP against the same scene without
  emitters.

Fixtures (all: `--bench 2 --material-scenario <name>`, camera (0, 1.5, 6) → target (0, 1.5, 0), fovY 60°,
1280×720, one unlit opaque backdrop quad 12×7 m at z = −3, base colour 0.25, no lights, `--rt off --shadows off
--lighting legacy --gi off`, fog/atmosphere/clouds off, `--fixed-timestep`, `--frames 120 --warmup 0`, capture
and dumps at frame 119; the two image fixtures have static particles: velocity 0, spread 0, jitters 0, gravity
scale 0, drag 0, lifetime 60–60 s, shape BOX):
- `particles-image-sparse`: three emitters, box centre (0, 1.5, 0), half extent (2.5, 1.2, 1.0), rate 2 /s each
  (4 particles each, 12 in all), `sizeStart = sizeEnd` = 0.5 m radius (about 52 px), seeds 21/22/23; colours
  (4, 0.5, 0.5), (0.5, 3, 0.5), (0.4, 0.6, 5), opacity 0.6 / 0.4 / 0.8; the third emitter additive. At most 4 fragments per
  pixel expected (reported by the reference).
- `particles-image-dense`: four emitters, same box with half extent (2.0, 1.0, 1.0), rate 2 /s each (16
  particles), radius 1.6 m (about 166 px), opacity 0.35, colours (3, 1, 0.5), (0.5, 2, 1), (1, 0.5, 4),
  (2, 2, 2), seeds 31–34, all alpha: pixels with more than 4 fragments exist (fraction reported).
- `particles-budget` (cost only): one emitter, box centre (0, 1.5, −4), half extent (4, 2, 2), rate 32 768 /s,
  lifetime 2–2 s (65 536 alive from step 120), radius 0.0215 m (about 4 px across at 10 m, 1920×1080), opacity
  0.3, moving: velocity (0, 0, 0.2), spread 1.0 rad, gravity scale 0; `--resolution 1920x1080 --frames 384
  --warmup 128 --gpu-timing-serial`.

Reference: `tools/f16_particles_reference.py` (above), deterministic (noise 0). Modelled approximations: none
beyond the appearance contract (the reference composites every fragment in exact order; the blending-array merge
is the engine's declared approximation). Independent validation of the reference: (a) one particle alone: the sum
of its alpha over pixels equals `opacity·π R²/3` within 0.1 % (closed form of `(1 − r²)²`); (b) two particles
with opacity 1 at their centres: the centre pixel equals the nearer colour.

Gates (frozen, decision 12):
- [ ] PAR-4 image — reference: CPU raster of the read-back pool (analytic disc alpha at pixel centres)
      composited in sorted order; metric: `e` over covered pixels minus a 1-pixel band; threshold: p99 <= 1 %;
      negative control: particles composited in pool order when depth ordering is on (`--control pool-order`,
      must exceed the bound). Evaluated on `particles-image-sparse` and on `particles-image-dense`. Band =
      pixels within 1 px of any particle rim; common rule: the gate is void if the ROI keeps less than 90 % of
      the covered pixels (estimated excluded: 6 % sparse, 8 % dense).
Ticket acceptance:
- [ ] `particles.drawn_last == alive_last` on the three fixtures and on the 1 048 576 variant (every particle in the
      frustum), i.e. the 2D grid launched every threadgroup.
- [ ] dense fixture with `--particle-sort off`: `e` p99 and max reported next to the sorted result (declared,
      not gated, as OIT-5 does for unsorted submission).
- [ ] before any GPU capture the reference reports `same_slice_pairs == 0` for the dense fixture at frame 119
      (CPU only; a non-zero value changes the seed before measurement, recorded in the ticket).
- [ ] two runs: captures byte-identical; `gpu_allocations == 0`; `fallbackDraws == 0`; 0 validation messages
      (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`, sparse key, archive off as validation requires);
      `archive_check`, `hitch_check`, `pipelines script` green.

Feasibility: sparse — at most 4 fragments per pixel, so the blending array is exact up to half-float rounding
(2^-11 per row, decision 12) and independent of order; the quad is view-plane aligned, so the interpolated `uv`
at a pixel centre is the reference's analytic value up to float rounding. Dense — the stream is back to front by
slice, a sorted stream is composited exactly by merging the two farthest rows (decision 02), and the frozen seed
has no two particles in one slice; up to 12 merges accumulate at most 12 × 2^-11 = 0.6 % in the worst case. The
control fails because about 30 % of the covered pixels of the sparse fixture hold two or more particles of
different colour whose pool order is not their depth order. What could break it: perspective interpolation of
`uv` (excluded by the aligned quad), a rim band wider than estimated (then the gate is void and the fixture is
redesigned, never the threshold).

Identity: scenes without emitters 0 px 8 bit and 0 ULP for scenes that already had a Transparency pass; resolve
module unchanged. Determinism: bit-reproducible image with the same seeds, camera and timestep.
Cost: estimate for `particles-budget` (65 536 alive, 4×4 px, unlit, ordered): mesh stage + fragments + row
insertion 0.6–1.2 ms against the frozen budget "raster + rows <= 1.5 ms" (decision 13), measured as the GPU p50
delta `--particles on` vs `off` minus the simulation and ordering passes (per-pass times). The 1 048 576 case is
measured and reported, not gated. Memory: +12 bytes of arguments. D2 band: not triggered (Sponza has no
Transparency pass); proof by descriptors and pass list. Struct growth: none.
Commands (GPU lock `/tmp/phosphor-gpu-verification.lock`, one process at a time, `--pipeline-sync` on every
capture; about 30 min GPU, battery above 40 %):
```
cmake --build build/release && ctest --test-dir build/release --output-on-failure
python3 -I tools/test_f16_particles_reference.py
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --expect green \
   --only particles-image-sparse --only particles-image-dense --out build/f16/t33       # 4 captures, ~1 min
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --evaluate \
   --only particles-image-sparse --out build/f16/t33                                      # no GPU
tools/visual_check.sh build build/reference
EXTRA_ARGS=--debug-async-compute tools/visual_check.sh build build/reference
EXTRA_ARGS=--debug-graph-transients tools/visual_check.sh build build/reference
tools/archive_check.sh build/release build/reference-release && tools/hitch_check.sh build/release
```
plus the `particles-budget` pair (`--particles on` / `off`) with the command of ticket 32.
Timebox and fallback: 1.5 days. If the mesh draw cannot reach the budget, the fallback is the measured cost
reported as a partial ticket to the owner (decision 13 rule); a compute raster is not in scope.
Out of this ticket: lighting, fog, soft fade (35); collision (34); the reactive value rule (20); the denoised
route (21); the hitch bound (22); partial-render policy (12).

Effect on existing checks: `tools/visual_check.sh` (three runs above), the F13/F14 corpus and
`tools/f15_check.py` have no emitter: the particle draw, its pipeline request and its reads are declared only
while an emitter exists, so pass list, descriptors and images are unchanged (0 px, 0 ms); proof by the runs
above, `tools/f15_check.py --run --expect green --only base-grid-sun --only specular-grid-env`, and the
additions-only `jq` diff of `shaders/pipelines.mtl4-json`. The F16 keys of tickets 09–14 are re-run
(`tools/f16_check.py --run --expect green` on the OIT keys): 0 ULP, since their scenes have no emitter.

## Proposed additions (for the planner)
- Report field `particles.drawn_last` (ticket 03's `particles` object has no drawn count).
- PAR-4 names no depth-tie band. Proposed: exclude pixels covered by two particles of the same depth slice
  (ticket 32), reported, with the 90 % rule; this ticket avoids the question by a seed without such pairs.
- An image bound for the forced-overflow run with particles is not in decision 12 (this ticket compares dumps
  exactly and applies PAR-4 to that run).
- PAR-4 cannot be evaluated on small particles: with a 1-pixel rim band a 4×4 px particle keeps no ROI. The
  budget fixture is therefore gated only by the exact `drawn_last == alive_last` count.
