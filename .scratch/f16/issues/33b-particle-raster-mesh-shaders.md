# 33b: Particle raster with mesh shaders into the Transparency pass (PAR-4, PAR-4b)
Roadmap: F16.3   Blocked by: 33a — the appearance contract, the reference and the red keys; 09a / 09b — the Transparency pass, its
accumulation target, the blending-array insertion function, the composite and the serving rule for deferred draws (through it 07:
imageblock fields of the pipeline descriptor); 12 — `MeshRenderer::setParticleCapacity(u32)` and the static budget word this ticket feeds
(directive R12), and the `oit-partial-render` geometry the `particles-cap` rig reuses; 32 — the draw-order list; 31a — pool, counters,
readiness list and held-frame state; 02 — the particle-draw slots of the "Transparency arguments" table (`TF_PARTICLE_DRAW_RANGE`,
`TF_PARTICLE_DRAWN`) and `GPUParticleDrawRange`; 03 —
option value `--debug-particles-corrupt skip-group`, report fields `particles.drawn_last`, `transparency.deferred_draws`; 01a — GPU lock, band
tool; 01b — baselines; 04 — runner   Blocks: 35a, 35b, 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device before the final battery (merges: 9f5ba83d, 33b1 6b925c78; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): PAR-4 2/2 (2/2), PAR-4b 2/2 (2/2), 15/15 owned keys (`particles-image-sparse@temporal` is registered under owner 20a in results.json); 22.33b.d PASS; key `particles-image-late` (late activation) excluded from row 18 (late / async-compile tool-rule defect, no verdict) and patched control 26.33b.c2 (no-reservation) not run; PARTIAL: `particles-image-late` has no verdict on the final binary. Planning status before writing: ready (round 3 corrected). Split of ticket 33 (directive N16): this part is the engine raster. Size (directive S14, review m12;
exception argued, split point named): one mesh function (four vertices per thread, the 2D-grid pattern of `meshlet_mesh_direct`), one
fragment that calls 09b's insertion function, a one-thread argument kernel, one reservation call, all against keys and a reference that 33a
already wrote red; the ten keys are runner invocations (about 6 min GPU) — about one agent-day. Split point if it overruns: the
`particles-cap` rig with its `no-reservation` control, the `@temporal` reactive item and the late key `particles-image-late` move to a
"33c: particle cap and activation checks" ticket; the raster, PAR-4 and PAR-4b on `particles-budget@count` stay here.

Orchestrator note (2026-11-25, after the merge and review of 32, 6df0bdd7; binding for this ticket's brief): (1) the ordering is STAGED — this ticket restores owner decision E3 by deleting the line `if (!o.particleSortGiven) return ParticleOrderMode::None; // F16 ticket 32 staging (R2)` in `particleOrderMode` (`src/renderer/particle_order_reference.cpp`), flips doctest g's "without the option" case and doctest k's `default` rig (`tests/test_particle_order.cpp`, through `allow_test_change`), removes `setSideEffect()` in `declareParticleOrderPass`, imports the Identity buffer (nothing imports it yet), and updates brief 32b's `default` rig / key `particles-pool@sort-default`; the six-point hand-off is in brief 32, R2 (it lists the effect on the 31a / 31b / 31c rigs, which then gain a sort field, five readiness pipelines and non-zero params words). (2) `ParticlePasses::orderRef()` — like `poolRef()` / `stateRef()` of 31a — is assigned in `addToGraph` and NEVER reset: after a graph built without the particle passes (emitters destroyed, a held frame) it still returns the previous graph's resource with `valid() == true`. The draw of this ticket must gate on `ParticlePasses::present()` (the review's finding), or this ticket resets the three refs at the start of every graph declaration; never gate on `orderRef().valid()` alone. (3) `particle_resim_cli` writes no `order-s<S>.bin` (it has no frame camera): a comparison against the CLI uses a stable sort of the dumped pool under the dumped params, or this ticket adds a camera to the CLI.

Orchestrator note (2026-11-26, brief 33a reviewed; binding): (1) This ticket ACTIVATES the keys `particles-image-sparse`, `particles-image-dense`, `particles-budget@count` defined by 33a (`tools/f16_keys/33a.py`, owner 33b) and retires `pending:PAR-4:33b` / `pending:PAR-4b:33b` in its own `tools/f16_keys/33b.py`. (2) Its fragment converts the contract's `ParticleRow` to an `OitRow` with half rounding AND `oitHalfRange` on every colour channel (fragment row and write-back; t not clamped), as 09b's surface fragment since be7ae2d0; `particleTint` takes a `const device GPUEmitter&` (pass `emitters[slot]` of a `const device GPUEmitter*` binding). (3) R4 of brief 33a: the view words `viewRow` / `nearPlane` are written only in Sorted mode today (`particle_passes.cpp`): the draw's near cull needs them in EVERY mode — write them in every mode. (4) The rim band of the `@temporal` case is the crossed-pixel band of 33a (R7). (5) A `late-async` rig must not treat the particle draw pipelines as fallback draws (W8-R12). (6) Inputs 33a1's backend expects from this ticket (freeze them in the brief): the capture with particles and the `--particles off` background equal to the opaque content, `particles.drawn_last` (in range and not near-culled, last frame), particle draws counted in `transparency.deferred_draws`, the `skip-group` effect, the draw consuming the same frame's `order-<f>.bin` entries [0, alive), `PIPELINES ... (draws 0)` with the particle pipelines under `--pipeline-sync`. (7) The dense fixture reaches 15 fragments per pixel (11 merges), more than the "up to 12" of the feasibility text.

Orchestrator note (2026-11-27, correctness review of 33a eefd113d; binding for this ticket's brief, which adds `tools/f16_particles_reference.py` and its test to `allow`): (1) the reference composites with the over operator strictly in `dump["order"]` (`render`, `tools/f16_particles_reference.py:387-422`); with `--particle-sort off` that order is the identity, while the engine's blending rows are depth-sorted whatever the submission order (09b's insertion rule) — so on `particles-image-dense@sort-off` the reference would be the pool-order composite (identical to the `pool-order` control: the control could not fail, and the declared e would measure the reference, not the engine). Fix in this ticket: composite back to front by particle depth with ties by draw-order position (the ticket 33a text), which equals the draw-order composite on the ROI when sorting is on (doctest i keeps holding); `order_matches_rule` judged against that rule; a CPU case where pool order differs from depth order under the identity order must separate reference and control. (2) `_check_order` must check the file size (multiple of 4) BEFORE `np.frombuffer` (`:154`): today a truncated `order-<f>.bin` raises a plain ValueError instead of `ReferenceRefused` (brief 33a item 6); add the case.

Objective: particles of the pool are drawn by one indirect mesh draw into the Transparency pass, after the blended surfaces, in the draw
order of ticket 32, as view-plane-aligned quads with the analytic soft disc, alpha-blended (blending-array insertion) or additive (a row with
transmittance 1); the pool capacity reserves 2 triangles per particle of the 4 M cap statically (ticket 12, R12), so particles are never
capped; the linear capture equals the reference of 33a (PAR-4) and the drawn count equals the reference count (PAR-4b). Particles are
unlit, unfogged and without soft fade in this ticket (35a, 35b).

Contracts touched:
- NEW `shaders/particles_raster.metal` (glob `cmake/App.cmake:53`): `particle_mesh` — no object stage, `PARTICLE_GROUP` = 32 threads per
  threadgroup (one SIMD-group), thread `t` emits the 4 vertices and 2 triangles of particle `order[range.base + group × 32 + t]`
  (`metal::mesh<…, 128, 64, topology::triangle>`), `group = tg.y × grid.x + tg.x` from a 2D grid, as `meshlet_mesh_direct`
  (`shaders/meshlet.metal:620-632`, the 2D-grid group index); the range is 02's `GPUParticleDrawRange` at `TF_PARTICLE_DRAW_RANGE`; a thread
  whose index is outside `[0, range.count)`
  or whose particle is near-culled emits a degenerate quad; `valid = in range && not near-culled`; one atomic add per threadgroup of
  `simd_sum(valid)` to word 0 of `TF_PARTICLE_DRAWN` (only the quads actually emitted are counted, not `primitives / 2`); one thread sets the primitive
  count (the pattern of `meshlet.metal:610-613`). `particle_fs` — includes `renderer/oit_layout.h` and calls the insertion function that
  ticket 09b owns (never a copy of it); every imageblock member is in raster order group 0 by 09b's struct (A4). Corruption `skip-group`
  (through `GPUParticleParams::corrupt`, ticket 02): threadgroup 0 emits nothing and counts nothing.
- Particle-draw slots (glass-particles review M3, directive R1). Frozen by 02 already: buffer 6 `GPUParticle[]` (current pool), 7
  `GPUParticleLit[]` (35a), 8 the `u32` draw-order list, 9 `GPUParticleParams`, 10 `GPUEmitter[]`; textures and slots 16–27 as the
  Transparency fragments. Also frozen by 02 in round 2 (R1, review M3), cited here by name and never declared by this ticket: buffer 13
  `TF_PARTICLE_DRAW_RANGE` binds the 16-byte `GPUParticleDrawRange` (`u32 base` (0), `u32 count` (4), `u32 alive` (8), `u32 reserved`
  (12); under R12 `base = 0`, `count = alive`); buffer 14 `TF_PARTICLE_DRAWN` binds `device atomic_uint[4]`, word 0 = particles emitted
  by the mesh stage this frame (`particles.drawn_last`), words 1–3 reserved (written by `particle_mesh` only; per-frame-slot shared buffer
  zeroed by the CPU in `prepareFrame` once the slot's previous frame has completed, read back after the frame's event like 31a's
  counters). Buffers 11 / 12 (`MR_RANGE`, `MR_LIST`) and every other slot of the particle draw stay unbound.
- `shaders/particles.metal`: kernel `particle_draw_args` (one thread): `count = alive`, `base = 0`, `alive` copied (R12: no per-frame particle cap, no read of
  the surface triangle count S, which is not bound and is 0 in emitter-only scenes); `groups = ceil(n / 32)`, indirect arguments
  `{min(groups, 32768), ceil(groups / 32768), 1}` — the 2D-grid rule (`meshlet.metal:155-159`; CLAUDE.md "Mesh grids without an object
  stage need 2D grids"); writes the `GPUParticleDrawRange` record. The grid formula lives in `particle_math.h` (`particleGridArgs`) with a doctest (`n = 0`
  → `{0, 0, 1}`, `n = 1 048 576` → `{32768, 1, 1}`, `n = 1 048 577` impossible: capacity maximum). The argument words and the range record
  live in "Particle draw arguments" inside the order-lists persistent import, zeroed at allocation through `stagingAllocate` /
  `enqueueUpload`, so a frame before the first step draws nothing.
- Static particle reservation (R12, review B2; this ticket is the single caller): when the particle module allocates its pool (scene load
  with an emitter, or the first run-time emitter: a counted structure change, 31a), the engine calls `MeshRenderer::setParticleCapacity(
  capacity)` (ticket 12), which makes `GPUMeshletCullParams::transparentTriangleBudget` = `TRANSPARENT_TRIANGLE_CAP −
  PARTICLE_TRIANGLES_PER_PARTICLE × capacity` from the next frame; scenes without an emitter keep the whole cap. Total transparent
  triangles drawn never exceed 4 194 304 whatever the drawn particle count; `transparency.capped_triangles` counts surfaces only.
- Pipelines: one Mesh descriptor `{"", "particle_mesh", "particle_fs"}`, `mesh = {0, 32, 0, 0}` (`src/pipeline/pipeline_desc.h:54-59`; the
  no-object precedent is `src/platform/metal/mesh_renderer.cpp:63-66`), colour output and imageblock fields exactly those of the
  Transparency pipelines of ticket 09b, no function constant; one Compute descriptor `particle_draw_args`, which joins 31a's readiness list
  (R20). Targeted archive update as in ticket 31a with `--function particle_mesh --function particle_fs --function particle_draw_args`; +2
  descriptors.
- Graph: "Particle order" (32) gains the `particle_draw_args` dispatch after its last dispatch (Dispatch → Dispatch barrier) and the write
  of "Particle draw arguments" (in the order-lists import; with `--particle-sort off` the dispatch moves to "Particle step"). The
  Transparency pass (module of ticket 09a) declares, when an emitter exists: `b.read(order lists, Usage::IndirectArgs, StageObject |
  StageMesh)`, `b.read(pool current, Usage::ShaderRead, StageObject | StageMesh)` — mesh indirect arguments and mesh-stage reads of
  compute data are ordered at Object|Mesh, never Vertex (`src/platform/metal/mesh_renderer.cpp:494-498`, `src/renderer/meshlet_layout.h:34-36`),
  a queue barrier hoisted to the start of the standalone encoder; no barrier with a fragment or tile producer inside the encoder
  (`src/rendergraph/barrier_plan.h:62-64,80-81`); the drawn-counter buffer is a per-frame import (`ImportPerFrame | ImportOutput`). The draw
  is `drawMeshThreadgroups(args address, Size(0,0,0), Size(32,1,1))` (`mesh_renderer.cpp:738-739`) after the blended-surface draws, with no
  state change: the transparent stream already runs culling off (A2) and the pass sets only the counter-clockwise winding (N24, R10), which
  quads with culling off do not depend on.
- Presence (directive R20): the Transparency module's presence set gains "emitter" (`EmitterTable` not empty and `--particles on`); its
  `version()` is in the graph key by ticket 09a / 22; the pass itself is present only when its own clear, resolve and composite pipelines are
  final (09a / 22). The particle draw is encoded only when the `particle_mesh` pipeline is final; otherwise it is skipped and counted in
  `transparency.deferred_draws` (spec name, ticket 03; the serving rule of ticket 22). In a held frame of 31a the draw (when final) shows the
  last stepped pool through the persistent order list and range record (a pause, never a wrong image). "Particle step" and "Particle order"
  drop their `setSideEffect()`: the Transparency pass is their reader.
- Report: `particles.drawn_last` = the drawn counter of the last frame (field of ticket 03; first user 33b, review m3);
  `transparency.deferred_draws` includes skipped particle draws (review m3: not `deferred_draws_total`).
- Reactive mask (decision 04, N10): the composite's rule `max(existing, min(1 − ΠT, 0.9))` (ticket 20a) sees particle rows like any row;
  additive rows have transmittance 1 and do not raise it (declared by N10 and ticket 03's `particles` entry).
- Bench: rig `particles-cap` (moved from 33a: it needs ticket 12's mechanism) and the keys below.
- Consumers: 35a / 35b extend `particle_mesh` / `particle_fs`; ticket 45 (cost).

Fixtures: those of ticket 33a (`particles-image-sparse`, `particles-image-dense`, every number there) and 31a's `particles-budget` (with
`/n=1048576`), plus:
- `particles-cap` (review B2, R12; partial-render column): ticket 12's `oit-partial-render` geometry and capture setup (ticket 04's camera
  (0, 1, 5) → (0, 1, 0), 1280×720, `--meshlet-cull frustum`, unlit, double-sided, environment 0; P_far 2 triangles at 4.0 m, bursts 0–3 of
  1 048 575 triangles each at 3.0 m with alpha 0, P_near 2 triangles at 2.0 m: 4 194 304 surface triangles, submission order P_far, burst
  0…3, P_near) plus 31a's `particles-budget` emitter (centre (0, 1.5, −4), view depth 7–11 m, every particle in front of the near plane) at
  the default capacity 65 536; `--frames 300 --warmup 0 --pipeline-sync --debug-particles 300 --debug-particles-dump DIR`, no
  `--debug-oit-burst`. Expected by ticket 12's suffix rule with the budget `4 194 304 − 2 × 65 536 = 4 063 232`: suffix sums from the nearest
  P_near 2, burst 3 1 048 577, burst 2 2 097 152, burst 1 3 145 727, burst 0 4 194 302 > 4 063 232 → burst 0 and P_far skipped:
  `transparency.triangles_last == 3 145 727`, `capped_triangles == 1 048 577`, `capped_instances == 2`, and `particles.drawn_last` == the
  dump's alive count (every particle drawn; admitted surfaces + 2 × capacity = 3 276 799 <= 4 194 304).
- `particles-image-late` (review M4, R13): `particles-image-sparse` with the emitters created at frame 60 (frame-keyed), `--warmup 64
  --frames 56`, capture, check and dumps at frame 119, WITHOUT `--pipeline-sync` (the only such run).

F16 path matrix:
- meshlet: the gated captures.
- indexed overflow: `particles-image-sparse@overflow` (04's `--variant overflow` switch = `--debug-meshlets 1 --debug-meshlets-corrupt
  count`; directive S5 / review m4: the particle draw is one mesh draw of the Transparency pass in every frame, independent of 13b's indexed
  draw of transparent INSTANCES, so the key waits for nothing of 13b): pool, order and draw-argument dumps byte-identical to the meshlet run,
  PAR-4 evaluated against the reference with that run's own `--particles off` background; `particles-cap@overflow`: the same counts as the
  meshlet run (12's admission is computed in overflow frames too; this key's surface bursts are transparent instances, so it needs 12's
  indexed admission, which 12 delivers on 13b: it runs once 12 is merged, a real edge already listed).
- forced Apple9: sparse key + `--force-family apple9`: `fallbackDraws == 0`, PAR-4 passes, 0 px (8 bit) against the default-family
  capture (no preset-dependent pass, N2).
- `--rt on/off`: sparse key + `--rt on`: 0 px against `--rt off` (unlit particles, unlit backdrop).
- reconstruction: native = the gated captures. MetalFX temporal (unlit path, N10: `--post --upscaler temporal`, no lighting option, so the
  launcher accepts it, `src/core/launch_options.cpp:1360`): `particles-image-sparse@temporal`, capture signal `reactive`
  (`src/core/launch_options.cpp:748`). Expected (review m12, ticket 20a's rule and bound): `max(existing, min(1 − ΠT, 0.9))` with
  `existing` = the reactive capture of the same run with `--particles off` and `ΠT` the reference's transmittance, `|captured − expected|
  <= 1/255` (one R8Unorm step, 20a's bound) on every covered pixel outside the 1-pixel rim band; pixels covered only by the additive
  emitter equal `existing` exactly (declared: additive particles do not raise it, N10) — negative control `--debug-transparency-corrupt
  reactive-off` (ticket 03, needs `--upscaler temporal`): alpha-particle pixels read `existing`, must fail. Ordering (R5): the item needs
  20a's composite rule; it runs in whichever of 20a and 33b lands second (no edge). MetalFX denoised: N/A — excluded from F16 (B3);
  particles composite with reactive 1 there (ticket 20a).
- fog / atmosphere / clouds: N/A here — fixtures run with all three off; ticket 35b.
- mirrored instances: N/A — particles are not instances; quads are drawn with culling off.
- runtime activation (review M4, R13): `particles-image-late`: `particles.deferred_frames_total >= 1` (31a: a request becomes visible at
  the next `PipelineCache::beginFrame()`), `transparency.deferred_draws` reported; the dump at frame 119 carries the run's step count `S`
  and is byte-identical to `particle_resim_cli --steps S`'s `pool-s<S>.bin` and `order-s<S>.bin` (compared by step index, not by frame);
  PAR-4 holds against the reference rendered from that run's own dump and its own `--particles off` background; `fallbackDraws == 0`; 0
  validation messages. (The round-1 claim "0 ULP against the `--pipeline-sync` capture of the same frame" is withdrawn: the two runs reach
  different step counts at frame 119.)
- partial render: `particles-cap@count` (counts above, exact); `particles-budget@count` (131 072 particle triangles reserved, S = 0) and
  `particles-budget/n=1048576@count` (2 097 152 reserved) run twice each: captures byte-identical run to run.
- async-compute and graph-transients: sparse key with each flag: 0 px against the plain capture.
- scenes without the feature: on the visibility path (directive S9): the Sponza D2 command, `tools/f15_check.py --run --expect green
  --only base-grid-sun --only specular-grid-env` and `tools/f13_f14_check.py --run --only fog-slicing --only fog-homogeneous-oracle`: no
  particle draw, no Transparency pass, 0 px against 01b; `tools/visual_check.sh` 0 px (forward regression); a scene with a blended material
  and no emitter: capture 0 ULP before / after this ticket and `transparentTriangleBudget` = the whole cap; `--particles off` on the sparse
  key: 0 ULP against the same scene without emitters; `--transparency off` on the sparse key (review m10, 31a's rule): no particle module,
  no reservation (`setParticleCapacity` is never called), `particles.reason == "transparency off"` (03), the image equals the
  scene without emitters (0 ULP).

Reference: `tools/f16_particles_reference.py` (ticket 33a), deterministic (noise 0); PAR-4b count from the same tool (`count`); the
`particles-cap` surface counts from ticket 12's portable suffix-rule twin (doctest) fed with the rig's triangle list and the budget above.

Gates (frozen, decision 12, verbatim):
- [x] PAR-4 image — reference: CPU raster of the read-back pool (`--debug-particles-dump`, analytic disc alpha at pixel centres) composited
      in the engine's draw order; metric: `e` over covered pixels minus a 1-pixel band and a depth-tie band (two particles of one depth
      slice), on fixtures with particle radii >= 32 px; threshold: p99 <= 1 % — negative control: particles composited in pool order when
      depth ordering is on (`--control pool-order`, must exceed the bound). Evaluated on `particles-image-sparse` and
      `particles-image-dense`.
- [x] PAR-4b small particles — reference: drawn-particle count of the budget fixture (radii of a few pixels have no ROI); metric: equal to
      the alive count after culling; threshold: exact — negative control: one particle group skipped (`--debug-particles-corrupt
      skip-group`: `drawn_last` must be lower than the reference count by 32). Evaluated on `particles-budget@count` and
      `particles-cap@count`.
Ticket acceptance:
- [ ] `particles-cap@count`: the surface counts above exactly — negative control `no-reservation` (local patch, recorded, not committed:
      `setParticleCapacity` not called): `capped_triangles == 0` and `capped_instances == 0`, which must differ. — open at the final battery (attempt 6): patched control `no-reservation` not run (manual patch control, 26.33b.c2); `particles-cap@count` met
- [x] dense fixture with `--particle-sort off`: `e` p99 and max reported next to the sorted result (declared, not gated, as OIT-5 does for
      unsorted submission).
- [x] `particles.drawn_last` on `particles-budget/n=1048576@count` equals the reference count (the 2D grid launched every threadgroup).
- [x] two runs: captures byte-identical; `gpu_allocations == 0` on the `particles-budget` timing arm (warm-up 128); `fallbackDraws == 0`;
      0 validation messages (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`, sparse key, archive off as validation requires); `archive_check`,
      `hitch_check`, `pipelines script` green.

Feasibility: sparse — at most 4 fragments per pixel, so the blending array is exact up to half-float rounding (2^-11 per row, decision
12) and independent of order; the quad is view-plane aligned, so the interpolated `uv` at a pixel centre is the reference's analytic value
up to float rounding. Dense — the stream is back to front by slice, a sorted stream is composited exactly by merging the two farthest rows
(decision 02), and the frozen seed has no two particles in one slice (33a's pre-check); up to 12 merges accumulate at most 12 × 2^-11 =
0.6 % in the worst case, under p99 1 %. PAR-4b: the count is an integer sum of per-thread validity, independent of scheduling; with the
static reservation nothing depends on the surface count. `particles-cap`: integer suffix sums of exact triangle counts. What could break
it: perspective interpolation of `uv` (excluded by the aligned quad), a rim band wider than estimated (then the gate is void and the
fixture is redesigned, never the threshold).

Identity: scenes without emitters 0 px 8 bit and 0 ULP for scenes that already had a Transparency pass (their budget word is unchanged:
no emitter, no reservation); resolve module unchanged.
Determinism: bit-reproducible image with the same seeds, camera and timestep at the same step index (31a's rule, R13).
Cost: estimate for `particles-budget` (65 536 alive, 4×4 px, unlit, ordered): mesh stage + fragments + row insertion 0.6–1.2 ms against the
frozen budget "raster + rows <= 1.5 ms" (decision 13). Provisional measurement (R24): p50 of "Transparency" + "Transparency composite" in B
(absent in A) in the `tools/f16_band.py` rotation with A = `particles-budget/bg=1`, B = `particles-budget`, timing arms without any debug
flag (R18, review m8); the budget row is ticket 45's (row 8 on `cost-particles`). The 1 048 576 case is measured and reported, not gated.
Memory: +16 bytes of arguments, +16 bytes of range, +4 bytes of counter per frame slot. D2 band: not triggered (Sponza has no Transparency
pass and no emitter: no reservation); proof by descriptors and pass list. Struct growth: none.
Commands (one GPU process at a time; the runner takes the GPU lock; `--pipeline-sync` on every capture except the late key; about 35 min
GPU, battery above 40 %, `python3 tools/battery_pause.py --rest 120 --low 40 --high 60` between blocks):
```
cmake --build build/release && ctest --test-dir build/release --output-on-failure
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --expect green \
   --only particles-image-sparse --only particles-image-dense --only particles-budget@count --only particles-cap@count \
   --only particles-budget/n=1048576@count --out build/f16/t33b                                # ~4 min
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --expect green \
   --only particles-image-sparse@overflow --only particles-cap@overflow --only particles-image-sparse@apple9 \
   --only particles-image-sparse@rt --only particles-image-sparse@temporal --only particles-image-sparse@async \
   --only particles-image-sparse@transients --only particles-image-dense@sort-off --only particles-image-late --out build/f16/t33b
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
EXTRA_ARGS=--debug-async-compute python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
EXTRA_ARGS=--debug-graph-transients python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
tools/archive_check.sh build/release build/reference-release && tools/hitch_check.sh build/release
python3 -I tools/f16_band.py run --out build/f16-band/t33b --arm bg=<particles-budget/bg=1 timing arm> --arm on=<particles-budget timing arm>
                                                                       # provisional cost, ~25 min, quiet machine, AC, display on
```
Timebox and fallback: 1 day. If the mesh draw cannot reach the budget, the measured cost is reported as a partial ticket to the owner
(decision 13 rule); a compute raster is not in scope.
Out of this ticket: lighting, fog, soft fade (35a, 35b); collision (34); the reactive value rule and the clips (20a, 20b); the hitch bound
(22); the cap mechanism for surfaces (12).

Effect on existing checks: `tools/visual_check.sh` (three runs above), the F13/F14 corpus and `tools/f15_check.py` have no emitter: the
particle draw, its pipeline request, its reads and the reservation exist only while an emitter exists, so pass list, descriptors and images
are unchanged (0 px, 0 ms); proof by the runs above, `tools/f15_check.py --run --expect green --only base-grid-sun --only
specular-grid-env`, and the additions-only `jq` diff of `shaders/pipelines.mtl4-json`. The F16 keys of tickets 09–14 are re-run
(`tools/f16_check.py --run --expect green` on the OIT keys): 0 ULP, since their scenes have no emitter.

## Proposed additions (for the planner)
- (Answered in round 2 by the 02 / 03 owner: `GPUParticleDrawRange`, `TF_PARTICLE_DRAW_RANGE` (13), `TF_PARTICLE_DRAWN` (14), the
  `transparentTriangleBudget` row naming 33b's `setParticleCapacity` call, `particles.drawn_last` and `transparency.deferred_draws` with
  first user 33b; ticket 12 declares `setParticleCapacity`, called here.)
- (Round 3: the particle clip is 35b's, directive S11; 35b's `clip-particles-light` contains an additive emitter as proposed here. The
  clip is native, so the "additive particles do not raise the reactive mask" declaration stays tested by this ticket's
  `particles-image-sparse@temporal` item, which runs in whichever of 20a / 33b lands second.)
- An image bound for the forced-overflow run with particles is not in decision 12 (this ticket compares dumps exactly and applies PAR-4 to
  that run).

## Round 1 changes
Split of 33 (N16); M8 (PAR-4 with the depth-tie band and PAR-4b as gates, verbatim, with the `skip-group` control; the drawn count is the sum
of per-thread validity, not `primitives / 2`), M9 / N10 (reactive check limited to `1 − ΠT >= 2^-11`; additive-only pixels keep the mask,
declared; clip addition routed to 20), m7 (partial-render column resolved: decision 03 / A3), m14 (particle triangles counted against
ticket 12's cap, `particles-cap` exact check, 12 in the header), N17 (01, 03, 04 in the header).

## Round 2 changes
- Glass-particles review B2 / directive R12: one cap contract — ticket 12's static reservation; `particle_draw_args` draws every alive
  particle (`n = alive`, no S, no `particleCapRange`); this ticket owns the `setParticleCapacity` call; `particles-cap` moved here and its
  expectations recomputed under the static rule (surfaces skipped by the suffix rule: `capped_triangles == 1 048 577`, `capped_instances ==
  2`, all particles drawn), with the `no-reservation` control.
- Glass-particles review M3: the range record (02's `GPUParticleDrawRange` at `TF_PARTICLE_DRAW_RANGE`, buffer 13) and the drawn counter
  (`TF_PARTICLE_DRAWN`, buffer 14, word 0) are 02's frozen names (R1); S is never read (0 in emitter-only scenes).
- Glass-particles review M4 / directive R13: `particles-image-late` compares by step index (dump vs CLI at `S` steps, PAR-4 on its own
  dump); the 0 ULP claim against a `--pipeline-sync` capture is withdrawn.
- Glass-particles review m3: `transparency.deferred_draws`; `particles.drawn_last` filled here.
- Glass-particles review m8 / directives R18, R24: no debug flag in timing arms; the count keys are check runs; cost is a provisional
  band rotation against `/bg=1`, the row is 45's.
- Glass-particles review m12: reactive expectation `max(existing, min(1 − ΠT, 0.9))` with 20a's 1/255 bound, `existing` from the
  `--particles off` run, control `reactive-off`; no 20a edge (R5).
- Directive R20: the particle draw is encoded only with final pipelines (deferred draws counted); held frames show the last stepped pool.
- Directive R10: no redundant state (culling off is the stream's, only 09b's winding is set).
- Dependencies (R5): 02 added (slots), 12's reason restated (the reservation call and the cap rig); 33a, 09a / 09b, 32, 31a, 03, 01, 04 kept.

## Round 3 changes
- Review m12 / directive S14: the size exception is argued in the Status line with the split point (33c) named.
- Review m10: `--transparency off` behaviour stated (31a's rule: no module, no reservation, image of the scene without emitters).
- Review m4 / directive S5: `@overflow` from 04's switch; the particle overflow key needs no 13b edge; `particles-cap@overflow` depends on
  12 (already an edge).
- Review m2 / directive S13: `particles-cap` is owned here (12's stale sentence reported to its lane). The clip proposal is redirected to
  35b (directive S11). Directive S9: absence on the visibility path.

