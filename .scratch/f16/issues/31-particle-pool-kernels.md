# 31: Particle pool kernels: update, stable compaction, spawn, drops; readback check (PAR-1)
Roadmap: F16.3   Blocked by: 30 — step contract, `particle_math.h`, `EmitterTable`, `ParticleResim`; also 03 (options `--particles`, `--particle-capacity`, `--debug-particles*`, report object `particles`) and 04 (bench class and `tools/f16_check.py`): the index lists only 30 (finding F4)   Blocks: 32, 34
Status: ready — not started. At the upper limit of one agent-day: proposed split 31a (module, kernels, graph) / 31b (readback check, corruption switches, runner key); kept in one file because only this file name was authorised.

Objective: with an emitter in the scene the GPU advances the particle pool every frame (update → stable compaction →
spawn with counted drops) and `--debug-particles N` proves, every N frames, that the read-back pool equals the CPU
re-simulation of ticket 30 bit for bit (PAR-1); without an emitter nothing is allocated, declared or encoded.

Contracts touched:
- new `shaders/particles.metal` (compiled by the glob `cmake/App.cmake:53`; includes `renderer/particle_math.h`).
  Kernels, each with a hard loop bound and no wait on another threadgroup (CLAUDE.md "GPU safety"):
  `particle_update` (one thread per pool index `< capacity`, a fixed dispatch: the CPU does not know `alive`,
  which is a persistent GPU word; indices `>= alive` only write flag 0; the others write the integrated particle in
  place in the source pool (with `PARTICLE_FLAG_DEAD` when it died), `flags[i]` and the per-group survivor count:
  the pattern of `scene_cull_flags`, `shaders/gpu_scene.metal:74-110`),
  `particle_compact_scan` (one 1024-thread group, `gpu_scene.metal:115-141`), `particle_compact_write` (survivor
  `i` → destination pool at `groupOffset + prefix`, `gpu_scene.metal:146-164`; writes `alive'`),
  `particle_spawn` (thread `j < totalSpawn`: emitter found by a bounded binary search, <= 16 steps, over
  `GPUEmitter::spawnFirst` (the reserved word ticket 30 asks ticket 02 for); target `alive' + j`; `>= capacity` → atomic add on `dropped[e]`; one thread writes the
  new alive count). Groups of `SCENE_CULL_GROUP` = 1024 (`src/renderer/gpu_scene_layout.h:42`).
- new `src/platform/metal/particle_passes.{h,cpp}` (follows `src/platform/metal/gi_passes.{h,cpp}`: `Impl`,
  `prepareFrame`, `addToGraph`, `bindFrame`, `version()`, `counters(slot)`; registered in `cmake/App.cmake`
  after `gi_passes.cpp`, `:210`). Buffers through `context.memory()` only: two pools of
  `capacity × sizeof(GPUParticle)`, `flags`, group sums, the persistent alive word, per-slot shared counters
  for the CPU (alive, spawned, died, dropped total, `dropped[e]`); the emitter table and per-step constants go through `context.frameUploads()` (as
  `src/platform/metal/scene_renderer.cpp:217-223`). Allocation when the loaded scene has an emitter or at the first
  emitter (a counted structure change that bumps `version()`), never in measured frames (O7).
- pipelines: four compute descriptors without constants, `lighting::kernel(name)`
  (`src/platform/metal/lighting_dispatch.h:12-16`), requested through `PipelineCache::request`. Targeted archive
  update from the fixture: `--harvest-pipelines RAW`, `tools/filter_pipeline_harvest.py RAW --constant 28
  --function particle_update --function particle_compact_scan --function particle_compact_write --function
  particle_spawn --skip-present shaders/pipelines.mtl4-json --output KEPT` (`--function`:
  `tools/filter_pipeline_harvest.py:108`), `tools/merge_pipeline_harvests.py --output MERGED
  shaders/pipelines.mtl4-json KEPT`, `jq -S . MERGED`. +4 descriptors of the +213 budget.
- graph: one compute pass "Particle step", declared in `Engine::declareFrameGraph` after the atmosphere
  (`src/app/engine.cpp:2420`) and before the reconstruction (`:2424`), only while `EmitterTable` is not empty.
  Reads/writes, all `StageDispatch`: "Particle pool previous" (read, then written in place by the update),
  "Particle pool current" (write), "Particle scratch" (write), "Particle counters" (write). The two pools are
  persistent imports (`ImportContentsDefined | ImportOutput`, `src/rendergraph/render_graph.h:169-172`) bound
  swapped every step, as the DDGI atlases (`src/platform/metal/gi_passes.cpp:127-130,165`); counters are
  `ImportPerFrame | ImportOutput` (as `shadow_passes.cpp:577`). The pass has `setSideEffect()`
  (`render_graph.h:286`) until ticket 33 adds a reader. Barriers: between the four dispatches an encoder barrier
  Dispatch → Dispatch (`mesh_renderer.cpp:70-72`; `src/rendergraph/barrier_plan.h:65-67`); the first access of a
  persistent import waits for the previous frame (`barrier_plan.h:28-31`). The update always dispatches `capacity`
  threads, so the encoder is never empty and the CPU command count is constant (O8).
- graph key: new member `u64 particleResources` in `Engine::GraphKey` (`src/app/engine.h:293-316`), filled from
  `particles_->version()` where the key is built (`src/app/engine.cpp:1885-1905`).
- engine: construct beside the other modules (`engine.cpp:363-371`) when `--particles on` and the visibility
  path exists; `EmitterTable::sync` at `:1515`; `prepareFrame` beside `:1829`; `bindFrame` beside `:1945`.
- readback check, the `--debug-gpu-scene` pattern: new `src/renderer/particle_check.{h,cpp}` (portable compare
  and one-line format, follows `src/renderer/scene_check.h:39-71`; `CMakeLists.txt` next to `:104`), new
  `src/platform/metal/particle_check.{h,cpp}` (shared `MemoryCategory::Other` readback buffers grown on demand
  and a copy through `enqueueUpload` + `flushUploads`, as `src/platform/metal/gpu_scene_check.cpp:14-21,40-49`;
  `cmake/App.cmake` after `:182`), `Engine::checkParticles(slot)` beside `checkGpuScene`
  (`engine.cpp:2355-2370`), called where `checkGpuScene` is (`:1986`) with the cadence rule of `:1510`; summary
  line beside `:1086-1088`. With the flag on, the engine steps a `ParticleResim` with the same emitter table
  every frame in which the pass was encoded. stdout: `PARTICLES frame N | count ok | order ok | drops ok |
  state ok | PASS`; exit 1 on FAIL.
- corruption switches (parsed like `launch_options.cpp:409-418`): `order` = `particle_compact_write` reverses
  the positions inside each SIMD-group; `seed` = the kernels hash with `seed + 1`; `drop` = `particle_spawn`
  does not count drops. Each applies only on check frames and must print FAIL.
- `--debug-particles-dump DIR` (new, see Proposed additions): writes `pool-<frame>.bin` + `.json` at every
  check; the references of tickets 33 and 34 read it.
- report: fills `particles.capacity`, `alive_last`, `spawned_total`, `dropped_total`, `checks`,
  `check_failures` (schema 13, names of ticket 03) where `report.rendering` is filled (`engine.cpp:911`). Consumers: 32 (alive count, pool), 33 (pool, counters), 34, 35.
- bench: scenario `particles-pool` added to the ticket-04 bench table and to `tools/f16_check.py` `SCENARIOS`
  (the bench/runner equality test of the pattern `tests/test_material_validation.cpp:184-214`).

F16 path matrix:
- meshlet: the gated run (mesh path, `--render-path visibility --geometry-path mesh`).
- indexed overflow: same key with `--debug-meshlets 1 --debug-meshlets-corrupt count` (the forcing of
  `tools/f15_transport_overflow_check.sh:16`): PARTICLES PASS, dump byte-identical to the meshlet run.
- forced Apple9: same key with `--force-family apple9`: PASS (the kernels use only what F5 uses on Apple9).
- `--rt on/off`: same key with `--rt on`: dump byte-identical (no ray in this ticket).
- reconstruction and reactive mask: N/A — no image contribution before ticket 33.
- fog / atmosphere / clouds: N/A — the kernels read none of them.
- mirrored instances: N/A — particles are not instances (mirrored emitter transform: doctest of ticket 30).
- runtime activation: key `particles-pool-late` (the three emitters created at frame 120): one graph compile
  (`FrameGraphCompile` flag once), PASS at frame 600 against a re-simulation started at the same step.
- partial render: N/A — no raster pass.
- async-compute and graph-transients: same key with `--debug-async-compute`, then `--debug-graph-transients`:
  PASS and each flag's own line unchanged.
- scenes without the feature: `tools/visual_check.sh` 0 px; `--dump-graph` of bench 4 in the visibility
  configuration identical before/after; report `particles.effective == false`, `alive_last == 0`.

Fixture `particles-pool` (rig of ticket 30): `--scene procedural --bench 2 --material-scenario particles-pool`,
one unlit floor quad 10×10 m at y = 0, no lights, camera (0, 2, 8) → target (0, 1, 0), fovY 60°, 1280×720,
`--particle-capacity 4096`, three emitters and the destroy/create script of ticket 30, seeds 11/12/13,
`--fixed-timestep` (1/60 s), `--frames 600 --warmup 0`, `--debug-particles 600`, no collision. About 3000–4096
alive, drops from about step 110.

Reference: `ParticleResim` (ticket 30) inside the engine, same `particle_math.h`, noise 0, no modelled
approximation. Independent validation: PAR-2 and the discrete closed form in ticket 30; here additionally the
dump of the meshlet run is compared offline with a standalone doctest re-simulation of the same rig.

Gates (frozen, decision 12):
- [ ] PAR-1 pool state — reference: CPU re-simulation sharing the integrator header (contraction off), no
      collision; metric: alive count, order, dropped count, positions and velocities after 600 steps; threshold:
      exact (0 ULP on the read-back pool). Negative controls: seed + 1 (`--debug-particles-corrupt seed`);
      unstable compaction switch (`order`); drop switch (`drop`) — each must print FAIL and exit 1.
Ticket acceptance:
- [ ] two runs of the key: `pool-599.bin` byte-identical (`cmp`).
- [ ] pause: `--debug-particles 1` with a bench variant that sets `dt = 0` for frames 300–329: PASS on every
      frame and the 30 dumps byte-identical.
- [ ] report `particles.alive_last`, `spawned_total`, `dropped_total` equal the re-simulation's; `gpu_allocations == 0`
      (`src/diagnostics/bench_report.h:230`); 0 validation messages under `MTL_DEBUG_LAYER=1
      MTL_SHADER_VALIDATION=1` on a 120-frame run of the key; `fallbackDraws == 0`.
- [ ] `tools/archive_check.sh`, `tools/hitch_check.sh`, the `pipelines script` unit test green.

Feasibility: every particle operation is `+ − ×` on values that are either read from the pool or uploaded by the
CPU, evaluated with contraction and reassociation off on both sides; this is the mechanism measured bit-exact for
the world matrices (`src/renderer/transform_math.h:10-17`) and for the scan (integer). Counts and order are
integer results of a reduce-then-scan that is already exact for F5. Risks: the Metal library is built in the
default (fast) math mode (`cmake/App.cmake:91-92`; only one module uses `-fmetal-math-mode=safe`, `:105`), so a
division or a library call that slipped into the header would differ (prevented by the grep doctest of ticket
30); denormals (none: no value approaches 1e-38).

Identity: scenes without emitters 0 px 8 bit (`visual_check`), resolve module unchanged (no resolve code
touched). Pool: 0 ULP against the re-simulation and run to run.
Determinism: bit-reproducible with the same seeds, script and timestep.
Cost: estimate at 65 536 alive (fixture `particles-budget` of ticket 33, 1920×1080): update + compaction + spawn
0.10–0.20 ms GPU; it is this ticket's share of the frozen budget "simulation + ordering + lighting <= 0.8 ms"
(decision 13), measured with the band tool's method (`--gpu-timing-serial --no-vsync`, GPU p50 delta against
`--particles off`). Memory at 65 536: 2 × 3.0 MiB pools + 0.3 MiB scratch (budget <= 12 MiB for the whole
feature). D2 band: not triggered (no emitter in Sponza, no shader that Sponza runs is edited); proof =
descriptors byte-identical and identical pass list. Struct growth: none.
Commands (one GPU process at a time, lock `/tmp/phosphor-gpu-verification.lock`; every capture has
`--pipeline-sync`; about 25 min of GPU time, battery above 40 %):
```
cmake --build build/release && ctest --test-dir build/release --output-on-failure
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --expect green \
   --only particles-pool --only particles-pool-late --out build/f16/t31            # 2 x ~15 s
for k in order seed drop; do build/release/phosphor --scene procedural --bench 2 --material-scenario particles-pool \
   --render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi off --post \
   --upscaler native --resolution 1280x720 --frames 600 --warmup 0 --fixed-timestep --no-ui --no-vsync \
   --pipeline-sync --particle-capacity 4096 --debug-particles 600 --debug-particles-corrupt $k; done   # each: FAIL, EXIT 1
tools/visual_check.sh build build/reference
EXTRA_ARGS=--debug-async-compute tools/visual_check.sh build build/reference
EXTRA_ARGS=--debug-graph-transients tools/visual_check.sh build build/reference
tools/archive_check.sh build/release build/reference-release && tools/hitch_check.sh build/release
```
Timebox and fallback: 1.5 days. If positions or velocities differ by ULPs with the pragmas, compile
`particles.metal` with `-fmetal-math-mode=safe` through `PHOSPHOR_METAL_EXTRA_FLAGS_particles` (the mechanism of
`cmake/App.cmake:105,113`) and re-measure the cost; if PAR-1 still fails the ticket is partial and PAR-1 stays
red: the threshold is never relaxed.
Out of this ticket: depth ordering (32); draw arguments, mesh stage and image (33); collision (34: the update
kernel gets its depth read there); lighting, fog, soft fade (35); hitch bound of runtime activation (22); cost
closure (45).

Effect on existing checks: `tools/visual_check.sh` (also with each graph debug flag), the F13/F14 corpus and
`tools/f15_check.py` have no emitter: module constructed but nothing allocated, pass absent, 0 px, 0 ms. Proof:
the three `visual_check` runs above, `tools/f15_check.py --run --expect green --only base-grid-sun --only
specular-grid-env` (states unchanged), `tools/f13_f14_check.py --run --only <the smallest fog and DDGI cases
of the frozen manifest> --out build/f16/t31-corpus`, and the unchanged `shaders/pipelines.mtl4-json` entries of
every existing descriptor (`jq` diff shows additions only).

## Proposed additions (for the planner)
- Option `--debug-particles-dump DIR` (pool export at check frames): the spec's option list has no pool export,
  yet PAR-3 and PAR-4 are defined on "the read-back pool". Belongs to ticket 03's option table.
- A per-step constant block (`GPUParticleParams`: capacity, alive source, emitter count, total spawn, corruption
  word) is needed and is not in the frozen struct list of the spec; ticket 02 should own it.
