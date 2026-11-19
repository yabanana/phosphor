# 31a: Particle pool kernels and the "Particle step" pass
Roadmap: F16.3   Blocked by: 30 — step contract, `particle_math.h`, `EmitterTable`, `ParticleResim`; 02 — `GPUParticle`, `GPUEmitter`,
`GPUParticleParams` (256 B) frozen; 03 — options `--particles`, `--particle-capacity`, report object `particles`; 04 — bench class and
`tools/f16_check.py` (scenario `particles-pool`); 01 — GPU lock, baselines   Blocks: 31b, 32, 33b, 34, 35a
Status: ready (round 1 corrected). Split of ticket 31 (directive N16): this part is the GPU module; the readback check and PAR-1 are 31b.

Objective: with an emitter in the scene the GPU advances the particle pool every frame (update → stable compaction → spawn with counted
drops) under the step contract of ticket 30; the per-step counts (alive, spawned, died, dropped per emitter) reported by the engine equal
those of the CPU re-simulation of the same script; without an emitter nothing is allocated, declared or encoded.

Contracts touched:
- NEW `shaders/particles.metal` (compiled by the glob `cmake/App.cmake:53`; includes `renderer/particle_math.h`). Kernels, each with a hard
  loop bound and no wait on another threadgroup (CLAUDE.md "GPU safety"):
  `particle_update` (one thread per pool index `< capacity`, a fixed dispatch: the CPU does not know `alive`, a persistent GPU word;
  indices `>= alive` only write flag 0; the others write the integrated particle in place in the source pool (with `PARTICLE_FLAG_DEAD`
  when it died), `flags[i]` and the per-group survivor count: the pattern of `scene_cull_flags`, `shaders/gpu_scene.metal:74-110`),
  `particle_compact_scan` (one 1024-thread group, `gpu_scene.metal:115-141`), `particle_compact_write` (survivor `i` → destination pool at
  `groupOffset + prefix`, `gpu_scene.metal:146-164`; writes `alive'`), `particle_spawn` (thread `j < totalSpawn`: emitter found by a
  bounded binary search, <= 16 steps, over `GPUEmitter::spawnFirst` (frozen by ticket 02, offset 200); target `alive' + j`; `>= capacity`
  → atomic add on `dropped[e]`; one thread writes the new alive count). Groups of `SCENE_CULL_GROUP` = 1024
  (`src/renderer/gpu_scene_layout.h:42`). Per-step constants: `GPUParticleParams` (ticket 02) uploaded through `context.frameUploads()`.
- NEW `src/platform/metal/particle_passes.{h,cpp}` (follows `src/platform/metal/gi_passes.{h,cpp}`: `Impl`, `prepareFrame`, `addToGraph`,
  `bindFrame`, `version()`, `counters(slot)`; registered in `cmake/App.cmake` after `gi_passes.cpp`, `:210`). Buffers through
  `context.memory()` only: two pools of `capacity × sizeof(GPUParticle)`, `flags`, group sums, the persistent alive word, per-slot shared
  counters for the CPU (alive, spawned, died, dropped total, `dropped[e]`); the emitter table and per-step constants go through
  `context.frameUploads()` (as `src/platform/metal/scene_renderer.cpp:217-223`). Allocation at module construction when the loaded scene
  has an emitter (before the main loop: `src/app/engine.cpp:574-585`), or at the first emitter created at run time (a counted structure
  change that bumps `version()`), never planned inside measured frames (O7; see Effect on runs below).
- Pipelines: four compute descriptors without constants, `lighting::kernel(name)` (`src/platform/metal/lighting_dispatch.h:12-16`),
  requested through `PipelineCache::request`. The pass is declared only once all four are final (`version()` bumps when they become
  final); until then `EmitterTable::sync` is called with `dt = 0` (the pause rule of ticket 30: no spawn, unchanged pool), so the pool is a
  function of the executed steps only (m16: bit-reproducibility run to run holds under `--pipeline-sync`, which every capture uses —
  without it the first executed step depends on compile timing; declared). Targeted archive update from the fixture: `--harvest-pipelines
  RAW`, `python3 tools/filter_pipeline_harvest.py RAW --constant 28 --function particle_update --function particle_compact_scan --function
  particle_compact_write --function particle_spawn --skip-present shaders/pipelines.mtl4-json --output KEPT` (`--function`:
  `tools/filter_pipeline_harvest.py:108`), `python3 tools/merge_pipeline_harvests.py --output MERGED shaders/pipelines.mtl4-json KEPT`,
  `jq -S . MERGED`. +4 descriptors of the archive budget (2663 → <= 2876).
- Graph: one compute pass "Particle step", declared in `Engine::declareFrameGraph` after ticket 23b's "Opaque depth copy" (which follows
  the atmosphere, `src/app/engine.cpp:2421`) and before the reconstruction (`:2424`), only while `EmitterTable` is not empty and the
  pipelines are final. Reads/writes, all `StageDispatch`: "Particle pool previous" (read, then written in place by the update), "Particle
  pool current" (write), "Particle scratch" (write), "Particle counters" (write). The two pools are persistent imports
  (`ImportContentsDefined | ImportOutput`, `src/rendergraph/render_graph.h:169-172`) bound swapped every step, as the DDGI atlases
  (`src/platform/metal/gi_passes.cpp:127-130,165`); counters are `ImportPerFrame | ImportOutput` (as `shadow_passes.cpp:577`). The pass has
  `setSideEffect()` (`render_graph.h:286`) until ticket 33b adds a reader. Barriers: between the four dispatches an encoder barrier
  Dispatch → Dispatch (`mesh_renderer.cpp:70-72`; `src/rendergraph/barrier_plan.h:65-67`); the first access of a persistent import waits
  for the previous frame (`barrier_plan.h:28-31`). The update always dispatches `capacity` threads, so the encoder is never empty and the
  CPU command count is constant (O8).
- Graph key: new member `u64 particleResources` in `Engine::GraphKey` (`src/app/engine.h:293-316`), filled from `particles_->version()`
  where the key is built (`src/app/engine.cpp:1885-1905`).
- Engine: construct beside the other modules (`engine.cpp:363-371`) when `--particles on` and the visibility path exists;
  `EmitterTable::sync` beside `extractLights` (`:1515`, before `ecs_->endFrame()` at `:1523`); `prepareFrame` beside `:1829`; `bindFrame`
  beside `:1945`.
- Report: fills `particles.capacity`, `alive_last`, `spawned_total`, `dropped_total` (schema 13, names of ticket 03) where
  `report.rendering` is filled (`engine.cpp:911`), from the per-slot counters read after the frame's event.
- NEW target `particle_resim_cli` (portable, next to `soc_model`, `CMakeLists.txt:178`): runs `ParticleResim` (ticket 30) on a bench
  scenario's emitter script for N steps and prints, per step, alive / spawned / died / dropped per emitter, and optionally writes the pool
  in the dump format of ticket 31b (`pool-<step>.bin`); 31b, 33a and 34 reuse it.
- Bench: scenario `particles-pool` added to the ticket-04 bench table and to `tools/f16_check.py` `SCENARIOS` (the bench/runner equality
  test of the pattern `tests/test_material_validation.cpp:184-214`).
- Consumers: 31b (pool, counters), 32 (alive word, current pool), 33b (pool, counters), 34 (update kernel gains collision), 35a.

Fixture `particles-pool` (rig of ticket 30): `--scene procedural --bench 2 --material-scenario particles-pool`, one unlit floor quad
10×10 m at y = 0, no lights, camera (0, 2, 8) → target (0, 1, 0), fovY 60°, 1280×720, `--particle-capacity 4096`, three emitters and the
destroy / create script of ticket 30 (E1 destroyed at step 300, recreated at 301), seeds 11 / 12 / 13, `--fixed-timestep` (1/60 s),
`--frames 600 --warmup 0`, no collision, `--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise
off --post --upscaler native --pipeline-sync`. About 3000–4096 alive, drops from about step 110.

F16 path matrix:
- meshlet: the run above (mesh path).
- indexed overflow: same run + `--debug-meshlets 1 --debug-meshlets-corrupt count` (the forcing of
  `tools/f15_transport_overflow_check.sh:16`): report counts identical to the meshlet run.
- forced Apple9: + `--force-family apple9`: counts identical (the kernels use only what the F5 scene kernels use on Apple9; no
  preset-dependent pass, N2).
- `--rt on/off`: + `--rt on`: counts identical (no ray in this ticket).
- reconstruction and reactive mask: N/A — no image contribution before ticket 33b.
- fog / atmosphere / clouds: N/A — the kernels read none of them.
- mirrored instances: N/A — particles are not instances (mirrored emitter transform: doctest of ticket 30).
- runtime activation: `particles-pool-late` (the three emitters created at frame 120, `--warmup 128 --frames 472`, so the allocation lands
  in the warm-up, m11): one graph compile (`FrameGraphCompile` flag once), counts at frame 599 equal the CLI run started at the creation
  step; `gpu_allocations == 0`.
- partial render: N/A — no raster pass.
- async-compute and graph-transients: same run + `--debug-async-compute`, then `--debug-graph-transients`: counts identical, each flag's
  own line unchanged.
- scenes without the feature: `tools/visual_check.sh` 0 px; `--dump-graph` of bench 4 in the visibility configuration identical
  before/after; report `particles.effective == false`, `alive_last == 0`; no particle descriptor requested.

Reference: `particle_resim_cli` (ticket 30's `ParticleResim`, same `particle_math.h`, noise 0, no modelled approximation). Independent
validation: PAR-2 and the discrete closed form in ticket 30.

Gates: PAR-1 is ticket 31b's; this ticket has contract acceptance only (no decision-12 id).
Ticket acceptance:
- [ ] report `alive_last`, `spawned_total`, `dropped_total` at frame 599 equal the CLI's totals for the same script (exact) on the meshlet,
      overflow, Apple9, `--rt on`, async and transients runs — negative control: the CLI run with E0's seed + 1 must give a different
      `dropped_total` or `alive_last` (the comparison can fail: drops depend on lifetimes, which depend on the seed).
- [ ] two runs: report counters identical; 0 validation messages under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` on a 120-frame run;
      `fallbackDraws == 0`.
- [ ] `tools/archive_check.sh`, `tools/hitch_check.sh`, the `pipelines script` unit test green.
- [ ] O7: `gpu_allocations == 0` on `particles-pool-late` (warm-up past creation) and on the cost run below (warm-up 128).

Feasibility: every particle operation is `+ − ×` on values read from the pool or uploaded by the CPU, evaluated with contraction and
reassociation off on both sides (the mechanism measured bit-exact for the world matrices, `src/renderer/transform_math.h:10-17`); counts
are integer results of a reduce-then-scan that is already exact for F5. Risk: the Metal library is built in fast math
(`cmake/App.cmake:91-92`; only one module uses `-fmetal-math-mode=safe`, `:105`), so a division or a library call that slipped into the
header would differ (prevented by ticket 30's comment-stripping grep doctest).

Identity: scenes without emitters 0 px 8 bit (`visual_check`), resolve module unchanged (no resolve code touched).
Determinism: bit-reproducible with the same seeds, script and timestep, under `--pipeline-sync` (declared above).
Cost: estimate at 65 536 alive (fixture `particles-budget` of ticket 33a, 1920×1080): update + compaction + spawn 0.10–0.20 ms GPU; this
ticket's share of the frozen budget "simulation + ordering + lighting <= 0.8 ms" (decision 13), measured as the pass's own `passes[]` p50
in the rotation of `tools/f16_band.py` (arm extra arguments `--particles on` / `off`, `--gpu-timing-serial --no-vsync --warmup 128`).
Memory at 65 536: 2 × 3.0 MiB pools + 0.3 MiB scratch (feature budget <= 12 MiB). D2 band: not triggered (no emitter in Sponza, no shader
Sponza runs is edited); proof = descriptors byte-identical and identical pass list. Struct growth: none.
Commands (one GPU process at a time, `python3 tools/gpu_lock.py`; every run `--pipeline-sync`; about 15 min of GPU, battery above 40 %):
```
cmake --build build/release && ctest --test-dir build/release --output-on-failure
build/release/particle_resim_cli --scenario particles-pool --steps 600 > build/f16/t31a/cli.txt
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --expect green \
   --only particles-pool@counts --only particles-pool@counts-overflow --only particles-pool@counts-apple9 \
   --only particles-pool@counts-rt --only particles-pool-late@counts --out build/f16/t31a          # 5 x ~15 s
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
EXTRA_ARGS=--debug-async-compute python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
EXTRA_ARGS=--debug-graph-transients python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
tools/archive_check.sh build/release build/reference-release && tools/hitch_check.sh build/release
```
Timebox and fallback: 1 day. If counts differ, the kernels are compared with the CLI step by step through ticket 31b's dump before any
other change; if the ULP risk materialises, `particles.metal` is compiled with `-fmetal-math-mode=safe` through
`PHOSPHOR_METAL_EXTRA_FLAGS_particles` (the mechanism of `cmake/App.cmake:105,113`) and the cost is re-measured.
Out of this ticket: the readback check, its corruption switches, the dump and PAR-1 (31b); depth ordering (32); draw arguments and image
(33a, 33b); collision (34); lighting, fog, soft fade (35a, 35b); hitch bound of runtime activation (22); cost closure (45).

Effect on existing checks: `tools/visual_check.sh` (also with each graph debug flag), the F13/F14 corpus and `tools/f15_check.py` have no
emitter: module constructed, nothing allocated, pass absent, 0 px, 0 ms. Proof: the three `visual_check` runs, `tools/f15_check.py --run
--expect green --only base-grid-sun --only specular-grid-env` (states unchanged), and the additions-only `jq` diff of
`shaders/pipelines.mtl4-json`. Effect on runs: warm-up-0 runs of scenes with load-time emitters allocate before the main loop; graph
transients may still be counted at the first compile, so O7 is asserted only on runs whose warm-up covers the first compile (above).

## Round 1 changes
Split of 31 into 31a / 31b (N16, review "(1) 1.5 days and two results"); m11 (late key warms up past the creation frame; O7 asserted where
it is meaningful), m16 (determinism under `--pipeline-sync`, the step held at `dt = 0` until the pipelines are final, declared), N17 (01,
02, 03, 04 in the header), `particle_resim_cli` moved here (shared by 31b, 33a, 34), `GPUParticleParams` / `spawnFirst` read from 02's
frozen table.
