# 31a: Particle pool kernels and the "Particle step" pass
Roadmap: F16.3   Blocked by: 30 — step contract (rules 1–6, incl. the step clock), `particle_math.h`, `EmitterTable`, `ParticleResim`; 02 —
`GPUParticle`, `GPUEmitter`, `GPUParticleParams` (256 B) frozen; 03 — options `--particles`, `--particle-capacity`, report object
`particles` (incl. the round-2 fields `deferred_frames_total`, `steps_total`, `first_step_frame`); 04 — bench class and `tools/f16_check.py`
(scenarios `particles-pool`, `particles-pool-late`, `particles-budget`; the `--variant overflow` switch, directive S5); 01a — GPU lock,
band tool; 01b — baselines   Blocks: 31b, 32, 33a, 33b, 34, 35a, 35b, 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device (wave 6, 2026-11-25: 6fb47b0a; residues W5-R2, W6-R4, W6-R6; closes W4-R4 and W4-R10): the doctest, CLI and MSL-syntax gates are green on the merged tree; no box is ticked — the count keys against the CLI, held frames, absence, identity and the budget rig wait for the final battery. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): 9/9 entries met (the five particle-counts keys `particles-pool@counts` / `-rt` / `-async` / `-transients` and `particles-pool-late@counts`, each with its control failing, and the `particles-budget` support keys); 22.31c.d, 6.1 archive_check and 6.2 hitch_check PASS, `particles-pool-late` and 23.2 `particles-budget` 0 allocations; key `particles-pool-late@async-compile` excluded from row 18 (late / async-compile tool-rule defect, no verdict) and patched control `step-on-held` without a battery step; PARTIAL: `particles-pool-late@async-compile` has no verdict on the final binary. Planning status before writing: ready (round 3 corrected). Split of ticket 31 (directive N16): this part is the GPU module; the readback check and PAR-1 are 31b.
Size (directive S14, review m12; exception argued, split point named): four kernels that transcribe the `scene_cull_flags` / scan / write
pattern of `shaders/gpu_scene.metal:74-164` and one bounded binary search; a module modelled on `gi_passes`; the CLI target reuses ticket
30's `ParticleResim` unchanged; the three rigs are table entries of 04's bench; the six keys are count comparisons of one runner kind — about
one agent-day. Split point if it overruns: `particles-budget` with its `/n=1048576` variant, the provisional band rotation and the
`@async-compile` key move to a "31c: particle budget rig and held-frame key" ticket; the kernels, the pass, the readiness rule and the
count keys stay here.

Objective: with an emitter in the scene the GPU advances the particle pool every executed step (update → stable compaction → spawn with
counted drops) under the step contract of ticket 30; the per-step counts (alive, spawned, died, dropped per emitter) reported by the engine
equal those of the CPU re-simulation of the same script at the same step index; the pass is present only when every pipeline it binds is
final (directive R20), otherwise the frame is a counted held frame; without an emitter nothing is allocated, declared or encoded.

Contracts touched:
- NEW `shaders/particles.metal` (compiled by the glob `cmake/App.cmake:53`; includes `renderer/particle_math.h`). Kernels, each with a hard
  loop bound and no wait on another threadgroup (CLAUDE.md "GPU safety"):
  `particle_update` (one thread per pool index `< capacity`, a fixed dispatch: the CPU does not know `alive`, a persistent GPU word;
  indices `>= alive` only write flag 0; the others write the integrated particle in place in the source pool (with `PARTICLE_FLAG_DEAD`
  when it died), `flags[i]` and the per-group survivor count: the pattern of `scene_cull_flags`, `shaders/gpu_scene.metal:74-110`). The
  integration and the orphan kill are behind `p.dt > 0.0f` (uniform branch; ticket 30 rule 1, R13): with `dt = 0` the kernel writes only
  `flags[i] = 1` (survivor) and the group count, never a particle word,
  `particle_compact_scan` (one 1024-thread group, `gpu_scene.metal:115-141`), `particle_compact_write` (survivor `i` → destination pool at
  `groupOffset + prefix`, `gpu_scene.metal:146-164`; writes `alive'`; with no death this is a byte copy in order), `particle_spawn` (thread
  `j < totalSpawn`: emitter found by a bounded binary search, <= 16 steps, over `GPUEmitter::spawnFirst` (frozen by ticket 02, offset 200);
  target `alive' + j`; `>= capacity` → atomic add on `dropped[e]`; one thread writes the new alive count; `totalSpawn` is 0 on a `dt = 0`
  step). Groups of `SCENE_CULL_GROUP` = 1024 (`src/renderer/gpu_scene_layout.h:42`). Per-step constants: `GPUParticleParams` (ticket 02)
  uploaded through `context.frameUploads()`.
- NEW `src/platform/metal/particle_passes.{h,cpp}` (follows `src/platform/metal/gi_passes.{h,cpp}`: `Impl`, `prepareFrame`, `addToGraph`,
  `bindFrame`, `version()`, `counters(slot)`, plus `ready()` and `stepIndex()`; registered in `cmake/App.cmake` after `gi_passes.cpp`,
  `:210`). Buffers through `context.memory()` only: two pools of `capacity × sizeof(GPUParticle)`, `flags`, group sums, the persistent alive
  word, per-slot shared counters for the CPU (alive, spawned, died, dropped total, `dropped[e]`); the emitter table and per-step constants go
  through `context.frameUploads()` (as `src/platform/metal/scene_renderer.cpp:217-223`). Allocation at module construction when the loaded
  scene has an emitter (before the main loop, `src/app/engine.cpp:574`), or at the first emitter created at run time (a counted structure
  change that bumps `version()`), never planned inside measured frames (O7; see Effect on runs below).
- Readiness and held frames (directives R20, R13): `ready()` is true when every pipeline of the particle readiness list is
  `PipelineCache::isFinal` (`src/platform/metal/pipeline_cache.h:104`; the rule of `src/platform/metal/feature_pipelines.h:49-51`: binding a
  null compute pipeline crashes the driver; precedent `src/platform/metal/visibility_renderer.cpp:220`). The list is this ticket's four
  kernels; 32 adds its five order kernels while `--particle-sort on`; 34 adds `particle_update_depth` and the presence of 23b's "Opaque depth
  copy" while a colliding emitter exists; 35a adds `particle_light` / `particle_light_rt` while a lit emitter exists. In a frame with an
  emitter and `!ready()` (a held frame): no particle pass is declared, `EmitterTable::sync` is called with `dt = 0` (ticket 30 rule 6: the step
  index, the emit clocks and the pool do not advance), `particles.deferred_frames_total` is incremented, and the persistent pool, order list,
  lit records and draw range keep the last stepped state (the draw of 33b shows it, as a pause would). `ready()` flipping bumps `version()`
  (one graph compile).
- Step index (ticket 30 rule 6): `stepIndex()` counts executed steps with `dt > 0`; reported as `particles.steps_total` and written into the
  dump JSON of 31b (`"step"`). The engine passes it to the bench before the bench update: NEW `virtual void setSimulationStep(u64) {}` in
  `TestBench` (`src/testbench/testbench.h:62`, beside `update`), called at `src/app/engine.cpp:1500` before `activeBench_->update`; the
  particle rigs key their post-creation emitter scripts on it (ticket 30's `pool` script: E1 destroyed before step 300, re-created before 301).
- Pipelines: four compute descriptors without constants, `lighting::kernel(name)` (`src/platform/metal/lighting_dispatch.h:12-16`),
  requested through `PipelineCache::request` at module construction with an emitter (or at the first run-time emitter). Bit-reproducibility
  run to run holds with and without `--pipeline-sync`: held frames do not advance the step clock (R13), so a run whose pipelines become final
  later reaches the same pool at the same step index; only the frame at which step `n` happens depends on compile timing (declared).
  Targeted archive update from the fixture: `--harvest-pipelines RAW`, `python3 tools/filter_pipeline_harvest.py RAW --constant 28
  --function particle_update --function particle_compact_scan --function particle_compact_write --function particle_spawn --skip-present
  shaders/pipelines.mtl4-json --output KEPT` (`--function`: `tools/filter_pipeline_harvest.py:108`), `python3
  tools/merge_pipeline_harvests.py --output MERGED shaders/pipelines.mtl4-json KEPT`, `jq -S . MERGED`. +4 descriptors of the archive budget
  (2663 → <= 2876).
- Graph: one compute pass "Particle step", declared in `Engine::declareFrameGraph` after ticket 23b's "Opaque depth copy" (which follows
  the atmosphere, `src/app/engine.cpp:2420`) and before the reconstruction (`:2421`), only while `EmitterTable` is not empty, `--particles
  on` and `ready()`. Reads/writes, all `StageDispatch`: "Particle pool previous" (read, then written in place by the update), "Particle pool
  current" (write), "Particle scratch" (write), "Particle counters" (write). The two pools are persistent imports (`ImportContentsDefined |
  ImportOutput`, `src/rendergraph/render_graph.h:169-172`) bound swapped every executed step, as the DDGI atlases
  (`src/platform/metal/gi_passes.cpp:127-130,165`); counters are `ImportPerFrame | ImportOutput` (as `shadow_passes.cpp:577`). The pass has
  `setSideEffect()` (`render_graph.h:286`) until ticket 33b adds a reader. Barriers: between the four dispatches an encoder barrier
  Dispatch → Dispatch (`mesh_renderer.cpp:70-72`; `src/rendergraph/barrier_plan.h:65-67`); the first access of a persistent import waits
  for the previous frame (`barrier_plan.h:28-31`). The update always dispatches `capacity` threads, so the encoder is never empty and the
  CPU command count is constant (O8).
- Graph key: new member `u64 particleResources` in `Engine::GraphKey` (`src/app/engine.h:293-316`), filled from `particles_->version()`
  where the key is built (`src/app/engine.cpp:1885-1905`).
- `--transparency off` (review m10; 03's rule, cited here as 03 states it in round 3): particles are drawn only by the
  Transparency pass, so with `--transparency off` the particle module is NOT constructed (no simulation, no buffer, no pipeline request,
  no particle pass, no consumer bit of 23b's copy for collision or soft fade); emitters in the scene are ignored, the report says
  `particles.effective == false` with `particles.reason` exactly `"transparency off"` (03's values: `""`, `"forward path"`, `"off"`,
  `"transparency off"`), and no launch refusal
  (decision N3's precedent for decals: tools pass `--transparency off` with scenes that may hold emitters); `--debug-particles` and
  `--debug-particles-corrupt` are refused with `--transparency off` (03's table: a self-check with nothing to check).
  `--debug-opaque-depth` stays refused with `--transparency off` (03:74), consistent with no copy request.
- Engine: construct beside the other modules (`engine.cpp:363-371`) when `--particles on`, `--transparency on` and the visibility path exists;
  `EmitterTable::sync` beside `extractLights` (`:1516`, before `ecs_->endFrame()` at `:1524`); `prepareFrame` beside `:1829`; `bindFrame`
  beside `:1945`.
- Report: fills `particles.capacity`, `alive_last`, `spawned_total`, `dropped_total` and (03's round-2 fields) `deferred_frames_total`,
  `steps_total`, `first_step_frame` (schema 13) where `report.rendering` is filled (`engine.cpp:911`), from the per-slot counters read after the frame's event.
- NEW target `particle_resim_cli` (portable, next to `soc_model`, `CMakeLists.txt:177`): runs `ParticleResim` (ticket 30) on a bench
  scenario's emitter script for N steps (`--steps N`, counted as the step index of rule 6) and prints, per step, alive / spawned / died /
  dropped per emitter, and optionally writes the pool in the dump format of ticket 31b (`pool-s<steps>.bin` + `.json`, named by the number of executed steps; the engine names its dumps by frame and records `"step"` = `steps_total` in the JSON, so dumps are paired by step count); 31b, 32, 33a,
  33b and 34 reuse it.
- Bench: scenarios `particles-pool`, `particles-pool-late` and `particles-budget` (with `/bg=1` and `/n=1048576`) added to the ticket-04
  bench table and to `tools/f16_check.py` `SCENARIOS` (the bench/runner equality test of the pattern
  `tests/test_material_validation.cpp:184-214`). `particles-budget` is defined here (glass-particles review m9: the first ticket that needs
  a 65 536-alive pool) and reused unchanged by 32, 33a, 33b, 34 and 35a.
- Consumers: 31b (pool, counters, step index), 32 (alive word, current pool, readiness list), 33b (pool, counters, held-frame state), 34
  (update kernel gains collision), 35a.

Fixtures (all `--scene procedural --bench 2 --material-scenario <name> --render-path visibility --geometry-path mesh` (the runner's
capture command, ticket 04), declared environment 0, no lights, every material unlit; `--rt off --shadows off --lighting legacy --gi off
--reflections off --ao off --lighting-denoise off --post --upscaler native` — accepted by `src/core/launch_options.cpp` (no lighting
option; :1391 not triggered with environment 0)):
- `particles-pool` (rig of ticket 30): one unlit floor quad 10×10 m at y = 0, camera (0, 2, 8) → target (0, 1, 0), fovY 60°, 1280×720,
  `--particle-capacity 4096`, three emitters and the step-keyed destroy / create script of ticket 30 (E1 destroyed before step 300,
  re-created before 301), seeds 11 / 12 / 13, `--fixed-timestep` (1/60 s), `--frames 600 --warmup 0 --pipeline-sync`, no collision. About
  3000–4096 alive, drops from about step 110.
- `particles-pool-late`: the same with the three emitters created at frame 120 (frame-keyed: no step precedes it), `--warmup 128 --frames
  472`, and the script keyed on the step index counted from the first executed step.
- `particles-budget`: camera (0, 1.5, 6) → (0, 1.5, 0), fovY 60°, 1920×1080, one unlit opaque backdrop quad 12×7 m at z = −3, base colour
  0.25; one alpha emitter, BOX centre (0, 1.5, −4), half extent (4, 2, 2), rate 32 768 /s, lifetime 2–2 s (about 65 536 alive from step
  120; the default capacity 65 536, drops counted), radius 0.0215 m (about 4 px across at 10 m), colour (1, 1, 1), opacity 0.3, unlit,
  velocity (0, 0, 0.2), spread 1.0 rad, gravity scale 0, seed 61; every particle in front of the near plane. `/bg=1`: the same without the
  emitter (decision 13's A arm). `/n=1048576`: rate 524 288 /s with `--particle-capacity 1048576` (reported, not gated). Timing arms carry
  no debug check (R18): `--frames 384 --warmup 128 --fixed-timestep --gpu-timing-serial --no-vsync --offscreen --no-ui`; check runs add
  `--debug-particles` and `--pipeline-sync` and are never timed.

F16 path matrix:
- meshlet: the run above (mesh path).
- indexed overflow: `particles-pool@counts-overflow` = 04's runner switch `--variant overflow` (`--debug-meshlets 1
  --debug-meshlets-corrupt count`, the forcing of `tools/f15_transport_overflow_check.sh:16`, exit 1 accepted with the reason "overflow"):
  report counts identical to the meshlet run. Directive S5 / review m4: the switch is 04's and the particle simulation does not depend on
  the transparent indexed draw (particles are not meshlet instances), so this key waits for nothing of 13b.
- forced Apple9: + `--force-family apple9`: counts identical (the kernels use only what the F5 scene kernels use on Apple9; no
  preset-dependent pass, N2).
- `--rt on/off`: + `--rt on`: counts identical (no ray in this ticket).
- reconstruction and reactive mask: N/A — no image contribution before ticket 33b.
- fog / atmosphere / clouds: N/A — the kernels read none of them.
- mirrored instances: N/A — particles are not instances (mirrored emitter transform: doctest of ticket 30).
- runtime activation: `particles-pool-late` (with `--pipeline-sync`): one graph compile for the emitters (`FrameGraphCompile` flag once at
  creation, once more when `ready()` flips if the pipelines were not final at once), counts at frame 599 equal the CLI run of
  `steps_total` steps (R13: compared by step index); `gpu_allocations == 0` (the allocation lands in the warm-up, m11). Held frames:
  `particles-pool-late@async-compile` = the same key WITHOUT `--pipeline-sync`: `particles.deferred_frames_total >= 1` (a request becomes
  visible at the next `PipelineCache::beginFrame()`), 0 validation messages, and the counts at frame 599 equal the CLI run of that run's own
  `steps_total` steps (exact).
- partial render: N/A — no raster pass.
- async-compute and graph-transients: same run + `--debug-async-compute`, then `--debug-graph-transients`: counts identical, each flag's
  own line unchanged.
- scenes without the feature (directive S9, on the visibility path): the Sponza D2 command (decision 13), `tools/f15_check.py --run
  --expect green --only base-grid-sun --only specular-grid-env` and `tools/f13_f14_check.py --run --only fog-slicing --only
  fog-homogeneous-oracle`: `--dump-graph` identical before / after (no "Particle step"), report `particles.effective == false`,
  `alive_last == 0`, `deferred_frames_total == 0`, no particle descriptor requested, 0 px against 01b; `tools/visual_check.sh` 0 px stays
  the forward-path regression. `particles-pool --transparency off`: no module, `particles.reason == "transparency off"`, 0
  validation messages.

Reference: `particle_resim_cli` (ticket 30's `ParticleResim`, same `particle_math.h`, noise 0, no modelled approximation). Independent
validation: PAR-2 and the discrete closed form in ticket 30.

Gates: PAR-1 is ticket 31b's; this ticket has contract acceptance only (no decision-12 id).
Ticket acceptance:
- [ ] report `alive_last`, `spawned_total`, `dropped_total` at frame 599 equal the CLI's totals for the same script at the same step index
      (exact) on the meshlet, overflow, Apple9, `--rt on`, async, transients, late and late-async-compile runs — negative control: the CLI
      run with E0's seed + 1 must give a different `dropped_total` or `alive_last` (the comparison can fail: drops depend on lifetimes, which
      depend on the seed). — open at the final battery (attempt 6): late-async-compile run excluded from row 18 without verdict (`particles-pool-late@async-compile`, late / async-compile tool-rule defect); the other runs met
- [ ] held frames (R13, R20): on `particles-pool-late@async-compile` no frame encodes "Particle step" before `ready()` (graph dump of the
      first creation frame) and the counts equal the CLI at `steps_total` — negative control `step-on-held` (local patch, recorded, not
      committed: the emit clocks advance during held frames): the counts differ from the CLI at the same step index. — open at the final battery (attempt 6): `particles-pool-late@async-compile` excluded from row 18 without verdict (late / async-compile tool-rule defect); patched control `step-on-held` has no battery step
- [x] two runs: report counters identical; 0 validation messages under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` on a 120-frame run;
      `fallbackDraws == 0`.
- [x] `tools/archive_check.sh`, `tools/hitch_check.sh`, the `pipelines script` unit test green.
- [x] O7: `gpu_allocations == 0` on `particles-pool-late` (warm-up past creation) and on the `particles-budget` timing arm (warm-up 128).

Feasibility: every particle operation is `+ − ×` on values read from the pool or uploaded by the CPU, evaluated with contraction and
reassociation off on both sides (the mechanism measured bit-exact for the world matrices, `src/renderer/transform_math.h:10-17`); counts
are integer results of a reduce-then-scan that is already exact for F5. Risk: the Metal library is built in fast math
(`cmake/App.cmake:91-92`; only one module uses `-fmetal-math-mode=safe`, `:105`), so a division or a library call that slipped into the
header would differ (prevented by ticket 30's comment-stripping grep doctest).

Identity: scenes without emitters 0 px 8 bit (`visual_check`), resolve module unchanged (no resolve code touched).
Determinism: bit-reproducible with the same seeds, script and timestep at the same step index, with or without `--pipeline-sync` (R13);
the frame at which a step index is reached depends on compile timing without `--pipeline-sync` (declared).
Cost (glass-particles review m9, directive R24): estimate at 65 536 alive (`particles-budget`, defined here): update + compaction + spawn
0.10–0.20 ms GPU, this ticket's share of the frozen budget "simulation + ordering + lighting <= 0.8 ms" (decision 13). Provisional
measurement here: the "Particle step" `passes[]` p50 in the rotation of `tools/f16_band.py` (5 replicas, order reversed, quiet gate) with A
= `particles-budget/bg=1`, B = `particles-budget`, timing arms without debug flags (R18); the budget row itself is ticket 45's (row 8 on
`cost-particles` with its `/bg=1` A arm), so a miss here is reported to 45, not closed here. Memory at 65 536: 2 × 3.0 MiB pools + 0.3 MiB
scratch (feature budget <= 12 MiB). D2 band: not triggered (no emitter in Sponza, no shader Sponza runs is edited); proof = descriptors
byte-identical and identical pass list. Struct growth: none.
Commands (one GPU process at a time, `python3 tools/gpu_lock.py`; every check run `--pipeline-sync` except the late-async-compile key;
about 20 min of GPU, battery above 40 %, `python3 tools/battery_pause.py --rest 120 --low 40 --high 60` between blocks):
```
cmake --build build/release && ctest --test-dir build/release --output-on-failure
build/release/particle_resim_cli --scenario particles-pool --steps 600 > build/f16/t31a/cli.txt
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --expect green \
   --only particles-pool@counts --only particles-pool@counts-overflow --only particles-pool@counts-apple9 \
   --only particles-pool@counts-rt --only particles-pool-late@counts --only particles-pool-late@async-compile \
   --out build/f16/t31a                                                          # 6 x ~15 s; the runner takes the lock
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
EXTRA_ARGS=--debug-async-compute python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
EXTRA_ARGS=--debug-graph-transients python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
tools/archive_check.sh build/release build/reference-release && tools/hitch_check.sh build/release
python3 -I tools/f16_band.py run --out build/f16-band/t31a --arm bg=<particles-budget/bg=1 timing arm> --arm on=<particles-budget timing arm>
                                                                                 # ~25 min, quiet machine, AC, display on (provisional)
```
Timebox and fallback: 1 day. If counts differ, the kernels are compared with the CLI step by step through ticket 31b's dump before any
other change; if the ULP risk materialises, `particles.metal` is compiled with `-fmetal-math-mode=safe` through
`PHOSPHOR_METAL_EXTRA_FLAGS_particles` (the mechanism of `cmake/App.cmake:105,113`) and the cost is re-measured.
Out of this ticket: the readback check, its corruption switches, the dump, the pause variant and PAR-1 (31b); depth ordering (32); draw
arguments and image (33a, 33b); collision (34); lighting, fog, soft fade (35a, 35b); hitch bound of runtime activation (22); cost closure (45).

Effect on existing checks: `tools/visual_check.sh` (also with each graph debug flag), the F13/F14 corpus and `tools/f15_check.py` have no
emitter: module constructed, nothing allocated, pass absent, 0 px, 0 ms. Proof: the three `visual_check` runs, `tools/f15_check.py --run
--expect green --only base-grid-sun --only specular-grid-env` (states unchanged), and the additions-only `jq` diff of
`shaders/pipelines.mtl4-json`. Effect on runs: warm-up-0 runs of scenes with load-time emitters allocate before the main loop; graph
transients may still be counted at the first compile, so O7 is asserted only on runs whose warm-up covers the first compile (above).

## Proposed additions (for the planner)
- (Answered by 03 in round 2: `particles.deferred_frames_total`, `particles.steps_total` and `particles.first_step_frame` are in 03's
  report table with first user 31a; this ticket fills all three — `first_step_frame` = the frame index of the first executed step.)

## Round 1 changes
Split of 31 into 31a / 31b (N16, review "(1) 1.5 days and two results"); m11 (late key warms up past the creation frame; O7 asserted where
it is meaningful), m16 (determinism under `--pipeline-sync`, the step held at `dt = 0` until the pipelines are final, declared), N17 (01,
02, 03, 04 in the header), `particle_resim_cli` moved here (shared by 31b, 33a, 34), `GPUParticleParams` / `spawnFirst` read from 02's
frozen table.

## Round 2 changes
- Directive R20 / decals-closure review M1 pattern: the pass is present only when every pipeline of the particle readiness list is final;
  held frames are counted (`particles.deferred_frames_total`, 03) and keep the last stepped state; later tickets (32, 34,
  35a) extend the list.
- Directive R13 / glass-particles review M4, M5: step clock from the first executed step (`stepIndex()`, `particles.steps_total`,
  requested), held frames do not advance it, late keys compare by step index (new `particles-pool-late@async-compile` key without
  `--pipeline-sync`, `step-on-held` control), the update writes no particle word on `dt = 0`, post-creation scripts keyed on the step index
  through the new `TestBench::setSimulationStep` hook.
- Glass-particles review m9 / directives R18, R24: `particles-budget` (and `/bg=1`, `/n=1048576`) defined here; the cost is a provisional
  band-tool rotation against `/bg=1` with no debug flag in timing arms; the budget row is 45's.
- R19: every command checked against `src/core/launch_options.cpp` (no lighting option; environment 0, so :1391 does not apply).
- Code lines re-verified (`engine.cpp:1500,1516,1524,2420`, `pipeline_cache.h:104`, `CMakeLists.txt:177`).
- Dependencies (R5): 30, 02, 03, 04, 01, each with its reason; Blocks gains 33a (`particles-budget`, `particle_resim_cli`).
- Ticket 01 is split (directive R6): "01" in "Blocked by" is now 01a (lock, band tool) and / or 01b (baselines).

## Round 3 changes
- Review m12 / directive S14: the size exception is argued in the Status line with the split point (31c) named.
- Review m10: the `--transparency off` rule is stated (no particle module, emitters ignored, no copy request, `particles.effective ==
  false` with `particles.reason == "transparency off"`, no launch refusal; the particle debug options refused), citing 03's round-3 rule.
- Review m4 / directive S5: the overflow key uses 04's `--variant overflow` switch and needs no 13b edge.
- Directive S13: Blocks gains 35b (35b's "Blocked by" names 31a's readiness list). Directive S9: absence on the visibility path; the
  fixture line names the visibility-path arguments the runner adds.

## Wave 4 notes (planner, 2026-11-24)
- W4-R4: `renderer/cull_math.h:51` and `renderer/transform_math.h:29` both define `PHOSPHOR_FP_STRICT` without a guard and with
  different MSL bodies; `particle_math.h` (30) uses cull_math's. The first shader that includes `particle_math.h` together with
  `transform_math.h` gets a macro redefinition, fatal under the new-file `-Werror` (b0-spec 4.2). This ticket's brief must give one
  guarded definition (never a weakened warning). Also W4-R10: emitters read `TransformComponent::worldMatrix` as is (no hierarchy
  or motion); this brief decides that behaviour.
