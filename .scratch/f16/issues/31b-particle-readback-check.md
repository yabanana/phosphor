# 31b: Particle readback check, pool dump and corruption switches (PAR-1)
Roadmap: F16.3   Blocked by: 31a — the pool, the counters, `particle_resim_cli`; 30 — `ParticleResim`; 03 — options
`--debug-particles`, `--debug-particles-corrupt order|seed|drop`, `--debug-particles-dump DIR` and the report fields `particles.checks`,
`check_failures`; 04 — runner keys and `THRESHOLDS["PAR-1"]`; 01 — GPU lock   Blocks: 32, 33a, 34
Status: ready (round 1 corrected). Split of ticket 31 (directive N16): this part is the self-check and the frozen gate PAR-1.

Objective: `--debug-particles N` proves, every N frames, that the read-back pool equals the CPU re-simulation of ticket 30 bit for bit
(count, order, drops for every emitter; state for non-colliding emitters) and exits 1 otherwise; each corruption switch makes it fail;
`--debug-particles-dump DIR` exports the pool for the image and collision references of tickets 33a, 34, 35a, 35b.

Contracts touched:
- readback check, the `--debug-gpu-scene` pattern: NEW `src/renderer/particle_check.{h,cpp}` (portable compare and one-line format, follows
  `src/renderer/scene_check.h:39-71`; `CMakeLists.txt` next to `:104`), NEW `src/platform/metal/particle_check.{h,cpp}` (shared
  `MemoryCategory::Other` readback buffers created at module construction when the flag is set, sized for the capacity, so no check
  allocates in measured frames; a copy
  through `enqueueUpload` + `flushUploads`, as `src/platform/metal/gpu_scene_check.cpp:14-21,40-49`; `cmake/App.cmake` after `:182`),
  `Engine::checkParticles(slot)` beside `checkGpuScene` (`src/app/engine.cpp:2355-2370`), called where `checkGpuScene` is (`:1986`) with the
  cadence rule of `:1510`; summary line beside `:1086-1088`. With the flag on, the engine steps a `ParticleResim` with the same emitter
  table every frame in which ticket 31a's pass was encoded (the pass is absent until its pipelines are final, 31a; the re-simulation does
  not step in those frames). stdout: `PARTICLES frame N | count ok | order ok | drops ok | state ok | PASS`; exit 1 on FAIL. For emitters
  with `EMITTER_FLAG_COLLIDE_DEPTH` the state is not compared (the CPU has no depth; decision 08): `state ok (N skipped: depth collision)`
  (ticket 34 adds those emitters).
- corruption switches (parsed like `src/core/launch_options.cpp:409-418`, values owned by ticket 03): `order` = `particle_compact_write`
  reverses the positions inside each SIMD-group; `seed` = the kernels hash with `seed + 1`; `drop` = `particle_spawn` does not count drops.
  Each acts through `GPUParticleParams::corrupt` (offset 172, ticket 02) only on check frames and must print FAIL.
- `--debug-particles-dump DIR`: at every check frame writes `pool-<frame>.bin` (the `alive` particles in pool order, 48-byte records of
  `GPUParticle`) and `pool-<frame>.json` (frame, alive, capacity, per-emitter spawned / dropped, the emitter table of the step, the
  `GPUParticleParams` of the step); `particle_resim_cli` (31a) writes the same format, so dumps compare with `cmp`. Tickets 32 (order
  dump), 33a, 34, 35a, 35b read it.
- report: fills `particles.checks`, `check_failures` (schema 13, ticket 03).
- bench and runner: keys `particles-pool` (PAR-1) and `particles-pool-late` in `tools/f16_check.py`, `THRESHOLDS["PAR-1"]` copied verbatim
  by ticket 04 from decision 12; the three controls as keys `particles-pool@corrupt-order`, `@corrupt-seed`, `@corrupt-drop` ("expect FAIL
  line, exit 1").
- Consumers of the dump: 32, 33a, 34, 35a, 35b.

Fixture `particles-pool` (ticket 31a's run) with `--debug-particles 600` (one check at frame 599, i.e. after 600 steps) and
`--debug-particles-dump build/f16/t31b/dump`; the pause variant `particles-pool-pause` (a bench variant that sets `dt = 0` for frames
300–329) with `--debug-particles 1`; `particles-pool-late` (emitters created at frame 120, `--warmup 128 --frames 472`).

F16 path matrix:
- meshlet: the gated run (mesh path, `--render-path visibility --geometry-path mesh`).
- indexed overflow: same key + `--debug-meshlets 1 --debug-meshlets-corrupt count`: PARTICLES PASS, dump byte-identical to the meshlet run.
- forced Apple9: + `--force-family apple9`: PASS (no preset-dependent pass, N2).
- `--rt on/off`: + `--rt on`: dump byte-identical (no ray in this ticket).
- reconstruction and reactive mask: N/A — no image contribution before ticket 33b.
- fog / atmosphere / clouds: N/A — the kernels read none of them.
- mirrored instances: N/A — particles are not instances.
- runtime activation: `particles-pool-late`: one graph compile, PASS at frame 599 against a re-simulation started at the creation step.
- partial render: N/A — no raster pass.
- async-compute and graph-transients: same key + `--debug-async-compute`, then `--debug-graph-transients`: PASS.
- scenes without the feature: `--debug-particles` on a scene without an emitter prints no PARTICLES line and exits 0 (`checks == 0`);
  `tools/visual_check.sh` 0 px.

Reference: `ParticleResim` (ticket 30) inside the engine, same `particle_math.h`, noise 0, no modelled approximation. Independent
validation: PAR-2 and the discrete closed form in ticket 30; the meshlet dump is also compared offline with `particle_resim_cli`'s dump of
the same script (`cmp`), a second CPU path outside the engine process.

Gates (frozen, decision 12, verbatim):
- [ ] PAR-1 pool state — reference: CPU re-simulation sharing the integrator header (contraction off), no collision; metric: alive count,
      order, dropped count, positions and velocities after 600 steps; threshold: exact (0 ULP on the read-back pool) — negative controls:
      seed + 1 (`--debug-particles-corrupt seed`); unstable compaction switch (`order`); drop switch (`drop`) — each must print FAIL and
      exit 1.
Ticket acceptance:
- [ ] two runs of the key: `pool-599.bin` byte-identical (`cmp`), and identical to `particle_resim_cli`'s dump.
- [ ] pause: `particles-pool-pause`: PASS on every frame and the 30 dumps of frames 300–329 byte-identical.
- [ ] report `particles.alive_last`, `spawned_total`, `dropped_total` equal the re-simulation's; `checks == 1`, `check_failures == 0`; 0
      validation messages under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` on a 120-frame run of the key; `fallbackDraws == 0`.
- [ ] O7: `gpu_allocations == 0` on `particles-pool-late` (warm-up past the creation frame and past the first check-buffer allocation —
      the readback buffers are created at module construction when the flag is set, m11).

Feasibility: as ticket 31a (strict arithmetic on both sides, integer counts); the check reads the same words the kernels wrote, after the
frame's event (`checkGpuScene` timing).

Identity: scenes without emitters 0 px 8 bit; pool 0 ULP against the re-simulation and run to run. Resolve module: untouched.
Determinism: bit-reproducible with the same seeds, script and timestep under `--pipeline-sync` (31a's declared rule).
Cost: the check is a debug path (one readback per N frames); no product cost. D2 band: not triggered. Struct growth: none.
Commands (one GPU process at a time, `python3 tools/gpu_lock.py`; every run `--pipeline-sync`; about 10 min of GPU):
```
cmake --build build/release && ctest --test-dir build/release --output-on-failure -R "particle"
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --expect green \
   --only particles-pool --only particles-pool-late --only particles-pool-pause --only particles-pool@overflow \
   --only particles-pool@apple9 --only particles-pool@rt --only particles-pool@async --only particles-pool@transients \
   --only particles-pool@corrupt-order --only particles-pool@corrupt-seed --only particles-pool@corrupt-drop \
   --out build/f16/t31b                                                                      # 11 x ~15 s
build/release/particle_resim_cli --scenario particles-pool --steps 600 --dump build/f16/t31b/cli \
   && cmp build/f16/t31b/cli/pool-599.bin build/f16/t31b/particles-pool/dump/pool-599.bin
```
Timebox and fallback: 1 day. If positions or velocities differ by ULPs with the pragmas, 31a's safe-math fallback applies and the cost is
re-measured; if PAR-1 still fails the ticket is partial and PAR-1 stays red: the threshold is never relaxed.
Out of this ticket: the kernels (31a); the order list check (32 extends this check); collision state skipping logic beyond the line format
(34); image references (33a).

Effect on existing checks: none — the check, the dump and the switches exist only with their flags; `tools/visual_check.sh`, the F13/F14
corpus and `tools/f15_check.py` never set them (0 px, descriptors unchanged).

## Proposed additions (for the planner)
- Ticket 03 (N15): `--debug-particles-dump DIR` is listed by the directive; the refusal "without `--debug-particles N`" stays as 03 wrote it.

## Round 1 changes
Split of 31 (N16): the readback check, the switches, the dump and PAR-1 live here; m11 (O7 asserted on the warmed-up late key, check
buffers created before measuring), m16 (the CPU re-simulation steps only in frames where the pass was encoded; determinism under
`--pipeline-sync`), N17 (01, 03, 04 in the header).
