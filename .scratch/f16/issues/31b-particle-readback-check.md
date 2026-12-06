# 31b: Particle readback check, pool dump and corruption switches (PAR-1)
Roadmap: F16.3   Blocked by: 31a — the pool, the counters, the step index, `particle_resim_cli`; 30 — `ParticleResim` and the step contract
(rules 1, 5, 6: pause and step clock); 03 — options `--debug-particles`, `--debug-particles-corrupt order|seed|drop`,
`--debug-particles-dump DIR` and the report fields `particles.checks`, `check_failures`; 04 — runner keys and `THRESHOLDS["PAR-1"]`; 01a —
GPU lock   Blocks: 32, 33a, 34, 35a, 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device (wave 8, 2026-11-25: engine side 096130be + b9f4c4c8, runner side (brief 31c) c721f9fb; residues W5-R2, W8-R2, W8-R4): the doctest, MSL-syntax and Python gates are green on the merged tree; no box is ticked — PAR-1 on the nine keys with the three controls failing on their own field, the two corrupt pipelines, the upload-queue copy under `--debug-async-compute`, O7 on the late rig, byte-identical reruns and the validation layers wait for the final battery. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): PAR-1 6/6 (controls `seed`, `order`, `drop` 3/3 fail), 9/9 keys including `particles-pool-pause`, `particles-pool-late` and `particles-check@no-emitter`; 18.31c.c1 / c2 (two runs, `pool-599.bin` byte-identical) and 22.31c.d PASS, `particles-pool-late` 0 allocations; patched control 26.31c.e (`pause-kills`) not run; PARTIAL: device gates met; open boxes: patched control `pause-kills` not run (26.31c.e). Planning status before writing: ready (round 3 corrected). Split of ticket 31 (directive N16): this part is the self-check and the frozen gate PAR-1.

Objective: `--debug-particles N` proves, every N frames, that the read-back pool equals the CPU re-simulation of ticket 30 at the same step
index bit for bit (count, order, drops for every emitter; state for non-colliding emitters) and exits 1 otherwise; each corruption switch
makes it fail; a paused stretch leaves the pool byte-identical; `--debug-particles-dump DIR` exports the pool for the image and collision
references of tickets 33a, 34, 35a, 35b.

Contracts touched:
- readback check, the `--debug-gpu-scene` pattern: NEW `src/renderer/particle_check.{h,cpp}` (portable compare and one-line format, follows
  `src/renderer/scene_check.h:39-71`; `CMakeLists.txt` next to `:104`), NEW `src/platform/metal/particle_check.{h,cpp}` (shared
  `MemoryCategory::Other` readback buffers created at module construction when the flag is set, sized for the capacity, so no check
  allocates in measured frames; a copy through `enqueueUpload` + `flushUploads`, as `src/platform/metal/gpu_scene_check.cpp:14-21,40-49`;
  `cmake/App.cmake` after `:182`), `Engine::checkParticles(slot)` beside `checkGpuScene` (`src/app/engine.cpp:2355-2370`), called where
  `checkGpuScene` is (`:1986`) with the cadence rule of `:1510`; summary line beside `:1086-1088`. With the flag on, the engine steps a
  `ParticleResim` with the same emitter table and the same `dt` in every frame in which ticket 31a's pass was encoded (held frames, 31a, step
  neither side; a paused frame steps both sides with `dt = 0`). stdout: `PARTICLES frame N step S | count ok | order ok | drops ok | state ok
  | PASS`; exit 1 on FAIL. For emitters with `EMITTER_FLAG_COLLIDE_DEPTH` the state is not compared (the CPU has no depth; decision 08):
  `state ok (N skipped: depth collision)` (ticket 34 adds those emitters).
- corruption switches (parsed like `src/core/launch_options.cpp:409-418`, values owned by ticket 03): `order` = `particle_compact_write`
  reverses the positions inside each SIMD-group; `seed` = the kernels hash with `seed + 1`; `drop` = `particle_spawn` does not count drops.
  Each acts through `GPUParticleParams::corrupt` (offset 172, ticket 02) only on check frames and must print FAIL.
- pause hook (directive R13, review M5): NEW `virtual bool particlesPaused() const { return false; }` in `TestBench`
  (`src/testbench/testbench.h:62`, beside `update`); the engine passes `dt = 0` to `EmitterTable::sync` and to the step while it returns
  true (ticket 30 rules 1, 5, 6: no particle word written, no orphan kill, no spawn, step index unchanged). Only the pause variant below
  overrides it.
- `--debug-particles-dump DIR`: at every check frame writes `pool-<frame>.bin` (the `alive` particles in pool order, 48-byte records of
  `GPUParticle`) and `pool-<frame>.json` (frame, `"step"` = `particles.steps_total`, alive, capacity, per-emitter spawned / dropped, the
  emitter table of the step, the `GPUParticleParams` of the step); `particle_resim_cli` (31a) writes the same records as
  `pool-s<steps>.bin/.json`, so a dump compares with `cmp` against the CLI dump of the same step count. Tickets 32 (order dump), 33a, 33b,
  34, 35a, 35b read it.
- report: fills `particles.checks`, `check_failures` (schema 13, ticket 03).
- bench and runner: keys `particles-pool` (PAR-1), `particles-pool-late` and `particles-pool-pause` in `tools/f16_check.py`,
  `THRESHOLDS["PAR-1"]` copied verbatim by ticket 04 from decision 12; the three controls as keys `particles-pool@corrupt-order`,
  `@corrupt-seed`, `@corrupt-drop` ("expect FAIL line, exit 1").
- Consumers of the dump: 32, 33a, 33b, 34, 35a, 35b.

Fixtures (all with 31a's flag set: `--scene procedural --bench 2`, environment 0, no lighting option, `--fixed-timestep`, `--pipeline-sync`):
- `particles-pool` (ticket 31a's run) with `--debug-particles 600` (one check at frame 599, i.e. after 600 steps) and
  `--debug-particles-dump build/f16/t31b/dump`.
- `particles-pool-pause` (review M5): the same rig, `particlesPaused()` true for frames 400–429, `--frames 630 --warmup 0
  --debug-particles 1`. The pause window is placed after the step-keyed destroy / re-create of E1 (steps 300 / 301, ticket 30), so no
  emitter changes while paused; the step index is 400 during the whole window and reaches 600 at frame 629.
- `particles-pool-late`: emitters created at frame 120, `--warmup 128 --frames 472`, `--debug-particles 600` (check at frame 599, at the
  run's own step count `S` read from the line and the dump).

F16 path matrix:
- meshlet: the gated run (mesh path, `--render-path visibility --geometry-path mesh`).
- indexed overflow: `particles-pool@overflow` = 04's `--variant overflow` switch (`--debug-meshlets 1 --debug-meshlets-corrupt count`;
  the meshlet self-check's exit 1 is accepted with the reason "overflow", the evidence is the `PARTICLES` line): PARTICLES PASS, dump
  byte-identical to the meshlet run. Directive S5 / review m4: nothing of 13b is needed (the simulation is independent of the transparent
  indexed draw).
- forced Apple9: + `--force-family apple9`: PASS (no preset-dependent pass, N2).
- `--rt on/off`: + `--rt on`: dump byte-identical (no ray in this ticket).
- reconstruction and reactive mask: N/A — no image contribution before ticket 33b.
- fog / atmosphere / clouds: N/A — the kernels read none of them.
- mirrored instances: N/A — particles are not instances.
- runtime activation: `particles-pool-late`: one graph compile, PASS at frame 599 against the re-simulation started at the first executed
  step; the dump equals the CLI's `pool-s<S>.bin` (`cmp`, compared by step index, R13).
- partial render: N/A — no raster pass.
- async-compute and graph-transients: same key + `--debug-async-compute`, then `--debug-graph-transients`: PASS.
- scenes without the feature: `--debug-particles` on a scene without an emitter prints no PARTICLES line and exits 0 (`checks == 0`);
  absence on the visibility path (directive S9) is 31a's set (Sponza D2, F15 material scenarios, F13/F14 fog cases), unchanged by this
  ticket's debug-only code; `tools/visual_check.sh` 0 px. With `--transparency off` the check has nothing to check (31a's rule, review m10):
  03 refuses `--debug-particles` there (03's round-3 rule).

Reference: `ParticleResim` (ticket 30) inside the engine, same `particle_math.h`, noise 0, no modelled approximation. Independent
validation: PAR-2 and the discrete closed form in ticket 30; the meshlet dump is also compared offline with `particle_resim_cli`'s dump of
the same script and step count (`cmp`), a second CPU path outside the engine process.

Gates (frozen, decision 12, verbatim):
- [x] PAR-1 pool state — reference: CPU re-simulation sharing the integrator header (contraction off), no collision; metric: alive count,
      order, dropped count, positions and velocities after 600 steps; threshold: exact (0 ULP on the read-back pool) — negative controls:
      seed + 1 (`--debug-particles-corrupt seed`); unstable compaction switch (`order`); drop switch (`drop`) — each must print FAIL and
      exit 1.
Ticket acceptance:
- [x] two runs of the key: `pool-599.bin` byte-identical (`cmp`), and identical to `particle_resim_cli`'s `pool-s600.bin`.
- [ ] pause (`particles-pool-pause`, review M5): PASS on every frame; the dumps of frames 399–429 byte-identical (31 files: the frame
      before the pause and the 30 paused frames), every one with `"step": 400`; `pool-629.bin` byte-identical to the un-paused
      `particles-pool`'s `pool-599.bin` (both at step 600) — negative control `pause-kills` (the local patch of ticket 30, recorded, not
      committed, here with E1 destroyed at frame 410 instead of step 300): the dumps inside the pause differ. — open at the final battery (attempt 6): patched control `pause-kills` not run (manual patch control, 26.31c.e); `particles-pool-pause` itself met
- [x] report `particles.alive_last`, `spawned_total`, `dropped_total` equal the re-simulation's; `checks == 1`, `check_failures == 0`; 0
      validation messages under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` on a 120-frame run of the key; `fallbackDraws == 0`.
- [x] O7: `gpu_allocations == 0` on `particles-pool-late` (warm-up past the creation frame and past the first check-buffer allocation —
      the readback buffers are created at module construction when the flag is set, m11).

Feasibility: as ticket 31a (strict arithmetic on both sides, integer counts); the check reads the same words the kernels wrote, after the
frame's event (`checkGpuScene` timing). The pause cannot change a byte: the update writes no particle word at `dt = 0`, the compaction
copies survivors in order, the spawn appends nothing (ticket 30 rules 1, 5).

Identity: scenes without emitters 0 px 8 bit; pool 0 ULP against the re-simulation and run to run. Resolve module: untouched.
Determinism: bit-reproducible with the same seeds, script and timestep at the same step index (31a's rule, R13).
Cost: the check is a debug path (one readback per N frames); no product cost and never part of a timing arm (R18). D2 band: not triggered.
Struct growth: none.
Commands (one GPU process at a time; the runner takes the GPU lock itself; every run `--pipeline-sync`; about 12 min of GPU, battery
above 40 %):
```
cmake --build build/release && ctest --test-dir build/release --output-on-failure -R "particle"
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --expect green \
   --only particles-pool --only particles-pool-late --only particles-pool-pause --only particles-pool@overflow \
   --only particles-pool@apple9 --only particles-pool@rt --only particles-pool@async --only particles-pool@transients \
   --only particles-pool@corrupt-order --only particles-pool@corrupt-seed --only particles-pool@corrupt-drop \
   --out build/f16/t31b                                                                      # 11 x ~15 s
build/release/particle_resim_cli --scenario particles-pool --steps 600 --dump build/f16/t31b/cli \
   && cmp build/f16/t31b/cli/pool-s600.bin build/f16/t31b/particles-pool/dump/pool-599.bin
```
Timebox and fallback: 1 day. If positions or velocities differ by ULPs with the pragmas, 31a's safe-math fallback applies and the cost is
re-measured; if PAR-1 still fails the ticket is partial and PAR-1 stays red: the threshold is never relaxed.
Out of this ticket: the kernels (31a); the order list check (32 extends this check); collision state skipping logic beyond the line format
(34); image references (33a).

Effect on existing checks: none — the check, the dump, the switches and the pause hook exist only with their flags or rig;
`tools/visual_check.sh`, the F13/F14 corpus and `tools/f15_check.py` never set them (0 px, descriptors unchanged).

## Proposed additions (for the planner)
- Ticket 03 (N15): `--debug-particles-dump DIR` is listed by the directive; the refusal "without `--debug-particles N`" stays as 03 wrote it.

## Round 1 changes
Split of 31 (N16): the readback check, the switches, the dump and PAR-1 live here; m11 (O7 asserted on the warmed-up late key, check
buffers created before measuring), m16 (the CPU re-simulation steps only in frames where the pass was encoded; determinism under
`--pipeline-sync`), N17 (01, 03, 04 in the header).

## Round 2 changes
- Glass-particles review M5 / directive R13: the pause window moves to frames 400–429 (after the step-keyed destroy / re-create of steps
  300 / 301), through the new `TestBench::particlesPaused()` hook; acceptance = 31 byte-identical dumps at step 400 and the final pool equal to
  the un-paused run at step 600; control `pause-kills`.
- Glass-particles review M4 / R13: dumps carry `"step"`; the CLI names dumps by step count; late keys compare by step index.
- Directive R18: the check is never in a timing arm (stated).
- Dependencies (R5): 31a, 30, 03, 04, 01 with reasons; Blocks gains 35a (it reads the dump format).
- Ticket 01 is split (directive R6): "01" in "Blocked by" is now 01a (GPU lock).

## Round 3 changes
- Review round 3 rated this ticket "pass"; consistency edits: directive S5 / review m4 (the `@overflow` key is 04's switch, no 13b edge);
  review m10 (with `--transparency off` there is no particle module, 31a's rule; 03 refuses `--debug-particles` there); directive
  S9 (absence on the visibility path is 31a's set).

