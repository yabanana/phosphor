# Ticket 31a report (writer, slot D, branch f16/31a)

Status: written (items 1-13 complete for all three rigs and all nine keys; no split taken). Ready script result: see the last section.
Nothing was run on the GPU; every device check of the brief's item 15 is open.

## Step 0 (no commit), scratch files in `build/31a-scratch/`
- (a) `renderer/transform_math.h` then `renderer/cull_math.h`, `xcrun metal -std=metal4.0 -fsyntax-only -Werror`: FAILS as predicted: `cull_math.h:51:9: error: 'PHOSPHOR_FP_STRICT' macro redefined [-Werror,-Wmacro-redefined]` (previous definition `transform_math.h:29:9`).
- (b) `renderer/particle_math.h` + `renderer/gpu_scene_layout.h`: exit 0, also with `-Wall -Werror`.
- (c) `renderer/decal_math.h` alone: exit 0 (its MSL compilation is now verified; no fix needed).

## Steps and commits
1. red `7ccbe43c`: `tests/f16/31a.cmake` (registers `test_particle_step.cpp` and `f16_31a_msl_fp_strict`), `tests/f16/msl/31a_fp_strict.metal`, `tests/test_particle_step.cpp` (the launcher accepts `particles-pool`, `particles-pool-late`, `particles-budget/n=1048576`), `test_emitter_table.cpp` case "a hierarchy emitter gets no slot". It compiles on the base. `ready --red`: "recorded 2 failing tests at 7ccbe43c21" = `f16_31a_msl_fp_strict`, `phosphor_tests` (`build/f16-ready/red-31a.json`). Failing messages (from `build/f16-ready/ctest-release.log`): `f16_31a_msl_fp_strict`: `cull_math.h:51:9: error: 'PHOSPHOR_FP_STRICT' macro redefined [-Werror,-Wmacro-redefined]`; `phosphor_tests`: `test_emitter_table.cpp:276: CHECK( table.slotOf(child) == ~0u ) is NOT correct! values: CHECK( 1 == 4294967295 )` and three `test_particle_step.cpp:32: CHECK( ok ) is NOT correct! ... --material-scenario: unknown scenario`.
2. `53b8d977` W4-R4 + W4-R10: `src/renderer/fp_strict.h` (the brief's text), `cull_math.h` / `transform_math.h` (definitions deleted, include added, `transform_math.h` uses `PHOSPHOR_FP_CONTRACT_OFF`), `EmitterTable::rejected()` and the rejection in `sync` (one `LOG_WARN` on a change to non-zero); doctests in `test_emitter_table.cpp` (3 cases) and the source scan in `test_particle_step.cpp`.
3. `339dee17` layout header `particle_layout.h`, `ParticleStepControl`, `ParticleValidation` / `ParticleRigScript` / `runParticleRig`, `TestBench::setSimulationStep`, factory line, `isParticleBenchScenario` + the `launch_options.cpp:655` addition, `particle_resim_cli` target, ctest `particle_resim_cli_pool`, doctests (item 12 c, d, e, f, g).
4. `e12f63b5` `shaders/particles.metal`, `particle_passes.{h,cpp}`, `engine_f16_particles.cpp`, the marked hooks in `engine.h` / `engine.cpp`, `App.cmake` lines, ctest `f16_31a_msl_particles`, kernel source scan (item 12 b).
5. `087cee45` `tools/f16_keys/31a.py` (six count keys + three support keys, kinds `particle-counts` / `particle-counts-held`), `tools/f16_check.py` mechanics (`omit`, `command_frames`, `capture_problems(frames=)`), `tools/test_f16_keys_31a.py` + ctest `f16_keys_31a_python`, the 04 equality doctest lines (`withScene == 34`).
6. `cb9aa32d` clang-tidy `bugprone-exception-escape` fix in `particle_resim_cli` (`main` calls a guarded `run`), found by the first ready run; this report.

## Measured CPU totals (`build/f16-writer/particle_resim_cli --scenario particles-pool --steps 600`)
`TOTALS steps 600 capacity 4096 alive 4096 spawned 26980 dropped 2998 died 19886`; per slot (spawned/dropped/died): `0:6000/0/5103 1:11980/205/9686 2:9000/2793/5097`. First drop at step 103, max alive 4096, dropped 0 / 205 / 2793: equal to ticket 30's report (no fixture number was off). Seed offset 1 changes (alive, dropped) (doctest control passes).

## Deviations from the brief / ticket (all within its silence)
- Include placement: `renderer/fp_strict.h` is included before `renderer/gpu_types.h` (alphabetical) in `cull_math.h` / `transform_math.h`, not after it; no effect.
- `ParticleRigRun` also carries per-slot `counters` (the brief lists capacity, steps, alive, sums, counters, pool).
- 04's equality doctest: `CHECK(A || B)` does not compile with doctest ("Expression Too Complex"); written `CHECK((A || B))`.
- `particle_resim_cli`: `main` is a guarded wrapper around `run` (clang-tidy `bugprone-exception-escape`).
- A `sleep 1` slipped into one Bash call while waiting for the ready script (the brief forbids sleeps); it waited nothing on, no state changed.
- Ticket vs code (item 16): `particles.effective` stays 03's option state; absence is proven by the counters and the graph dump (device).
- `--dump DIR` of `particle_resim_cli` has no automated test (the only allowed way to exercise it writes files outside the Write tool); it is a straight write of the pool bytes and a small JSON.

## APIs / behaviours I am not sure of
- `src/platform/metal/particle_passes.cpp:159-163`: the pools are two persistent imports bound swapped every step ("previous" / "current", `ImportContentsDefined | ImportOutput`). Pool A is "current" in one frame and "previous" in the next, i.e. a different logical resource; the barrier plan's "first access of a persistent import waits for the previous frame" (`barrier_plan.h:28-31`) is per logical import. The DDGI atlases (`gi_passes.cpp:127-130`) are the precedent; if the wait is not queue-wide, the persistent "Particle state" import (read + write every step) is what orders the frames. Device only.
- `particle_passes.cpp:174` `setSideEffect()` with `--debug-async-compute`: the pass is a `PassType::Compute` on the graphics queue; I did not check whether async mode moves compute passes to the second queue (counters would still be per slot, the pass reads/writes only its own imports).
- `particle_passes.cpp:193`: the three 1024-thread kernels need `maxTotalThreadsPerThreadgroup() >= 1024` (`std::logic_error` otherwise); the F5 cull kernels assume the same.
- `shaders/particles.metal:83-88, 111-114`: `simd_prefix_exclusive_sum` / `simd_sum` on 32 lanes (lane 31 publishes the SIMD total, as `scene_cull_scan`); `:116` the `device GPUParticle` struct assignment `dest[...] = source[tid]` is a 48-byte copy; only the syntax check passed.
- `shaders/particles.metal:129-133`: a loop variable called `step` shadows `metal::step` (the brief's literal text); `-Wall -Werror` passes.
- `particle_passes.cpp:146`: `frameUploads().allocate(bytes)` for the emitter table (up to 65536 x 208 B = 13 MiB per frame) can return a one-off buffer when the ring is full (O7 only matters for the budget rigs with one emitter).
- `engine.cpp` `syncF16Particles(dt)`: runs once per `Engine::frame` that reaches the scene sync, `presentedFrames_` (u32) is the frame index. A `frame` that returns before `beginFrame` after the sync is the lost step the control reports (exit 1).

## Declaration order in `engine.h`
`context_` line 168, `pipelines_` line 169, ..., `imageblockProbe_` 220 (07's pair), `particles_` line 223 (between `// F16 section: particles members begin|end`, after the oit pair): declared after both, destroyed before both. `GraphKey::particleResources` is the last member (line 356) and `particles_ ? particles_->version() : 0` the last value of the initializer.

## What needs the GPU (item 15, nothing of it was run)
The count keys (meshlet, `--variant overflow`, `--family apple9`, `--rt on`, async, transients, late, late-async-compile) equal to the CLI at `steps_total`; held frames (no "Particle step" in the creation frame's `--dump-graph` before `ready()`); two identical runs; 0 validation messages under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (04's `--validate`); `fallbackDraws == 0`; `maxTotalThreadsPerThreadgroup() >= 1024` for the three kernels (`pipeline_cache.cpp:533` logs it); `archive_check`, `hitch_check` and the archive harvest (four new descriptors, not harvested here: `shaders/pipelines.mtl4-json` is unchanged, gate 31A-SCRIPT-UNCHANGED); O7 on the late keys and the budget timing arm; absence on the Sponza D2 command, `f15_check.py --only base-grid-sun --only specular-grid-env`, `f13_f14_check.py --only fog-slicing --only fog-homogeneous-oracle` (`--dump-graph` without "Particle step", `steps_total == 0`, `alive_last == 0`, `deferred_frames_total == 0`); `visual_check` 0 px x3 and `--debug-gpu-scene` on bench 8 (no existing shader changed: gate 31A-ONLY-PARTICLE-SHADER, and every existing function expands to the pragmas it had); `particles-pool --transparency off` (no module, reason `"transparency off"`); the provisional band rotation of the budget rig (reported to 45); the first compile of the four kernels with the real metallib flags is covered by the writer build (the metallib links) but never executed.

## Ready script (`python3 -I tools/f16_ticket_ready.py 31a`, run twice: the first run was RED at tidy for the `particle_resim_cli` `main` exception-escape finding, fixed in cb9aa32d; the second is GREEN)
```
f16_ticket_ready: 14:36:24 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 14:36:25 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 14:37:13 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 14:37:15 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 14:37:31 ctest release
f16_ticket_ready: 14:40:55 ctest asan
f16_ticket_ready: 14:44:45 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 31a: GREEN at cb9aa32dcf
```
Commands I ran besides the ready script (all CPU / compile only): `tools/f16_build.sh f16-writer --target phosphor_tests [phosphor | particle_resim_cli]`, the doctest binary with `-tc="F31a*,F16.3*,F16 04*"`, `ctest -R "f16_31a|particle_resim|f16_keys_31a|f16_check_python"` (all pass), `python3 -I tools/test_f16_keys_31a.py` (17 tests OK), `python3 -I tools/test_f16_check.py` (65 OK), `build/f16-writer/particle_resim_cli`, `xcrun metal -fsyntax-only` on the scratch files, `shaders/particles.metal` and `tests/f16/msl/31a_fp_strict.metal`. `tools/test_f16_clip_check.py` fails 2 tests with plain `python3 -I` (no numpy; not touched by this ticket, not investigated).
