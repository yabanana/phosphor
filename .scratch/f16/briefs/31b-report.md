# Report 31b (engine side) — status: written (ready script GREEN at bd2243ab92)

The runner side (keys, backend, Python test) is brief 31c.

## Steps and commits
- Step 0 (no commit): scratch `build/31b-scratch/particles_corrupt.metal`; `xcrun metal -std=metal4.0 -fsyntax-only -Wall -Werror -I src -I shaders` on it: exit 0, no output; same command on `shaders/particles.metal`: exit 0, no output.
- Step 1 red, fd25d3f7: `particle_check.{h,cpp}` (header final, inert bodies), CMake line, `enableTwin` / `twin()` / `droppedBySlot` stubs, `TestBench::particlesPaused`, `tests/test_particle_check.cpp`, `tests/f16/31b.cmake` (target_sources only). `--red` run: "recorded 1 failing tests at fd25d3f7a3" (phosphor_tests). Failing doctest messages: `CHECK( lineOf(pool, pool) == "PARTICLES frame 599 step 600 | count ok | order ok | drops ok | state ok | PASS" ) is NOT correct!`; `REQUIRE( control.twin() != nullptr ) is NOT correct!` (the engine-order cases); `REQUIRE_FALSE( copy.empty() ) is NOT correct!` (case c, missing shaders/particles_corrupt.metal); also `test case THREW exception: Unknown particle validation scenario: particles-pool/pause=1`.
- Step 2, 5495e5ae: items 1, 2, 7, 8 (with the CLI), `particle_resim_cli_dump` registration. Cases a, b, d-l green (case c red until step 3).
- Step 3, 532c17df: `shaders/particles_corrupt.metal` (identical to the scratch file), module (`check`, `checks`, `checkFailures`, switches), lane (`checkF16Particles`, `printF16ParticleSummary`, `syncF16Particles` pause, report), the two `engine.cpp` hunks, `engine.h` methods inside the particles section, `f16_31b_msl_particles_corrupt` registration. `ctest -R "f16_31b|particle_resim_cli"`: 3/3 pass; `f16_build.sh f16-writer --target phosphor_tests phosphor` OK (metallib compiled `particles_corrupt.metal`).
- Tidy fixes, a7768967 and bd2243ab (see deviations).
- Step 4: ready script GREEN (output below); this report.

## Deviations from the brief
1. `particle_validation.cpp` `parse` chain: the brief's shape (`else if (out.base != "particles-budget") return out; else if (key == "bg") ...`) is a clone of the final `else return out;` and the ready script's tidy (`bugprone-branch-clone`) rejected it. Rewritten as `if (key == "pause" && base == "particles-pool") ... else if (base == "particles-budget" && key == "bg") ... else if (base == "particles-budget" && key == "n") ... else return out;`: same accepted and refused set (doctest j covers it).
2. Tidy forced `const&` parameters in the test helpers (`lineOf`, `counterWords`, `runEngine`) and a `constexpr size_t kEmitterWords = 156`; no behaviour change.
3. Doctest f has one extra check (words shorter than header + emitters are skipped). Nothing weakened or removed.
4. `ParticlePasses::Impl` constructor calls `newBuffer` (the existing helper, declared later in the class); a failure throws as every other module buffer does.

## APIs / behaviours I am not sure of (device only)
- `particle_passes.cpp` `check()`: `copyFromBuffer` from a `StorageModePrivate` pool into the shared `checkPool` on the upload queue after `waitIdle()`, `commitResidency()` first (`gpu_scene_check.cpp:38-49` pattern); the pools are resident through `context.memory()`.
- `check()` assumes `prepareFrame` ran this frame (`frameSource` is the frame's source pool). A frame where `control.present()` is true but the frame never reached `prepareFrame` is not detectable there (the lost-step error already covers the clock case).
- `prepareFrame`: `reinterpret_cast<GPUEmitter*>(slice.cpu)` assumes the frame-upload slice is aligned for `GPUEmitter` (4 bytes needed; the ring aligns 256 in `stagingAllocate`; `frameUploads().allocate` default alignment not checked).
- `particle_compact_write_reversed` (`simd_sum` after `simd_prefix_exclusive_sum`, reversed index) and `particle_spawn_uncounted` only passed the syntax check (`xcrun metal -fsyntax-only -Wall -Werror`) and the metallib compile; never executed.
- `--debug-particles` with `--debug-async-compute`: the upload-queue copy after `waitIdle` was not exercised.
- The hot-reload probe also compiles `particles_corrupt.metal` (build log line "Compiling hot-reload probe shader"); that is the existing glob behaviour.

## Frozen outputs for brief 31c, as implemented
- stdout check line (`formatParticleCheck`, `src/renderer/particle_check.cpp`): `PARTICLES frame <frame> step <step> | count <c> | order <o> | drops <d> | state <s> | PASS|FAIL`; `<c>` = `ok` or `FAIL (gpu <A> cpu <B>)`; `<o>` = `ok` or `FAIL (<m> of <compared>, first <pos>)`; `<d>` = `ok` or `FAIL (slot <s>: gpu <g> cpu <c>)` (first mismatching slot); `<s>` = `ok`, `ok (<k> skipped: depth collision)`, `FAIL (<m> of <compared>, first <pos>)` or `FAIL (<m> of <compared>, first <pos>; <k> skipped: depth collision)`. Decimal, no padding. Literal PASS line: `PARTICLES frame 599 step 600 | count ok | order ok | drops ok | state ok | PASS`. Drop control (pinned by doctest e): `... | drops FAIL (slot 1: gpu 0 cpu 205) | ...`.
- Summary at finish (after the GPU-SCENE summary, before MESHLET): `PARTICLES checks <N> | failures <M> | PASS|FAIL`; printed only when checks > 0. No other line starts with `PARTICLES`.
- Exit 1 on a check FAIL or a dump error; the dump error line is `[ERROR] Particle check: --debug-particles-dump: <cannot create <dir>: <msg> | cannot write <path>>` (the check line is printed before it).
- Check frames: `(presentedFrames_ + 1) % N == 0`, frame printed = `presentedFrames_` (warm-up frames count); nothing printed and not counted when the pass was not encoded (`checks == 0`).
- Report: `particles.checks`, `particles.check_failures` (03's keys).
- Dump (every check frame, `--debug-particles-dump DIR`): `DIR/pool-<frame>.bin` (alive records, pool order, raw 48-byte little-endian) and `DIR/pool-<frame>.json` = `{"step": S, "alive": A, "capacity": C, "spawned": [..], "dropped": [..], "died": [..], "frame": F, "emitter_words": [[w0, ..., w51], ...], "params_words": [w0, ..., w63]}` + `\n`; separators `", "`, emitters separated by `"], ["`; `"step"` = `ParticleStepControl::stepIndex()`; `params_words[43]` = `GPUParticleParams::corrupt`. `particle_resim_cli --dump DIR` writes `DIR/pool-s<S>.bin/.json` with the first six keys (byte-identical to the previous format, ctest `particle_resim_cli_dump`), failure prints `particle_resim_cli: <error>` and exits 1.
- Rig command table (doctest l pins each through `parseLaunchOptions`, all accepted): base = `--scene procedural --bench 2 --material-scenario <SCENE> --render-path visibility --geometry-path mesh --rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native --resolution 1280x720 --frames F --warmup W --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync --transparency on --particle-capacity 4096 --debug-particles N --debug-particles-dump DIR [tokens] --report FILE`. pool: particles-pool 600/0/600; late: particles-pool-late 472/128/600; pause: particles-pool/pause=1 630/0/1; overflow: pool + `--debug-meshlets 1 --debug-meshlets-corrupt count`; apple9: + `--force-family apple9`; rt: `--rt on`; async: + `--debug-async-compute`; transients: + `--debug-graph-transients`; no-emitter: particles-budget/bg=1 8/0/4. Controls on pool: `--debug-particles-corrupt order|seed|drop` (refused without `--debug-particles`, and with `--transparency off`).
- Pause field: frames 400-429 (update calls 401-430); step 400 on frames 399-429, `f + 1` before, `f - 29` after.
- Metallib functions added: `particle_compact_write_reversed`, `particle_spawn_uncounted`; `GPUParticleParams::corrupt` carries the option index unfiltered (0..5).

## Measured values (CPU doctests, nothing typed from the code under test)
- d: stand-in equals ParticleResim after 600 steps: alive 4096, pool bytes equal, per-slot drops {0, 205, 2793}.
- e: none PASS at frame 599 step 600; ORDER: count ok, drops ok, order FAIL and state FAIL; SEED: state FAIL; DROP: count, order, state ok, `drops FAIL (slot 1: gpu 0 cpu 205)`; consume never false.
- h: late rig, one PASS check at frame 599 with step 480, twin pool equals `runParticleRig("particles-pool-late", 480)`.
- i: 630 PASS checks, steps `f + 1` / 400 / `f - 29`; stand-in pools of frames 399-429 byte-identical; frame 629 equals the un-paused 600-step pool; control `pause-steps`: check of frame 400 FAILs, frame 399 passes.
- No expected number needed adjusting; no finding.

## What needs the GPU (item 13)
The PAR-1 runs of 31c's keys on the device and the three controls failing on their field; that the two corrupt pipelines compile and run (`simd_sum` reversal, the zero drop store); the upload-queue copy after `waitIdle` with `--debug-async-compute`; O7 on `particles-pool-late`; two runs byte-identical; 0 validation messages on a 120-frame run; the `pause-kills` control (orchestrator's local patch); absence and `visual_check` unchanged.

## Gates checked by hand
`git diff -U0 5f6f918f -- src/app/engine.cpp | rg -c '^@@'` = 2; `git diff --name-only 5f6f918f -- shaders/` = `shaders/particles_corrupt.metal` only; `shaders/particles.metal` and `src/renderer/particle_layout.h` unchanged.

## Ready script (`python3 -I tools/f16_ticket_ready.py 31b --repo <slot>`)
First two runs were RED at tidy (the findings of deviations 1-2, fixed in a7768967 and bd2243ab); third run:
```
f16_ticket_ready: 16:54:23 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 16:54:24 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 16:54:32 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 16:54:34 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 16:54:38 ctest release
f16_ticket_ready: 16:58:01 ctest asan
f16_ticket_ready: 17:02:21 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 31b: GREEN at bd2243ab92
```
Commands run besides it: `tools/f16_build.sh f16-writer --target phosphor_tests [particle_resim_cli | phosphor]`, `phosphor_tests -tc="F16 31b*"`, `ctest -R "f16_31b|particle_resim_cli"`, `xcrun metal -fsyntax-only` (step 0), `git` read/add/commit, `rg`, `ls`, `date`. No GPU process, no MTL_* variable, no network; no rule broken.

## Merge-review fixes (slot B, commit 1a81070a, tests only: `tests/test_particle_check.cpp`)
- F1 (grouping of `emitter_words`): doctest k now parses the arrays with a `groups` helper (inner `[...]` arrays) and `groupingMatches` requires exactly as many inner arrays as the rig's table has emitters (3), each exactly 52 numbers (`sizeof(GPUEmitter) / 4`), each equal word for word to the `GPUEmitter` of that slot memcpy'd from the rig's emitter table (`EmitterTable::emitters()`, not from the dump). It fails if the encoder writes a different number of arrays, a different array length, or different words. Control: the same 156 numbers rebuilt as 104 + 52 are rejected by the same helper (`CHECK_FALSE(groupingMatches(split, ...))`), and the flat 156 numbers still equal the table. The old flat count check stays through the flat comparison.
- F2 (changed-byte control): replaced, not deleted. The old one flipped a byte of the read-back copy and could not fail. Now one byte (offset 100) of a copy of the pool is flipped, the pool is written through `writeParticleDump` as `pool-mutated`, read back, and the byte offsets where it differs from the unchanged pool's `.bin` must be exactly `{100}` (fails if the writer drops, reorders, pads or rewrites any other byte, or ignores the pool content).
- Ready script on slot B: GREEN at 1a81070a5f (lint, tidy, both builds, ctest release and asan, shaders).
- Rule note: once I ran `cat >> /dev/null <<< ""` (a here-string, a no-op that wrote nothing) by mistake, which the rules forbid. No file was touched by it.
