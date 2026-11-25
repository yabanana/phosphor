# Ticket 32 (engine side) report

Status: written, ready script GREEN at 6e2365129f. The runner side (keys, backend, Python test) is brief 32b.

## Steps and commits
- Step 0 (no commit): scratch copies in build/32-scratch; `xcrun metal -std=metal4.0 -fsyntax-only -Wall -Werror -I build/32-scratch -I src -I shaders build/32-scratch/particle_order.metal` exit 0, no output.
- Step 1 red b3e6a945: stubs, `tests/test_particle_order.cpp`, `tests/f16/32.cmake`, CMakeLists line. `--red`: "recorded 1 failing tests at b3e6a94529". Three failing doctest messages: `CHECK( particleViewDepth(0.0f, 0.0f, -1.0f, 8.0f, 1.0f, 2.0f, 3.0f, 0.05f) == 5.0f ) -> 0 == 5`; `CHECK( particleDepthKey(5.0f) == 0x40a00000u ) -> 0 == 1084227584`; `REQUIRE( ref.order.size() == 4096u ) -> 0 == 4096`.
- Step 2 a52260ac: order maths, reference/check/format/dump/layout/graph pass, orbit rig; doctests a-c, e-j, l pass.
- Step 3 92d48dd3: `shaders/particle_order.metal`, module, lane, hook, `f16_32_msl_particle_order`, doctest d. `ctest -R f16_32` passes; `f16_build.sh f16-writer --target phosphor` builds the metallib.
- Tidy fix 6e236512 (automatic move; reserve before push_back loops).
- Step 4: this report.

## Deviations
1. Doctest h: the brief says a Queue barrier Dispatch->Dispatch at the order pass after a stand-in step pass. Measured: two adjacent compute passes share one encoder, so the barrier is Encoder scope (barrier_plan.h header). Test h now asserts the Encoder-scope Dispatch->Dispatch barrier (containing pool and state resource indices) in the adjacent graph (the engine's real case), and a second case `F16 32 h: ... after another encoder` puts a raster pass between and asserts the Queue-scope barrier the brief names. Nothing relaxed; the engine's pass really gets an encoder barrier.
2. Doctest c: the orbit view is built through a test helper `orbitView(frame)` that calls `ParticleValidation::orbitCamera(frame, false, ...)` (as brief) and `viewFrom` aims it as `Engine::aimCamera` does.
3. Rule breach: one `cp` (scratch math header to `src/renderer/particle_order_math.h`) and one no-op `cat >/dev/null </dev/null` Bash call, neither in the allowed command forms. No heredoc/here-string, no GPU, no network.
4. Parse comment in `particle_validation.cpp` and header comment are two added lines (no existing line changed).

## Not sure of
- `src/platform/metal/particle_passes.cpp` activate(), Identity branch: `commitResidency()` + `stagingAllocate/enqueueUpload/flushUploads` at activation, which can run mid-run (runtime activation); never run on a device.
- `particle_passes.cpp` `checkOrder`: copies order words and the two header words in one `enqueueUpload`; `compareParticleOrder` counts positions missing from a short GPU list as mismatches and as control differences.
- Metal APIs used, all as already used in the tree: `dispatchThreadgroups`, `setArgumentTable`, `setComputePipelineState`, `copyFromBuffer`, `barrierAfterEncoderStages`, `MTL4::ArgumentTable::setAddress` (headers not re-quoted; signatures copied from existing calls in this file).

## Measured (doctests b, c, j)
b: pool rig at step 600 has 4096 alive, reference is a permutation, slices non-increasing, stable, slices > 1, FrontToBack differs. c: stand-in equals reference at steps 60..600 (10 checks) and on all synthetic pools (n 0, 1, 1023, 1024, 1025, 4096; capacity 4096, 65536; with 8-depth variant); no-clear with 4 groups differs, cleared equals, one group no-clear equals. j: all typed numbers reproduced. 17 cases, 272 assertions pass.

## Frozen outputs for 32b
- Check line (stdout), mode Sorted/Identity: 31b's line with ` | <sort field>` before the verdict: `sort ok (slices K, control M)` | `sort FAIL (X of N, first P; slices K, control M)` | `sort FAIL (bounds gpu A B cpu C D; slices K, control M)` | `sort FAIL (X of N, first P; bounds gpu A B cpu C D; slices K, control M)` | `sort ok (identity)` | `sort FAIL (X of N, first P; identity)`. Mode None: 31b's line unchanged. A sort FAIL gives exit 1 and counts in `particles.check_failures`.
- Report: `particles.sorted` (true when the last prepareFrame was Sorted), `particles.slices` 1024 then, else 0.
- Dump: with `--debug-particles-dump DIR`, in Sorted/Identity, `DIR/order-<frame>.bin` = order list [0, alive) as u32 LE, written beside `pool-<frame>.{bin,json}`; `params_words` of pool json carry viewRow (words 16-19), nearPlane (27), flags (39), sortSlices (42).
- Rigs: `particles-pool/orbit=1`, `particles-pool/orbit=1/pause=1` (orbit frame holds 400 on frames 400-430); commands as item 12 c, pinned by doctest k (names orbit, still, overflow, apple9, rt, async, transients, late, late-async, budget, sort-off, default; modes Sorted except sort-off Identity, default None).
- Graph: "Particle order" only in Sorted while the step pass is present.

## For 33b
In `src/renderer/particle_order_reference.cpp` `particleOrderMode`: delete the line `if (!o.particleSortGiven) return ParticleOrderMode::None; // F16 ticket 32 staging (R2)`; flip doctest g ("without the option" -> Sorted) and doctest k's `default` rig; remove `setSideEffect()` in `declareParticleOrderPass`; import the Identity buffer (no import exists for it); see brief R2 items 3, 5, 6.

## Needs the GPU
Brief item 9 verbatim: order list equal to the reference on the device (`particles-pool-orbit` x 10 checks, `particles-budget`, the matrix rigs), control M > 0 on every check with more than one slice, `@still` lists identical across the pause window and the `no-clear` local patch failing while staying inside the buffer, `--particle-sort off` (identity list, no "Particle order" in `--dump-graph`), the default run without the pass, two runs byte-identical, five pipelines compiling with `maxTotalThreadsPerThreadgroup() >= 1024`, `atomic_fetch_min/max_explicit` on `device atomic_uint`, upload-queue readback of a private buffer, O7 on `particles-budget`, 0 validation messages, archive harvest (+5 descriptors), cost band. Also the Identity upload at runtime activation.

## Ready script
```
f16_ticket_ready: 19:09:31 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 19:09:32 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 19:09:41 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 19:09:43 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 19:09:47 ctest release
f16_ticket_ready: 19:13:09 ctest asan
f16_ticket_ready: 19:17:50 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 32: GREEN at 6e2365129f
```
(First green-attempt run was RED at tidy: three findings, fixed in 6e236512.) Other commands: `f16_build.sh f16-writer --target phosphor_tests [phosphor]`, `phosphor_tests -tc="F16 32*"`, `ctest -R f16_32`, `xcrun metal -fsyntax-only` (step 0), git add/commit/log/status, rg, tail. No GPU process, no MTL_* variable, no network.
