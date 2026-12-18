# Report of brief 33b (engine side: particle raster through mesh shaders in the Transparency pass)

Status: written (ready script GREEN at 217b8ea017). Nothing was run on a GPU.

## Commits
- febacee6 red (items 14: test file, tests/f16/33b.cmake target_sources, inert stubs of items 1, 2, 6, `partialParticles` field); `--red` recorded 1 failing test (phosphor_tests) at febacee607.
- e5bf4533 step 2, portable side: items 1, 2 (real texts), 4, 6 (all hunks), 10 (both rigs, all four files), 11 (three test lines).
- 2b5b88be step 3, shaders and host: items 3, 5, 7, 8, 9 and item 12's add_test.
- 217b8ea0 tidy-only fixes after the first full ready run (see deviations).
- report commit follows this file.

## Red
`-tc="F16 33b *"` on the red commit: 30 cases, 7 passed, 23 failed (32606 failed assertions, most from L1's sweep). Three quoted failures:
- `F16 33b S1 ... CHECK( state.particlesWanted() ) is NOT correct! values: CHECK( false )`
- `F16 33b G1 ... FATAL ERROR: REQUIRE( state.present() ) is NOT correct! values: REQUIRE( false )`
- `F16 33b O1 ... CHECK( particleOrderMode(options) == ParticleOrderMode::Sorted ) is NOT correct! values: CHECK( 0 == 1 )`
Passing at red: S4, S5, G4, C1-C3, M3 (as the brief predicted; M1 / M2 failed on the stub grid).

## Green
Step 3 (all 33b cases plus the regression filters of step 2 `F16 32*,33a*,22 ,12 ,04*,09b*,10 ,11 ,13b*,14*,24*,31a*,31b*,34*,F31a*`): 290 test cases, 290 passed, 0 failed, 13868172 assertions passed. ctest `f16_33b_msl|f16_33a_msl|f16_12_msl|f16_09b_msl|particle_resim_cli_image`: 6 of 6 passed. `f16_build.sh f16-writer --target phosphor`: exit 0.
Base check at step 0 (after rebuilding the stale binary): the step-0 filter set was green.

## Numbers the tests print / assert
L1 grid table (0 -> {0,0,1} ... 4294967295 -> {32768,4096,1}); L2 offsets 69888 / 16384 / 1052928 / 262144 / 16781568 / 4194304; C2 composites (0.25, 0.234375, 0.28125) and (0.234375, 0.25, 0.28125) exact; M2 counts 50 / 50 / 34 / 50 - evenInFirst32. No typed number turned out wrong.

## Gate 33B-DELETED-LINES (git diff --numstat ff8e5c24 per file, deleted column)
App.cmake 0, particle_draw_layout.h 0, particle_draw_rules.h 0, particles_raster.metal 0 (new), transparency_passes_particles.cpp 0 (new), particle_order_reference.h 3, particle_order_reference.cpp 2, particle_passes.h 2, particle_passes.cpp 5, transparency_pass_rules.h 5, transparency_passes.h 0, transparency_passes.cpp 1, engine_f16_oit.cpp 1, engine_f16_particles.cpp 0, particle_validation.h 0, particle_validation.cpp 1, transparency_validation.h 0, transparency_validation.cpp 0, test_particle_order.cpp 3. All as the gate expects. cmake/App.cmake: +1 line. Only change under shaders/: the new module. (I did not run the gate commands themselves.)

## Deviations
1. G2 (barrier check): the brief's "no barrier at that position whose producer stages contain StageFragment or StageTile" fails on any graph that keeps "Visibility opaque A": the Transparency pass reads the opaque depth, so the planner's merged queue barrier at that position has a Fragment producer (afterStages 2) for the DEPTH resource. I restricted the check to barriers whose every resource is a particle resource, plus a check that "Particle step" is a Compute pass; the "lists both particle resources" check is a single barrier listing both (as the brief says). Test file: tests/test_particle_raster.cpp G2.
2. P4 lists twelve statements (seven setAddress, setDepthStencil, setViewport, setRenderPipelineState, setArgumentTable, draw), the brief says "eleven"; all twelve are pinned.
3. P1 forbids `while` / `do` / `threadgroup_barrier` / `function_constant` as substrings of the whitespace-free code (`while`, `do{`, `;do`): no identifier-boundary scan is possible on that form.
4. `World` in the test file has no `SceneStore` member (not needed); unused helpers of the copy list (`replaceNth`, `replaceValue`, `noSortRig`, `rigBase` extras) were not copied; `rigBase` dump / report paths use `/tmp/f16-33b/...` strings (never written, parse only).
5. Tidy-only changes after the first full ready run (red on two clang-tidy findings, commit 217b8ea0): `transparency_passes_particles.cpp` `encodeParticleDraw` guard gained a leading `!enc ||` (analyzer false positive `clang-analyzer-core.CallAndMessage` in render_state_tracker.h:52); the test seeds `std::mt19937` through a `seededRng(u32)` helper (`bugprone-random-generator-seed`). No assertion changed. This was one failed full run, then GREEN.
6. The G2 edit and the step-2 commit: the step-2 filter was green except G2 and O2 (O2 is the particle_passes.cpp side effect of step 3); G2 was fixed before the step-2 commit and verified in the step-3 run. Step 3's first `phosphor` build ran before one `syncF16Particles` edit (failed Edit on a non-unique anchor, redone with more context); `phosphor_tests` was rebuilt after it, and the full ready run built everything again.
7. The ready run also rebuilds; the step-0 base run needed a rebuild of the stale `phosphor_tests` first (exit 1 with the stale binary).

## Not sure (file:line)
- tests/test_particle_raster.cpp G2: barrier-resource semantics (`Barrier::resources` = resources that caused it) read from render_graph.h:423-429.
- src/platform/metal/particle_passes.cpp `drawBindings`: `m.orderLayout.order` is 0 for Identity (default-constructed layout); the code compiles and is as in the brief.
- Everything device-related (below).

## Needs the GPU (item 15, copied)
Every gate of the ticket (PAR-4 on `particles-image-sparse` and `-dense` with the `pool-order` control, PAR-4b on `particles-budget@count` and `particles-cap@count` with `skip-group`); the mesh pipeline's creation with a 128-vertex / 64-triangle output and the explicit imageblock (`PipelineCache` refuses a reported sample length other than 56: log line `Pipeline Particle draw: imageblock sample length declared 56, reported ...`); `simd_sum` and the atomic in a mesh threadgroup; the 2D grid on the device (`/n=1048576`); MTL4 argument-table snapshot semantics after the surface draw rebinds slots 6-10; the depth test of the quads against the opaque depth; the view-row cull in Identity mode; the argument kernel's `maxTotalThreadsPerThreadgroup >= 1`; the reservation's surface counts (`particles-cap@surfaces`); the frame where "Particle draw arguments" is read at Object|Mesh right after "Particle order" writes it; the path matrix (overflow, Apple9, `--rt on`, async, transients, late key without `--pipeline-sync`); validation messages; the archive (metal-tt link order of the new module); the cost. Also not run: the orchestrator's CPU gates (33B-BASE-AIR, archive, probes).

## Timebox
No condition fired (T1-T4 not reached; one full ready run red on tidy only, one green).

## Frozen for brief 33b1 (as implemented)
- Options: `--particle-sort` defaults to on (`particleOrderMode` = `o.particleSort ? Sorted : Identity`; no flag = Sorted); `--particles off` / `--transparency off` / forward path build no particle module (`initF16Particles` unchanged); `--debug-particles-corrupt skip-group` makes threadgroup 0 of the draw emit and count nothing (`p.corrupt == PARTICLE_CORRUPT_SKIP_GROUP && group == 0u`).
- Report: `particles.drawn_last` = `TransparencyPasses::particleDrawnLast()` = word 0 of the drawn counter of the last completed frame (0 for a frame without the particle draw), set in `fillF16ParticleReport` (`report.drawnLast`); `transparency.deferred_draws` = skippedDraws_ (surface draws counted only when `wanted()`, plus particle draws counted when `particlesPresent()` and not encodable) + heldFrames_; `transparency.pass_present` true in a present emitter scene; `particles.sorted` true by default. No other report field changed.
- Log lines of a run-time emitter activation (R23 a): `TRANSPARENCY-ACTIVATION frame F | allocations N | measured 0|1` and a final `TRANSPARENCY-GATE ... | activation-allocations N` line come from ticket 22's existing code through `requestParticles(false)` inside `prepareF16Transparency`'s allocation window (before `noteF16ActivationAllocations`); later `transparency_->version()` changes record FrameBenchSwitch / activation marks; the gate counter's second argument is `transparency_->present() && transparency_->wanted()`. Not run: the exact lines are device evidence for 33b1.
- Pipelines: `Particle draw` (Mesh, functions {"", "particle_mesh", "particle_fs"}, mesh limits {0, 32, 0, 0}, output 0 RGBA16Float, imageblockSampleLength 56, no constant, final-only) and kernel `particle_draw_args` (`lighting::kernel("particle_draw_args")`); neither is a fallback draw.
- Dumps: unchanged formats; in Identity mode `params_words` 16-19 and 27 carry the view row and near plane (`fillParticleViewParams`), word 39 has no SORT bit and word 42 is unchanged.
- Rigs: `oit-partial-render/particles=1` (field `particles=1`, at most once, combinable with `bursts=0|no-far=1|over=1` and `bg=1`; adds the `ParticleValidation::spec("particles-budget")` emitter entity, kept in `lit_`; spec field `partialParticles`); `particles-image-sparse/late=1` and `particles-image-dense/late=1` (field `late=1`, at most once, image rigs only; `ParticleRigSpec::createFrame` = `ParticleValidation::ImageLateFrame` = 60, emitters created at the 61st update; `runParticleRig` creates them before step 0). No other option, rig, scenario or report field changed.
- Draw: consumes the same frame's `order-<f>.bin` entries [0, alive) (range base 0, count = min(alive, capacity)); the drawn counter is `particles_raster.metal` word 0, 16 B per frame slot.
- Static reservation: `mesh_->setParticleCapacity(particles_->capacity())` in `loadF16Particles` and at the end of `syncF16Particles` (both statements; `file-wide setParticleCapacity( == 2`).

## Rules broken
None known. The primary-directory notes of the harness changed twice during the run; every command and edit used absolute paths inside the slot.

## Ready-script output (second full run)
```
f16_ticket_ready: lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: ctest release
f16_ticket_ready: ctest asan
f16_ticket_ready: shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 33b: GREEN at 217b8ea017
```
