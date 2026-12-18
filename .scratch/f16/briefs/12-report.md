# Brief 12 report (engine side of ticket 12: partial render in the Transparency pass)

Status: written. The ready script is GREEN at 0e3b6db959. Timebox: no rule fired (T1-T4 not reached).

## Steps and commits (slot A, branch f16/12, base 98bbf80929)
- Step 0 (no commit): 14a and 14a1 merged; 12 not started; every anchor matched; lines `:1161` and `:583` as quoted; baseline `-tc="F16 14a*,F16 13b*,F16 11 *,F16 09b*"` green.
- Step 1 red, 08ad5156: tests/f16/12.cmake, tests/test_partial_render.cpp (C1, C2, M1, R1-R4, B1, G1, P1-P6), item 13's lines, item 1 complete, inert stubs. `--red` recorded "2 failing tests at 08ad5156c5" (the harness counts the phosphor_tests binary and the missing burst syntax ctest).
- Step 2 portable, 985a5c7f: items 3, 4 (renderer files), 9, 12. Green: `F16 12 C*,M*,R*,B*,G*`, `F16 13b I3*`, `F16 11 A*`, `F16 08 *`, `F16 04*`, `F16 14a*` = 79 cases, 2253309 assertions, 0 failed.
- Step 3 shaders and engine, e04b1849: items 2, 5, 6, 7, 8, 10, 11 and item 4's platform line. `F16 12 *`, `F16 11 P*`, `F16 09b*`, `F16 10 P*`, `F16 13b*`, `F16 14a*`, `F16 24*` = 113 cases green after one fix (below); `F16 12 P*` = 6 cases, 53 assertions green; ctest `f16_12_msl|f16_11_msl|f16_09b_msl` 3/3 passed; `f16_build.sh f16-writer --target phosphor` exit 0.
- Tidy-only fix, 0e3b6db9: the ready script's first run stopped at clang-tidy (`bugprone-suspicious-missing-comma`, tests/test_partial_render.cpp P1 needle list, three concatenated literals in an initializer list). Fix: the same text moved to a named `const std::string countersNeedle` (no assertion changed). Second ready run: GREEN. So the T1 count: one tidy-stopped run, one green run.
- Step 4: this report.

## Red failures (count and three messages)
Red failing set (cases of `F16 12 *` at the red commit): C1, C2, M1, R1-R4, B1, G1, P1-P6, plus item 13's `:1161` (11 P2) and `:583` (13b I3) and the D6 a / f insertions. Quoted from the C1, R3, P1 run at red (112 assertions, 70 failed):
- C1: `test_partial_render.cpp:916: CHECK( a.first == row.first ) is NOT correct! values: CHECK( 0 == 1 )` (also `CHECK( 0 == 5 )` on trianglesDrawn).
- R3: `test case THREW exception: Unknown transparency validation scenario: oit-partial-render`.
- P1: `CHECK( orderKernelsOk(code, raw) ) is NOT correct! values: CHECK( false )`.

## Numbers the tests printed / checked
- Deleted lines per file (`git diff --numstat 98bbf80929`): meshlet_transparent_order.metal 4, meshlet_check.cpp (renderer) 1, transparency_pass_rules.h 1, transparency_passes.cpp 1, test_transparent_order.cpp 1, test_overflow_indexed.cpp 1; every other allowed file 0 (transparent_cap_math.h, transparency_draw.metal, transparency_burst.metal, transparent_list.*, meshlet_check.h, platform meshlet_check.cpp, mesh_renderer.*, mesh_renderer_transparent.cpp, transparency_passes.h, transparency_passes_lit.cpp, engine.cpp, engine_f16_oit.cpp, transparency_validation.*, test_transparency_draw.cpp). This equals the gate's expected line.
- `threadgroup_barrier(` count in meshlet_transparent_order.metal: 13 (11 P2 line `:1161` passes).
- C1 table (20 rows) and the C2 control: the front-read stand-in gives `first` 4 (typed 4, reference 2): equal to the brief's values. No typed number turned out wrong.

## Deviations
- P4 canary 1 (test_partial_render.cpp): the brief says "the admission statement moved after `enc->setArgumentTable(rasterTable_,MTL::RenderStageFragment);`". My first text only inserted that call before the statement and did not fail the predicate; I corrected it to remove the statement and re-insert it after that call (the rebind after `encodeIcb`, which is that line in `encodeIndexedDraw`). No predicate string or expected value changed.
- P1 needle for the counters statement is held in a named string (tidy, see above); same text.
- Nothing else deviates from items 1-15.

## Not sure about
- tests/test_partial_render.cpp R4: positions/scales are compared with `nearly()` (1e-6 relative to max(1, value)), my reading of "Approx 1e-6".
- src/platform/metal/transparency_passes_lit.cpp: with `--debug-oit-burst` `litMeshHandle()` returns `burstMesh_` even before `requestLit` ran (then INVALID_PIPELINE); the draw is guarded by `litReady()`/`drawReady()` as for the lit pair.
- shaders/meshlet_transparent_order.metal: the 1024-thread limit of `transparent_order_prefix` after the extra registers is unknown (see GPU list).

## Frozen for brief 12b
- Rig base string `oit-partial-render` (`TransparencyValidation::PartialRenderRig`), not one of the ten (`scenarios().size() == 10`), valid through `validScenario`. Fields (each once, at most one of the first three): `/bursts=0` (P_far and P_near only), `/no-far=1` (bursts and P_near), `/over=1` (five bursts, `BurstCount + 1`); `/bg=1` combines with each (backdrop only: no blended entity). Anything else (`/bursts=1`, `/no-far`, `/over=2`, duplicates, `/dup`, `/light`, `/order`, `/n`, a trailing `/`) is refused and `spec` throws. `--debug-oit-order` does not apply.
- Spec members: `partialRender`, `partialBursts` (4, 0, 5; 0 with `/bg=1`), `partialFar` (false with `/no-far=1`, `/bg=1`), `partialNear` (false with `/bg=1`). Listing indices: 0 = P_far, 1 + k = burst k, 1 + partialBursts = P_near, in creation order.
- Constants: `BurstColumns 1024`, `BurstRows 512`, `BurstCount 4`, `BurstTriangles 1048575`, `BurstVertices 525825`; quads P_far (2, 0.5, 0.25) alpha 0.5 at 4 m, burst (1, 1, 1) alpha 0 at 3 m, P_near (0.25, 1.5, 3) alpha 0.25 at 2 m (all full-screen, 1280 x 720); materials `oit-partial-far`, `oit-partial-burst`, `oit-partial-near` (unlit lowered, blended, double-sided); `burstGrid()` one mesh of 3 145 725 indices shared by all bursts, identical transforms. All entities are in `blended()`; no `lit_` guard change. Expected triangles in submission order: L = {2, 1048575 x 4, 2}; `/over=1` O = {2, 1048575 x 5, 2}; `/no-far=1` F = {1048575 x 4, 2}; admission at the 4 194 304 budget: L 0 / 4194304 / 0 / 0; O 2 / 4194302 / 1048577 / 2; F 0 / 4194302 / 0 / 0.
- Option `--debug-oit-burst` (`LaunchOptions::debugOitBurst`, already refused without the module and the visibility path): sets `TransparencyPasses::setBurst(true)` in `Engine::initF16Oit` when the module exists; `requestLit` then also requests the burst pipeline, `litMeshHandle()` returns it, `litReady()` requires it final. Nothing else changes (the lit pair stays requested and required).
- Burst pipeline: label `Transparency burst`; functions `transparency_object`, `transparency_mesh_burst`, `transparency_burst_fs` (shaders/transparency_burst.metal); mesh limits {32, 128, 384, 32}; RGBA16Float output; imageblock sample length 56; constant 28 = listBits | 8 (9 by default); final-only, never archived. Cache log lines (pipeline_cache.cpp, not edited): `Pipeline Transparency burst: imageblock sample length declared 56, reported 56`; failure `Pipeline Transparency burst failed`. The burst fragment is 09b's unlit row insertion (not 14a's lit fragment); the `--variant overflow` pair therefore compares it with the lit indexed fragment (R8, 14a's R26).
- Report fields (written in `Engine::fillF16OitReport`): `transparency.triangles_last`, `capped_triangles`, `capped_instances` = the cap counters of the LAST completed frame that ran the list (0 without the list or with an emitter-only scene); `capped_frames_total` = completed recorded frames with `instancesCapped != 0` (warm-up included, cumulative across bench switches). A bench switch resets the three "last" values (`releaseTransparentFrames`). `instancesCapped` is the index of the first admitted entry (the number of skipped instances).
- Self-check (`--debug-meshlets`): the transparent reference is the admitted tail of the order (`transparentAdmission` of the entries' `indexCount / 3` against the frame's `transparentTriangleBudget`, copied from the frame's parameters); the cap counters themselves are not compared.
- No other option, rig, scenario or report field changed; `shaders/pipelines.mtl4-json` untouched; no `tools/` file.

## Needs the GPU (item 17, copied)
The order kernels on the device (the saturating SIMD scan, the barriers, threadgroup memory, 1024 threads); the prefix kernel's readiness `state->maxTotalThreadsPerThreadgroup() < TRANSPARENT_ORDER_THREADS` (`mesh_renderer_transparent.cpp:71-75`): item 2 adds registers and two threadgroup words to `transparent_order_prefix`, and if the compiled kernel's limit drops below 1024 the transparent list never runs (11's one-time warning `Transparent order kernel %s runs at most ...`); the admission words read by `transparency_vs` through slot 8 of the indexed table (an ICB command inheriting buffers); PR-1 at the cap (the burst pipeline's admission, about 36 KiB of mesh output accepted only at pipeline creation: `Pipeline Transparency burst: imageblock sample length declared 56, reported 56`, never `Pipeline Transparency burst failed`; timebox D2 otherwise), the 4 M triangles inside the explicit-imageblock pass, the 0 ULP image against the CPU result of the two planes, its `/no-far=1` control; the over-cap acceptance (`/over=1`: `capped_triangles 1048577`, `capped_instances 2`, `capped_frames_total` == frames, capture == `/no-far=1`); the indexed pair (`--variant overflow`) and its slot-8 control; Apple9 counts; identity below the cap (every OIT key 0 ULP against `build/f16-pre12`, `--debug-meshlets 1` on `oit-quads` / `oit-planes-4`); the cost (`transparent_order_prefix` < 0.01 ms at 64 instances, the Transparency unit at the cap); GPU allocations 0 in measured frames; `memory.categories` (+4 B per slot of capacity per frame slot on blended scenes); the pipeline archive (the new module sorts before `transparency_draw.metal` in the globbed link order; metal-tt is link-order sensitive, W10-R5; my build has no archive step, the archive build and `tools/archive_check.sh` are the orchestrator's). Also unverified on the device: MSL of items 2, 7, 10 beyond `-fsyntax-only` (the ctests `f16_12_msl_transparency_burst`, `f16_11_msl_transparent_order`, `f16_09b_msl_transparency_draw` pass; the full metallib built in the `phosphor` target).

## Ready script output
```
f16_ticket_ready: 18:27:01 lint: bash tools/f16_trap_lint.sh --base
f16_ticket_ready: 18:27:02 tidy: bash tools/f16_tidy_diff.sh --base
f16_ticket_ready: 18:27:14 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 18:27:15 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 18:27:20 ctest release
f16_ticket_ready: 18:31:10 ctest asan
f16_ticket_ready: 18:36:55 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 12: GREEN at 0e3b6db959
```
(The first full run, before 0e3b6db9, stopped at tidy with the one finding above.)

## Rules broken
None that I know of. I read the red-run output through the Read tool and ran the cited doctest filters in the foreground for the red messages (no GPU, no redirection).
