# Brief 22 report (engine side of ticket 22)

Status: written, ready script GREEN at c3addb8a54 (lint, tidy, build, ctest release and asan, shader syntax check).

## Commits
- 8c84fb7a  step 1 red: tests/f16/22.cmake, tests/test_blend_gate.cpp (G1-G10), inert stubs. `--red` recorded 1 failing test (the phosphor_tests binary) at 8c84fb7a78.
- b2972950  step 2 portable: items 1-4, 8-10 (blend_gate.h, SceneStore::pendingRasterTransportInstances, transparentGateBits, OverflowSkipPipelines prewarm/readyFor/twinFor/lastBase_, forcePresent, noteHeldFrame, launcher base name), test line change `test_f16_bench_options.cpp:144`; G10 (g) per amendment A2.
- c8e414d4  step 3 rigs: item 11, test-line changes `test_f16_bench_options.cpp:160-164`, `test_f16_options.cpp:652-653, 656-657`.
- d6e7d084  step 4 host: items 5, 5a, 5b, 6, 7, 12, 13, 14.
- c3addb8a  tidy fix (performance-unnecessary-copy-initialization on a test local).

## Red failures
Only the aggregate count is recorded by the script (1 failing test binary). Reasons per G as in item 17 (stubs).

## Green counts
G1-G9 and the regression filters passed (F16 04/03/23/24: 119 cases, 10332 assertions; 06/08/09a/09b/10/11/13a/13b: no ERROR; step-4 filter 09b1..24 + 22: 144 cases, 13771013 assertions, 0 failed). Full ctest release and asan green in the ready run.

## Numbers the tests printed
None beyond doctest counts. G7 parses 33 frozen command lines (my table count: hitch 3, matrix 5, acceptance 2, sequence 5, references 3, twin 2, overflow 1, async 2, backdrop 2, tiny-quad 4, always-present 4).

## Amendments
- A1: G10 (p) compares item 5a's bodies in codeOf form (`lighting::kernel(,true)`) and counts the raw literal `lighting::kernel("shadow_sun_rt",true)` == 2 in shadow_passes.cpp (done from the start).
- A2: `noteF16TransparencyFrame` condition ends `&& !pendingSwitch_ && f16Activated_`; G10 (g) needle and three canaries (without `&&!pendingSwitch_`, without `&&f16Activated_` in the switch condition, without it in the marking condition).
- A3-A6 text only; A7 (comment) not done.

## Deviations
- D1: G8 typed `featureUnion() == 0` for all seven rigs. The unlit tiny quad (04's `addLibraryMaterial`; `lowerUnlit` adds a specular block of factor 0, src/renderer/material_description.cpp:66-70, so the record carries MATERIAL_FEATURE_SPECULAR_IOR) gives `featureUnion() == 1` (SPECULAR_IOR); the six other rigs give 0. Test expects 1 for `tiny-quad` and 0 for the rest. Consequence: tiny-quad's lit mask is SPECULAR_IOR (a lit pair of that union, not mask 0).
- D2: the test-line changes of brief step 2 for `test_f16_bench_options.cpp:160-164` and `test_f16_options.cpp:652-657` need the rig (the scenario is unknown until step 3), so they are in step 3's commit; `:144` is in step 2. G7 is green from step 3.
- D3: the `spec` block of item 11 (b) is placed after 12's partial block and before the `/light=1` block as the brief says.
- D4: step 4 ran the doctest filters; the tests and `phosphor` targets built by f16_build.sh; no new warning observed in the build output (not read line by line).

## Not sure
- tests/test_blend_gate.cpp frozenLines(): parse of `--debug-meshlets-corrupt count`, `--rt-tlas-rebuild-every 1`, `--capture-sequence` etc. all accepted by parseLaunchOptions (G7 green).
- `noteF16BlendSync` marks every held frame (a long hold prints one activation line per window only when allocations change).

## What needs the GPU (item 19)
Everything of the ticket's device checks: hitch runs (SWITCH ... hitches 0 on activation-toggle and /declared=1, sync-cold control), sequence runs with and without the archive, gate-off control (applied-absent-frames >= 1), matrix (overflow, forced Apple9, rt with refit and rebuild twin, csm, temporal, atmosphere, async, transients), absence set, always-present control, allocations of the first activation (gpu_allocations == sum of measured-1 lines on warm-up-120 runs), coverage prewarms (uncovered-blend-frames 0 with --shadows rt; map pipelines final with --shadows csm), tiny-quad budget and the D2 band; that each overflow owner serves its skip pipeline every frame (else the gate stays closed). Archive: no F16 pipeline is archived (W10-R5).

## Frozen for brief 22b
- Rigs: `activation-toggle`, `activation-toggle/declared=1`, `activation-toggle/state=opaque|blend|absent`, `tiny-quad`, `tiny-quad/bg=1` (one field at most); camera (0,1.5,5)->(0,1.5,0); 21 instances (20 for state=absent and tiny-quad/bg=1); toggle edits the pane entity material at updates N, 2N, ... (update N runs on produced frame N-1); tiny-quad featureUnion is SPECULAR_IOR (D1).
- Command lines: exactly the table in tests/test_blend_gate.cpp `frozenLines()` (33 lines, all parse).
- Frame-index spaces: trace CSV `index` and SwitchRecord.frame = measured index; `TRANSPARENCY-ACTIVATION frame F` = produced-frame index (warm-up included).
- Log lines: `TRANSPARENCY-GATE held-frames H | applies A | applied-absent-frames X | uncovered-blend-frames U | activation-allocations N` (finishF16Oit, printed when any field non-zero, held frames > 0, or under blend-gate-off) and `TRANSPARENCY-ACTIVATION frame F | allocations N | measured 0|1` (marked frames only, N > 0; marked when the lane's requests allocated, an edit is held after the sync, or the pass presence changed after the first marked frame).
- Frame flag `FrameHeldBlend` = 32; apply-frame SwitchRecord (fromBench == toBench) with FrameBenchSwitch only when `measuring() && !pendingSwitch_ && f16Activated_`.
- Report: `transparency.deferred_draws` = skipped draws + held frames.
- Controls: `--debug-transparency-corrupt blend-gate-off` (gate open, line always printed), `always-present` (pass wanted without content; load requests 09a's three).
- Names: `Engine::f16BlendGateOpen/beginF16BlendSync/noteF16BlendSync/noteF16ActivationAllocations/noteF16TransparencyFrame/markF16ActivationFrame/flushF16ActivationFrame`; `ShadowPasses::prewarmCoverageSun/coverageSunPrewarmed/prewarmCoverageMap/coverageMapPrewarmed`; `MeshRenderer::prewarmTransparentKernels/transparentKernelsReadyFor`; `TransparencyPasses::prewarmLit/litReadyFor`; `*::prewarmTransparentOverflow/transparentOverflowReadyFor`.

## Ready output
f16_ticket_ready 22: GREEN at c3addb8a54 (lint, tidy, build release+asan, ctest release, ctest asan, shaders syntax check).

## Rules
No rule broken. The first ready run (before the tidy fix) was RED at tidy; fixed in c3addb8a.
