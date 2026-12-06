# WP TESTS report (closure round, attempt 7) - branch `closure/a7-tests` (base 48201b7a, M5 Max); second pass after the review: D10 closed, review items 1-7 done
Commits, newest last (E = engine-side): d0a8dce6 F16.10 / 1bd48c48 F16.40 / d3de5955 F16.38c (weak assertions) | 7c44c76e F16.20b (E, first lag reset) | fd35c3ff F16.35a | d5620015 f29fd6f4
0b89714f F16.46 (limits) | 5e939115 3380695b F16.28 (forward path) | a056ab37 F16.27c (E: bench) | 1d871b94 F16.14b (D10 source guard) | 38655511 F16.18b (E: ghost scenes) | c110e4cc 0df9c2a7 4889623e
(batch, steps, first report) | REVIEW ROUND: d25ea97a F16.46 (items 5, 6) | 856d469f F16.18b (item 4) | 9465c34d F16.14b (D10 device, E) | 7eb21183 F16.20b (lag items 1-3, 7, E) | the last commit (this report, steps, batch).
Engine-side files of the review round: D10 = shaders/material_shading.h (one guarded statement), src/renderer/{gpu_types.h,material_extension_pack.*,scene_store.*}, src/app/engine.cpp (1 line),
src/core/launch_options*, src/testbench/transparency_validation.*; lag = shaders/transparency.metal (composite), src/renderer/transparency_pass_rules.h, src/platform/metal/transparency_passes.*, src/app/engine.cpp
and engine_f16_oit.cpp, src/diagnostics/bench_report.*, gpu_types.h, launch_options_f16.cpp; ghost = src/testbench/transmissive_shadow_validation.cpp (the NEW scene only).
CPU: phosphor_tests 1949/1949; ctest 186 passed + terrain_materials_verify skipped; tools/test_f16_lag_resets.py 26 tests.
## D10 closed on the device (9465c34d)
Twin `lit-textured-alpha1/xf-candidate=1` (scale 2, quarter turn, offset) against `xf-twin=1` (the same checker pre-baked through the matrix, offset only); control `--debug-transparency-corrupt tt-gradient`
= bit 31 of record 0's slotMask read in the transformed branch of sampleSlot (runtime data: no function constant, no descriptor; committed shaders/pipelines.mtl4-json untouched, built input sha 51290e38 equal in both
binaries). Key `lit-textured-xf` under --validate (API + shader validation): GREEN; clean twin max abs 1.953e-3 (2^-9, one half-precision step, one pixel; p99.9 2.4e-4; bound 2^-8 = 3.906e-3, set from this
measurement), control max abs 54.0 and 38.8 % of 35,996 pixels over the bound (needs 25 %) -> control fails the gate. NOTE: without --validate the capture of these scenes (and of the existing lit-textured-tt, on the
baseline binary too) fails on archive-miss INFO lines ("Failed with error"): run these keys with --validate.
Identity, option off, baseline = HEAD binary on this machine: visual_check 8 benches 0 of 5,760,000 pixels each; keys lit-textured-tt, lit-textured, lit-features (--validate) 183 files bit for bit equal; f15 texture
transform fixture and decal-normal-plane captures equal (185 files compared, 0 differ). (An extra identity batch on eight pure OIT keys (oit-planes-4, oit-quads, oit-absorbers, ...) waited 60 min for the GPU lock behind 20 other holders and was withdrawn; the lit-textured captures above run the same composite every frame.)
## Review items (all done; device runs one gpu_lock session, no validation message)
1 region (7eb21183): rule keyed on the render region; L7 truth table has region cases; `--post --resolution-script 30` at 1280x720: lag_resets [0,30,60,90,120,150]; control lag-no-reset [0] fails.
2 epoch: params.sceneEpoch = sceneEpoch_ (both increment sites feed it), invalidateLag removed (L8 pins the wiring).  3 O7: reallocation only without a target or on a backing-size change; activation-toggle run
(presence gap every other 40 frames): gpu_allocations 0 over the measured frames, resets [40,119,199,279,359,439].  7 counter: report `transparency.lag_resets`; switch run [0,160] equals the switch frames;
control lag-no-reset fails all three steps (a7tests.lag-*).
4 ghost (856d469f): pane of blend-ghost-open to y in [3.7, 7.7] (lower edge 30.9 deg above the eye vs a 24 deg view top; before 21.7 deg), comment corrected, OG1 pins + angle test; key blend-ghost@csm-fog GREEN
(pane vs none 0 of 921,600 differ, caster-opaque 921,600 differ); no other scene touched. 5, 6 (d25ea97a): openGhostScenarios in the 44a class test; orders.size() checks removed (new M2b: a stand-in insertion
must fail the every-order predicate); T5 (vii) compares emission (6419 nonzero cases); the L8 canaries run on mutated source and must fail (in 7eb21183).
## Earlier items (unchanged): weak assertions caught 10/10 injected defects; limits readout 19 kernels at 1024 + 2 failing controls; forward-path check + control; D9, 27c(iv) keys green with controls failing.
## D11 untouched (report-only repros in the first report, commit 4889623e). No roadmap ticks. Step fragments: .scratch/f16/closure-a7/steps/TESTS.{json,md} (15 steps), tests-batch.sh (TESTS_BATCH_LOCKED=1 = one gpu_lock hold).
