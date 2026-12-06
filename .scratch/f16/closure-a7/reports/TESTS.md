# WP TESTS report (closure round, attempt 7) - branch `closure/a7-tests` (base 48201b7a, binary build/release 17:18, M5 Max)
Commits (newest last; ENGINE-SIDE ones marked E): d0a8dce6 F16.10 / 1bd48c48 F16.40 / d3de5955 F16.38c (weak assertions) | 7c44c76e F16.20b (E: lag resets)
| fd35c3ff F16.35a (D9 rig) | d5620015 + f29fd6f4 + 0b89714f F16.46 (limits readout) | 5e939115 + 3380695b F16.28 (forward path) | a056ab37 F16.27c
(iv; E: bench variant) | 1d871b94 F16.14b (D10 guard) | 38655511 F16.18b (D12; E: ghost scenes) | c110e4cc + 0df9c2a7 F16.46 (batch, steps) | this report.
Engine-side (to review): lag fix = src/renderer/transparency_pass_rules.h (transparencyLagNeedsIdentity), src/platform/metal/transparency_passes.{h,cpp}
(invalidateLag, lagCarried_), src/app/engine.cpp (+1 line, the bench-switch hook), src/core/launch_options_f16.cpp (lag corrupt needs --temporal-views 1; 7c44c76e).
Scenes: src/testbench/transparency_validation.{h,cpp} (ras-foreground/emitter=soft, a056ab37), src/testbench/transmissive_shadow_validation.{h,cpp} (open ghost scenes, 38655511).
Everything else is tests/*, tools/*, .scratch. CPU: phosphor_tests 1947/1947 (19,322,402 assertions), ctest 186/186 (terrain_materials_verify skipped), python tests of every touched tool OK.
## Item 1, weak assertions (box: LOW review findings of tickets 10, 38c, 40)
Injected-defect proof, each defect applied alone to the engine/launcher source, suite rebuilt and run, then reverted (logs build/logs/mut-N-tests.log): P1 wrong-row insertion 17 cases fail;
P3 composite drops in*t 14; P4 marked pixel by z3!=0 6; T7 guide capture without a direct-lighting module 6; T5 white normal texel 1; G4 lag switch with several temporal views 1;
L7 lag target kept after a gap 1; L8 bench switch without invalidation 1; M4 generator capped at four fragments 1; H2 second counters import 1. Clean tree: 0 failures. All ten caught.
Note: the F16.35a message says "52 -> 58" tests; the real count is 44 -> 52 (history not rewritten).
## Item 2, 20b lag resets (box: W10-R10)
7c44c76e: the lag target is replaced at every presence gap and bench switch; doctests L6-L8 and G4. Device: `--switch-every 20 --frames 200 --debug-transparency-corrupt lag --temporal-views 1`
on oit-quads, API + shader validation: EXIT 0, no validation message, the run returns to the oit bench after 160 frames (2 visits; the first 120-frame run only visited six benches, so the step now has 200).
## Item 3, threadgroup limits (box: 46 "maxTotalThreadsPerThreadgroup")
`python3 -I tools/gpu_lock.py python3 -I tools/f16_threadgroup_limits.py BIN OUT`: gate met, 19 kernels all maxThreads 1024 (need 1024 or 64), four rigs (oit-quads, particles-bounce, decal-mask-64, decal-attached).
Two device findings fixed on the way: function names log as `phx_exact::<fn>` (parser) and decal_rows_resolve exists only with an attached row (4th rig). Controls: `--control no-collision` exit 1
(particle_update_depth never created), `--control double-need` exit 1 (1024 < 2048). Results build/tests-final/limits*/summary.json.
## Item 4, coverage gaps (each key ran once on the device, controls fail)
- D9 `particles-lit-sun-late@async-compile`: GREEN, deferred_frames_total 2; control pipeline-sync holds 0 frames -> gate fails (exit 1).
- 27c(iv) `ras-foreground@emitter-soft`: GREEN, soft ratio 0.528 over 15897 emitter pixels (band 0.2-0.8), RAS-1 kept 0.9438; controls no-foreground-test (p99 0.739) and no-fade (ratio 1.0) fail.
- D12 `blend-ghost@csm-fog` (script backend ghost-csm-fog): GREEN, pane vs none 0 of 921600 pixels differ (max ulp 0); control caster-opaque 921600 of 921600 differ -> fails.
- 28.j3/j4 `tools/f16_forward_path_check.py`: ras-liquid-flat-bed on --render-path forward: requested true, effective false, reason "forward path" -> gate met; control visibility fails (effective true).
- D10 `lit-textured-tt` blind spot: closed at the SOURCE only (1d871b94: the transformed sample form carries its gradients through the matrix; source-scan test, injected defect caught).
  NOT closed on the device: the rig's matrix is identity plus offset, so a gradient error has the same pixel population as the cross-branch variance the key already shows; a device proof needs a
  scale != 1 twin, a fine checker texture and an engine control (shader + launch option), i.e. a new engine-side feature; left open and unticked.
## Item 5, D11 (REPORT ONLY, nothing fixed)
(a) acne bands, repro (F14 off, ghost room, 1280x720, frame 63, hdr): `phosphor --scene procedural --bench 2 --material-scenario blend-ghost-none --render-path visibility --geometry-path mesh
--resolution 1280x720 --frames 64 --warmup 0 --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync --offscreen --lighting legacy --gi off --reflections off --ao off
--lighting-denoise off --atmosphere off --fog off --clouds off --rt off --shadows csm --capture-linear X.pfm --capture-linear-frame 63 --capture-linear-signal hdr` against the same with `--rt on --shadows rt`.
Floor patches (`.scratch/f16/closure-a7/d11_bands.py`, row-mean RMS after a cubic detrend, relative to the mean): CSM 0.156 / 0.161, RT 0.00002 / 0.00001; CSM/RT floor ratio per row 0.52..1.0, dominant
period 6.5 rows, 55.6% of floor-patch pixels below 0.9 of RT; image build/d11-evidence/bands.png (left CSM, right RT; the PFMs are kept there). The sphere and the wall carry fine rows too.
(b) fully lit receiver below 1: `lit-shadow@csm` precondition (125,532 unoccluded pixels): 48,381 channel values != 1.0, max deficit 0.00341796875 = 7 x 2^-11 (tolerance 0.005); the opaque shadow signal
(`--material-scenario lit-shadow-opaque --shadows csm --shadow-map-size 8192 --capture-linear-signal shadow`, frame 127) has 88,121 of 890,883 pixels in (0.98,1] below 1, the smallest step exactly 2^-11
(78,214 pixels), up to 40 steps; the three channels are equal. Hypothesis, not tested: the CSM lit fraction is quantised in 2^-11 steps and the receiver-plane bias leaves rows self-shadowed.
## Device table: tests-batch.sh, build/tests-final, log build/logs/batch3.log (exit codes: limits 0, limits-c-nocoll 1, limits-c-double 1, forward 0, forward-c-vis 1, key-d9 0, key-27c-iv 0, key-d12 0, key-d11-lit 0 = all as expected)
The last three rows (d11-csm, d11-rt, lag-switch) never won the GPU lock in 45 min (12 waiters), so the batch was stopped; the same commands ran in the earlier session (build/tests-batch: exit 0 each; lag-switch at 200 frames). Big captures deleted.
## Remains: the D10 device half (above). No roadmap ticks made here (after the independent review). tools/f16_check.py takes the lock without waiting, so the batch polls it (one key needed 86 attempts).
