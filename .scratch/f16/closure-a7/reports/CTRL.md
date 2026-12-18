# WP CTRL report (closure round, attempt 7)
Branch `closure/a7-ctrl`, patches against phase/f16 `cc9f5f95` (all 29 apply to bat4, oit5, tests, excl, r7, mark, f78, linux); device macOS 27.3 (26C5047e), M5 Max; no sudo, no OS change. One `gpu_lock` session: unpatched vs patched binary per control; patch sha256 in `CTRL.md`. RED = patched fails its criterion for the stated reason while the unpatched build is green. Steps: `steps/CTRL.json` (32 steps after the 2026-12-06 pin follow-up, BAT merge: 0 problems, `plan` expands rows 11/18/22/24), judge `tools/f16_battery/patches/ctrl_step.py`, A/B runner `run_controls.py`.
| control -> patch | verdict | reason (failing metric) |
|---|---|---|
| 09a.d3, 09b1.f3 -> 09a.d3.patch (= 09b1.f3) | RED | requestAll(false): deferred_frames_total 0 -> 1 (the weak requestAll variant did not discriminate, replaced) |
| 09b1.d3 -> 09b1.d3.patch (+ -fixture) | NOT_OBSERVABLE | nested struct with arrays + fixture (delay after the read), skew 100000 = OIT_SKEW_MAX: 0 of 921600 px differ on the mesh and the forced-overflow vertex route; fixture alone green; F16-S1 spike still fails nested in vertex pipelines (0.81) |
| 09b1.e2 -> 09b1.e2.patch (depth-state repeat) | RED | --validate exit 0 -> 6, `Redundant call to setDepthStencilState` |
| 09b1.e2 literal -> 09b1.e2-cull.patch | NOT_OBSERVABLE | setCullMode(None) repeat: 0 messages, exit 0, 921600 px covered (observation record) |
| 12.c2, 12b.c -> 12.c2.patch | RED | over=1@ovf pass True -> False, capture differs on 921600 px (max 0.719) |
| 13b.d16 -> 13b.d16.patch | RED | switched capture equals oit-planes-4/bg=1 (0 px differ) and differs from the meshlet reference on 921600 px |
| 13b.e3 -> 13b.e3.patch | RED | 13b.e1 validated run exit 0 -> 6, `Buffer binding at index 16 for counters was never set` |
| 13b.e4 -> 13b.e4.patch (+ marker CTRL.13b-e4-pre) | RED | control frame covered_pixels_last 921600 -> 0; pre-13b marker 0 (the image criterion is byte-identical: not observable) |
| 26.d2, 26a1.d -> 26.d2.patch | RED | route-mixed@m1-roi 0-ulp -> ovf1-lit, 62032 px differ |
| 27.e1, 27a1.b -> 27.e1.patch (pre-27-f3 shaders) | RED | RAS-1 mean 0.0838 (gate 0.005), p99 0.973 |
| 27b.f1, 27b1.b -> 27b.f1.patch | RED | RAS-1 mean 0.130, p99 2.83 (RAS-5 offscreen fails too) |
| 28.f1, 28a1.b -> 28.f1.patch | RED | RAS-4 mean 0.525, p95 1.456 |
| 28.h (box 28:141) -> 28.h.patch | RED | RAS-4 hint=0 mean 0.089, p95 0.327 (unpatched 0.0016 / 0.0037) |
| 29.e1, 29a1.b -> 29.e1.patch | RED | RAS-6 mean 0.104, p99 0.974 |
| 29.g5 -> 29.e1.patch | IDENTICAL | 87 captures, final vs pre-29 sampling, 0 ULP (identity run, expect green) |
| 31c.e -> 31c.e.patch | RED | frame 410 count gpu 2000 vs cpu 4096, order/state FAIL |
| 32.c -> 32.c.patch | RED | order/histogram gate fails (exit 0 -> 1) |
| 33b.c2 (box 33b:155) -> 33b.c2.patch | RED | particles-cap@surfaces: capped_triangles 1048577 -> 0, instances 2 -> 0, triangles_last 3145727 -> 4194304 (@count stays green; the box names @count) |
| 34.c -> 34.c.patch (+ 34.c-fixture) | RED | static floor not observable (lowest +1e-4 m); fixture floor 0 / -4e-4 m: lowest -1.7e-4 -> -8.11 m, G3 + G4 fail |
| 45.layout-canary-a/b (box 45:145) -> 45.layout-canary-*.patch | RED | control green (27 cases, 485 assertions); a: static_assert sizeof(GPUParticle) == 48 stops the compile; b: offsetof(GPUDecal, roughness) 88 == 84 |
| 22.15a2.c3 -> step CTRL.15a2-c3 | NOT_OBSERVABLE | pre-15a2 marker clean (exit 0, 0 messages) under API and API+shader validation, lit-shadow@rt green (p99 0.0008), 9 of 921600 px differ; recorded as an observation step (coordinator decision) |
| 28.k2, 29.h1, 29.h2 | written, untimed | commands in CTRL.json row 24 (f16_band, `plan` 5 replicas / 3 arms); the orchestrator times them |

Files outside ownership: none (only `tools/f16_battery/patches/*`, `steps/CTRL.{json,md}`, this report); worktree restored to the tree after every control, `git status` clean; one ENOSPC incident (17 GB of my own captures freed, base rebuilt and sha-verified 9f316d99e0d4, damaged shader files restored with git checkout).
Boxes closed, each with the RED/IDENTICAL row above: 28:141, 33b:155, 45:145, the class-B manual steps 09a.d3 09b1.f3 09b1.e2 12.c2 12b.c 13b.d16 13b.e3 13b.e4 26.d2 26a1.d 27.e1 27a1.b 27b.f1 27b1.b 28.f1 28a1.b 28.h 29.e1 29a1.b 29.g5 31c.e 32.c 33b.c2 34.c (superseded by the CTRL steps), 22.15a2.c3 (observation).
Open and why: 09b1.d3 (09b1.md:543-545): the engine control stays an observation record (strengthened twice, still identical, NOT_OBSERVABLE); owner decision 2026-12-06: ALSO the CPU source pin `tests/test_oit_layout_pin.cpp` (steps CTRL.09b1-d3-pin and CTRL.09b1-d3-pin-canary, branch `closure/a7-ctrl2`; the canary supersedes the manual entry 09b1.d3). Cost A/Bs untimed by design. Conditional fallbacks (10.g2 26.c2 39.h 40.h 42.g 42b.c 43.e2 44a.b2 17.g) not triggered; 15a.h 15a2.f 15b.f 26.j triggered and resolved by F3 `ed4654e8`; 43.c2 ran 2026-12-05; 43.g3 open (G1 freeze).
Commits: adcbdafa (patches, ctrl_step, run_controls, layout_canary, scene args, CTRL.json/md); this report.
