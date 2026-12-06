# OIT5 report (closure attempt 7, branch closure/a7-oit5, base phase/f16 48201b7a)
Commits: 9cc079cd (fix), 715f6f21, a18fd197, 2c94284c; review 1: 66de0176, 9e66e0c5, bdae24f5, 270ad331; review 2: 01b8b2d9, 41b9ab6f,
e2451d0a, 808c59a4, 2d7f2327, eafb6eab, 6e105f32; review 3: cde94913 + 6d73b5da + bc1dada7 (1), 4910710d (2), 90a2e757 (3), a216d57c (4),
859c0f9d (5), e74ee3ff (fragments OIT5.h-m + control patch), then this report.  Binary of every review-3 run: sha256 a19e8ddd.
Fix: the overflow draw ran the F5 ICB in (class, bucket, slot) order (phase p99 0.0766 FAIL); a per-frame-slot order ICB is rewritten
every frame (command i = ordered pair i if admitted, else reset) and executed alone by the indexed overflow draw (no F5 fallback).
Owner choice (C) **guard = detection, bound proven**: pairs <= B = SceneStore::transparentCandidateInstances (applied flags, current
routing) and <= slots, so commands = min(B, slots) >= pairs on every frame (doctest, exhaustive over list bits).  If it ever broke
(only `--debug-meshlets-corrupt ocount`): every command reset, report `transparency.order_shortfall_frames` + first frame, a WARN,
`--debug-meshlets` / `--debug-gpu-scene` fail, f16_check rejects a nonzero count.  The order ICBs grow only in
requestTransparentKernels (load, or the frame's listed activation; prepareFrame throws otherwise); verifyAgainstEcs recounts B.
Review 3, item 1 (unacquired frame): chose a forced whole upload, not accumulating the lost records -- `SceneStore::requestFullUpload()`
in the engine's unacquired branch; the next sync sets fullAll_ (the existing, tested F5 full path every consumer already handles),
one-off (consumed by that sync, `stats().forcedFull`), counted like an F5 full upload (a measured structure change + its upload
bytes; motion parents re-sent).  Side syncs: the particle step of the unsubmitted sync is undone (`dropUnsubmittedSync`, the pool lives
only on the GPU, so it cannot be re-uploaded; EmitterTable::rewindStep restores emit time / counts); emitter table, decals and lights
are rebuilt and uploaded whole every sync (stateless).  `--debug-drop-drawable N` (debug only), bench 8 `--scene-blend N`.
Item 2: setTransmissionRouting recounts B and every routed count (27b/28/24 controls updated).  Item 3: the Vertex read is declared
with the pass (indexedDraw on every Transparency pass); only S7's ICB needs it; barriers unchanged.  Item 4: the shortfall key is
required whenever overflow_frames > 0 and a report without `transparency` fails; rep-overflow asserts overflow > 0, shortfall 0.
Item 5: a run-time order-ICB growth (also spawns of an active blended material) adds sceneSamples_.structureChanges (source test).
"The growth is listed" rests on the prepareFrame throw plus the source tests: there is no device negative control of it.
Evidence, review 3 (scratchpad oit5/runs/gpu8-verdicts.txt, gpu9/10 logs; captures deleted):
- bench 8, 20000 inst, churn 64, 16 blended materials, drop every 5th: GPU-SCENE 32/32 PASS, 6 drops + 6 whole uploads (6.2 MB),
  structure_changes 6 (0 without drops); forced overflow: 32/32 PASS, overflow 32, shortfall 0; both under API + shader validation:
  validation [] (f16_collect).  O7 (30 + 60, 18 drops): gpu_allocations 0, also forced overflow.  grow rig with drops 60/60 PASS
  (plain + overflow); particles-pool with drops: PARTICLES 12 checks, 0 failures.  Fragment steps h-l and e pass as written.
- Control OIT5.m (patch removes the request): frame 4 instances WRONG (72), matrices WRONG (288), counters WRONG; 28/32 FAIL, exit 1.
- Re-verify: ocount (plain, validated) 8/8 `order icb ... shortfall 63`, report 8 / frame 0; gs-ocount 8/8 counter error; brute-force
  verify oit 8/8, grow 60/60, route-glass/mixed/toggle x auto/raster 16/16; identity vs a1: 133 identical, 2 differ by design
  (oit-quads@overflow == a1 oit-quads, @generated == a1 @unsorted), 148/148 reports shortfall 0; only particles-pool@counts red
  (resim CLI not built); `oit-planes-4@lists` GREEN; O7 (30 + 30) 0.  CPU: phosphor_tests 1960/1960, ctest 171 + 10 resim CLI not run.
Earlier (2ce991ae): order-grow rig gate met (43 allocations == listed lines, ICB 64 -> 145, bound 97), control no-spawn FAILS.
Table (normal frames, commands alloc/exec, Scene MiB; phase / 66de0176 / bdae24f5 / fix): oit-quads 0, 2100/1400, 96/64, 96/64 --
  1.37 / 5.58 / 1.62 / 1.60; n=3000 4.48 / 19.67 / 13.58 / 13.48; tiny-quad 0.87 / 2.93 / 1.02 / 1.01; Irid. 77.39 / 143.58 / 77.95 / 77.53.
Outside OIT5 ownership: scene_store.* (R7), emitter_table / particle_step_control / particle_passes (PAR5), tests of 22c / 24 / 27b /
28, tools/f16_battery/patches (CTRL).  Fragments validated with closure/a7-bat4's f16_closure_merge.py in a scratch copy: 0 problems.
Cost command (rep-overflow, 64 forced-overflow frames, GPU p50/p95), for each binary B (phase a6 / bdae24f5 / this):
  python3 -I tools/f16_costs.py run --only rep-overflow --binary B --binary-sha256 $(shasum -a 256 B | cut -c1-64) --out build/oit5-ovf-<n>
