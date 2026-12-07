# OIT5 report (closure attempt 7, branch closure/a7-oit5, base phase/f16 48201b7a)
Commits: 9cc079cd (fix), 715f6f21, a18fd197, 2c94284c; review 1: 66de0176 .. 270ad331 (4); review 2: 01b8b2d9 .. 6e105f32 (7); review 3:
cde94913 .. 2644f994 (9); review 4: 23b9cc22 .. aa7d5349 (6); review 5: f092426f .. bed93478 (8), a522a3af; review 6: ec1c9c9e +
5d8d1d84 (rigs), 95a7bdf4 (2), 6c36a0ae (7), d7192b55 (5), f3f0aee1 + d800725d (1), ae7ea39c (6), 296523a4 (3), 6893a3df (4),
dbee0b30 (fragments), 3bff98d7; refinement 3c45a0d7, d39c1b4e, 48ac9909; review 7: 3ba74d6a (rig), 9e2bcbc4 (rule, items 4, 5),
69537a11 (fragments, item 6), this report.  Binary: sha256 b34078de3a9eb6ecdbf72ccc0fd1146c84c05171ccdb6700ed4a7f5f87a6f093.
Fix: per-frame-slot order ICB rewritten every frame, run alone by the indexed overflow draw; owner choice (C) guard = detection,
bound proven (pairs <= min(B, slots) = commands; a break, only `ocount`, resets every command, reported).  Reviews 3-5: an unacquired
iteration with GPU work requests a whole-mirror upload; unacquired_frames / forced_full_uploads, structure_changes per sync, F9 redo.
Review 6 (every path into stage() audited: it runs only on route none):
1. Route (review 7: one rate-based rule, WholeUploadGate, replaces the oneOffFull classification): forced / realloc always staged;
   any other sync above capacity / 4 (frame-ring bytes + the frame's used bytes) is a candidate whatever its cause, staged (waitIdle
   + loadAll, flagged `threshold`) only if no candidate and no staging load (bench loadScene, forced, realloc) in the previous 60
   syncs, else frame ring (grows once; O7 visible).  At most 1 threshold staging per 60 syncs; small-buffer promotions never touch
   the window; the first promotion after a switch stays in the ring (may grow it after the load frame, D5).  1/4: 3 frames in
   flight.  Item 4: measured margins (100K 31.0 MB = 29.6 MiB, 2.4 MiB under 32 MiB).  Item 5: wholeRoots_ reserved with the slots.
2. loadAll arms takeWholeMirrorPending(); prepareFrame queues SceneStore::wholeUploadRoots() (non-motion roots with children + dirty).
   Also fixes the bench load (loadScene -> loadAll): children of static roots were wrong from frame 0 (pre-existing).
3. RtProxyTransitionCheck redoes with alternating values (cutoff 0.5/0.375, emissive 2/3, reassign target, a new material per
   full-upload), checked after the sync.  4. f9_check *-drop cases (native + apple9) need forced_full >= 1, unacquired_redo >= 1.
5. FrameFullUpload on forced / realloc / threshold frames (own window, ends a switch window); scene.full_upload_frames [{frame,
   reason}] replaces forced_full_frames.  6. A rebuild always sets motionParentsChanged.  7. loadAll writes identity + 7 queue
   headers (~60 MB at 1.9M, per-event CPU vectors) only for new slot buffers, straight into the staging chunks (no vectors).
Evidence (scratchpad oit5/runs/gpu16a, 16b, 17, 19a, 19b -verdicts.txt; captures deleted); A6 = phase a6 binary:
- Review 7 CPU: 4 scenario tests + gate test; failing-first on the old classification: moving spawn per frame 20 stagings (want 1),
  small-buffer promotion hid the spike, switch + promotion staged twice; item 5 without reserve 7 allocations.  1994/1994 tests.
- 1M churn 64, 30 + 60, GPU-SCENE 90/90: dyn 25 / 100 no staging, ring as A6 (400064512; 434585600 -> 869154816), measured
  allocations 0, full_upload_frames [].  Moving spawn per update (--scene-burst-motion) + dyn 100: no staging, structure 60,
  allocations 0, []; the before binary flagged all 60 measured frames threshold (126.9 MB loadAll each).
- (a) burst 200000 in the slack (before: 100973320 B through the ring), now on update 70 -> [[70, threshold]]; (b) bursts of
  12000 (before: 389040288 B, 2 'Upload overflow', ring -> 899930688) on updates 70 / 140 -> [[70, realloc], [140, threshold]];
  both 0 overflow buffers, ring 134217728, only the start-up Upload allocations, GPU-SCENE 80/80, 150/150 PASS.
- Item 2, 20K static hierarchy: load before 16/16 FAIL (matrices WRONG 2000) -> PASS; material realloc before FAIL 9-15 -> PASS
  [[9, realloc]]; control OIT5.x 16/16 + 7/16 FAIL.  f9 transitions 16/16 PASS; noscatter control OIT5.w: mask / emissive /
  reassign drop FAIL, full-upload PASS (whole copy).  Steps h-y as written (r, s, t, y, h, p, q rerun on b34078de), m/w/x red
  MET; brute force, ocount control; identity vs a1 133 + 2 (known oit-quads pair, rerun on b34078de); merge check 0 problems.
Timing item (owner window, base vs final, CPU / GPU p50): for B in phase-f16/build/f16-final-a6/root/build/f16-reference/phosphor
build/release/phosphor; do $B --scene procedural --bench 8 --instances 1000000 --churn 64 --dynamic-cpu 100 --render-path visibility
--geometry-path mesh --transparency on --fixed-timestep --no-ui --no-vsync --offscreen --pipeline-sync --frames 300 --warmup 60
--report R.json; jq '[.cpu_ms.p50, .gpu_ms.p50]' R.json; done.  Outside OIT5: scene_store.* (R7), PAR5 files, CTRL patches.
