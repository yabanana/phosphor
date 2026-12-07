# OIT5 report (closure attempt 7, branch closure/a7-oit5, base phase/f16 48201b7a)
Commits: 9cc079cd (fix), 715f6f21, a18fd197, 2c94284c; review 1: 66de0176 .. 270ad331 (4); review 2: 01b8b2d9 .. 6e105f32 (7); review 3:
cde94913 .. 2644f994 (9); review 4: 23b9cc22 .. aa7d5349 (6); review 5: f092426f .. bed93478 (8), a522a3af; review 6: ec1c9c9e +
5d8d1d84 (rigs), 95a7bdf4 (2), 6c36a0ae (7), d7192b55 (5), f3f0aee1 + d800725d (1), ae7ea39c (6), 296523a4 (3), 6893a3df (4),
dbee0b30 (fragments), 3bff98d7; refinement 3c45a0d7 (steady promotion), d39c1b4e (OIT5.t), this report.  Binary: sha256 2262d6ef.
Fix: per-frame-slot order ICB rewritten every frame, executed alone by the indexed overflow draw; owner choice (C) guard = detection,
bound proven (pairs <= min(B, slots) = commands; a break, only `ocount`, resets every command and is reported).  Reviews 3-5: an
unacquired iteration with GPU work requests a whole-mirror upload (loadAll through the staging ring, as every reallocation); reported
unacquired_frames / forced_full_uploads; structure_changes per sync; the F9 transition check defers / redoes around forced fulls.
Review 6 (every path into stage() audited: it runs only on route none):
1. Route = wholeUploadReason(forced, realloc, oneOffFull, uploadBytes, ring frame bytes, capacity): forced / realloc always; a sync
   with a ONE-OFF whole copy (structure change / relocation, slotEnd growth in the GPU 1.5x slack, mat/ext capacity, rebuild, or the
   first >1/8-dirty promotion after 60 syncs without one) above capacity / 4 takes waitIdle + loadAll, flagged `threshold`.  1/4: 3
   frames in flight, the ring sizes itself for 4 frames' bytes.  Refinement (coordinator): steady promotion (another one within 60
   syncs: --dynamic-cpu 25 = 3 syncs in 4, 100 = every sync, 113 MiB) stays in the frame ring, which grows once in the warm-up; a
   spike recurring within 60 syncs that overflows in measured frames is an O7 allocation (visible).  uploadBytes = the ring bytes.
2. loadAll arms takeWholeMirrorPending(); prepareFrame queues SceneStore::wholeUploadRoots() (non-motion roots with children + dirty).
   Also fixes the bench load (loadScene -> loadAll): children of static roots were wrong from frame 0 (pre-existing).
3. RtProxyTransitionCheck redoes with alternating values (cutoff 0.5/0.375, emissive 2/3, reassign target, a new material per
   full-upload), checked after the sync.  4. f9_check *-drop cases (native + apple9) need forced_full >= 1, unacquired_redo >= 1.
5. FrameFullUpload on forced / realloc / threshold frames (own window, ends a switch window); scene.full_upload_frames [{frame,
   reason}] replaces forced_full_frames.  6. A rebuild always sets motionParentsChanged.  7. loadAll writes identity + 7 queue
   headers (~60 MB at 1.9M, per-event CPU vectors) only for new slot buffers, straight into the staging chunks (no vectors).
Evidence (scratchpad oit5/runs/gpu16a, gpu16b, gpu17 -verdicts.txt; captures deleted); before = a522a3af, A6 = phase a6 binary:
- Steady, 1M churn 64, 30 + 60: --dynamic-cpu 25 / 100 on A6 and new: the same 'Frame uploads' re-allocations in the warm-up
  (400064512; 434585600 then 869154816), measured gpu_allocations 0, new full_upload_frames [], one staged promotion (warm-up frame
  0), --debug-gpu-scene 90/90 PASS.  Before the refinement 25 took waitIdle on 12 of 16 frames.
- One-off, 1M: (a) burst 200000 in the slack: before 100973320 B through the ring -> [[9, threshold]]; (b) bursts of 12000 on
  updates 5 / 15: before frame 15 staged 389040288 B, 2 'Upload overflow', ring -> 899930688 -> [[5, realloc], [15, threshold]];
  both 0 overflow buffers, ring 134217728, only the start-up Upload allocations, GPU-SCENE 16/16, 20/20 PASS (rerun after 3c45a0d7).
- Item 2, 20K static hierarchy: load before 16/16 FAIL (matrices WRONG 2000) -> PASS; material realloc before FAIL 9-15 -> PASS
  [[9, realloc]]; control OIT5.x 16/16 + 7/16 FAIL.  f9 transitions 16/16 PASS; noscatter control OIT5.w: mask / emissive /
  reassign drop FAIL, full-upload PASS (whole copy).  Steps h-x as written (h, r, s, t rerun on 2262d6ef), m/w/x red MET; brute
  force, ocount control, identity vs a1 133 + 2 (before the refinement); phosphor_tests 1989/1989; merge check 0 problems.
Timing item (owner window, base vs final, CPU / GPU p50): for B in phase-f16/build/f16-final-a6/root/build/f16-reference/phosphor
build/release/phosphor; do $B --scene procedural --bench 8 --instances 1000000 --churn 64 --dynamic-cpu 100 --render-path visibility
--geometry-path mesh --transparency on --fixed-timestep --no-ui --no-vsync --offscreen --pipeline-sync --frames 300 --warmup 60
--report R.json; jq '[.cpu_ms.p50, .gpu_ms.p50]' R.json; done.  Outside OIT5: scene_store.* (R7), PAR5 files, CTRL patches.
