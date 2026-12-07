# OIT5 report (closure attempt 7, branch closure/a7-oit5, base phase/f16 48201b7a)
Commits: 9cc079cd (fix), 715f6f21, a18fd197, 2c94284c; review 1: 66de0176 .. 270ad331 (4); review 2: 01b8b2d9 .. 6e105f32 (7); review 3:
cde94913 .. 2644f994 (9); review 4: 23b9cc22 .. aa7d5349 (6); review 5: f092426f .. bed93478 (8), a522a3af; review 6: ec1c9c9e +
5d8d1d84 (rigs), 95a7bdf4 (2), 6c36a0ae (7), d7192b55 (5), f3f0aee1 + d800725d (1), ae7ea39c (6), 296523a4 (3), 6893a3df (4),
dbee0b30 (fragments r..x, patches), this report.  Binary of every review-6 run: sha256 72c4461e (build/release, HEAD source).
Fix: per-frame-slot order ICB rewritten every frame, executed alone by the indexed overflow draw; owner choice (C) guard = detection,
bound proven (pairs <= min(B, slots) = commands; a break, only `ocount`, resets every command and is reported).  Reviews 3-5: an
unacquired iteration with GPU work requests a whole-mirror upload (loadAll through the staging ring, as every reallocation); reported
unacquired_frames / forced_full_uploads; structure_changes per sync; the F9 transition check defers / redoes around forced fulls.
Review 6 (all paths into stage() audited: it runs only when the route is none, so every full copy is under the threshold):
1. stageFrame route = wholeUploadReason(forced, realloc, uploadBytes, ring frame bytes, capacity); above capacity / 4 the sync takes
   waitIdle + loadAll and is flagged (reason threshold).  Why 1/4: 3 frames in flight and the ring sizes itself for 4 frames' bytes;
   three frames under a quarter leave a quarter for the rest of each frame.  uploadBytes = exactly the bytes stage() puts in the ring
   (doctest, churn seeds 1/7/23 with drops).  Paths: exact slotEnd growth in the GPU 1.5x slack, > 1/8 dirty, rebuild, mat/ext growth.
   Cost: at 1M, --dynamic-cpu 25 now blocks (waitIdle) on 12 of 16 frames instead of growing the ring after an overflow.
2. loadAll arms takeWholeMirrorPending(); prepareFrame then queues SceneStore::wholeUploadRoots() (non-motion roots with children +
   dirty).  Also fixes the bench load (loadScene -> loadAll): children of static roots were wrong from frame 0 (pre-existing).
3. RtProxyTransitionCheck redoes with alternating values (cutoff 0.5 / 0.375, emissive 2 / 3, reassign target, a new material per
   full-upload); expected values checked after the sync.  4. f9_check *-drop cases (native + apple9) need forced_full >= 1 and
   unacquired_redo >= 1 (self-test 48 fixtures; fixture 36 fails without the rule).
5. FrameFullUpload on forced / realloc / threshold frames: opens its own window, ends a switch window (doctest fails on the old
   semantics); report scene.full_upload_frames [{frame, reason}] replaces forced_full_frames (forced_full_uploads kept).
6. A rebuild always sets motionParentsChanged (test fails before).  7. Perf: loadAll wrote the identity list + 7 queue headers (~60 MB
   at 1.9M) through per-event CPU vectors; now only for new slot buffers, generated straight into the staging chunks (no vectors).
Evidence (scratchpad oit5/runs/gpu16a-verdicts.txt, gpu16b-verdicts.txt; captures deleted); before = a522a3af build:
- 1M (a) burst 200000 inside the slack: before 100973320 B through the frame ring; after [[9, threshold]].  (b) bursts of 12000 on
  updates 5 / 15: before frame 15 staged 389040288 B -> 2 'Upload overflow' + ring 134217728 -> 899930688; after [[5, realloc],
  [15, threshold]].  (c) --dynamic-cpu 25: before ring grown to 400060736 (1 overflow); after 12 threshold frames.  After, all three:
  0 overflow buffers, ring 134217728, only the 2 start-up Upload allocations, GPU-SCENE 16/16, 20/20, 16/16 PASS (before PASS too).
- Item 2, 20K static hierarchy: load path before 16/16 FAIL (matrices WRONG 2000) -> PASS; material realloc on update 9 before FAIL
  frames 9-15 -> PASS, [[9, realloc]].  Control OIT5.x (patch on HEAD): 16/16 and 7/16 FAIL, red MET.
- f9 proxy transitions 16/16 PASS (plain + drop, native + apple9); noscatter control: mask / emissive / reassign drop FAIL (GPU
  differs from the same-frame CPU snapshot, forced_full 1 unacquired_redo 1), full-upload PASS (whole copy); OIT5.w red MET.
- Steps h-l, n-v as written (n [[9, forced], [49, forced]]; p [[9, forced+realloc], [49, forced]] / [[9, realloc]]); m, w, x red
  MET; brute force oit, grow (+drops), route x6 PASS; ocount detection FAIL as required; identity vs a1 133 + 2 (as review 5, states
  unchanged), lists GREEN; phosphor_tests 1988/1988; f9 self-test 48; f16_closure_merge (closure/a7-bat4 copy): 0 problems.
Outside OIT5 ownership: scene_store.* (R7), particle files (PAR5), tests 22c/24/27b/28, tools/f16_battery/patches (CTRL).
