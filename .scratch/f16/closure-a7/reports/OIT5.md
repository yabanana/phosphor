# OIT5 report (closure attempt 7, branch closure/a7-oit5, base phase/f16 48201b7a)
Commits: 9cc079cd (fix), 715f6f21, a18fd197, 2c94284c; review 1: 66de0176, 9e66e0c5, bdae24f5, 270ad331; review 2: 01b8b2d9, 41b9ab6f,
e2451d0a, 808c59a4, 2d7f2327, eafb6eab, 6e105f32; review 3: cde94913 .. 2644f994 (9); review 4: 23b9cc22, 08f0c2e2, 65e32fd3, 1fc87c3a,
8c77e551, aa7d5349; review 5: f092426f (rig --scene-burst), 3c19af5e (1), 9ef94494 (2), 92d67abd + 1f73aa67 (3), 019f4429 (4),
d4d9b70a (5), bed93478 (fragments p, q + patch 8341f775), this report.  Binary of every review-5 run: sha256 d3804653, in build/release.
Fix: the overflow draw ran the F5 ICB in (class, bucket, slot) order (phase p99 0.0766 FAIL); a per-frame-slot order ICB is rewritten
every frame (command i = ordered pair i if admitted, else reset) and executed alone by the indexed overflow draw.  Owner choice (C)
**guard = detection, bound proven**: pairs <= min(B, slots) = commands every frame (doctest, exhaustive); a break (only `ocount`)
resets every command and is reported (`transparency.order_shortfall_frames`, WARN, self-checks, f16_check).  ICBs grow only in
requestTransparentKernels.  Review 3: SceneStore::requestFullUpload() in the unacquired branch (lost deltas -> next sync uploads the
whole mirror; the unsubmitted particle step undone); routing recount, Vertex read, shortfall key, counted run-time ICB growth.
Review 4: the forced full goes through loadAll (waitIdle, staging-ring-sized chunks, no scatter), not the frame ring; request only if
the lost sync had GPU work; unacquired_frames / forced_full_uploads reported (gpu12: 1M drops 4 -> 0 allocations, static drops identical).
Review 5: 1. stageFrame returns after loadAll when `reallocated || st.forcedFull` (a reallocation never stages the frame ring).
2. FrameFlags::FrameForcedFull on the forced frame, excluded from hitch statistics like FrameBenchSwitch (window trigger + the
   following window, doctest); report scene.forced_full_frames = trace indices (reserved, no allocation).  The copy runs in the
   staging ring's own command buffer (flushUploads, CPU waits): its GPU time is outside the frame's GPU timing.
3. SceneSyncStats::ownStructure = structure_ || the sync's own full (never the forced override); structure_changes counts it on
   acquired frames and for the lost sync in the unacquired branch (test: counts independent of drops, seeds 1-3, every 7th dropped).
4. RtProxyTransitionCheck::beforeSync takes the store: with SceneStore::fullUploadRequested() pending it defers the edit (or its undo)
   to a delta sync; noteUnacquired() undoes a promotion whose iteration had no drawable and redoes it on delta syncs; a forced full on
   the check frame fails naming the frame; the line prints `forced_full N unacquired_redo M`; f9_check parses them and names forced
   fulls in its failures (self-test 41 fixtures).  5. resetState clears fullRequested_ (test fails first without it: 2/11).
Evidence, review 5 (scratchpad oit5/runs/gpu15-verdicts.txt; captures deleted):
- 1M bench 8, churn 64, 30 + 60, burst 300000 on update 39: before (rig build 8ae426d5) (i) drop and (ii) plain both gpu_allocations
  46 = 42 capacity-growth buffers + 3 'Upload overflow' (300 MB) + the 'Frame uploads' ring grown 134217728 -> 1206038208 ("3 overflow
  buffers" at exit); (i) structure_changes 2.  After: 42 in both, one labelled list (Scene / Meshlet buffers per frame set, 4
  placement heaps, previous poses), rings 134217728 / 268435456 with 0 overflow buffers, structure_changes 1 in both, (i) unacquired 2,
  forced 2, forced_full_frames [9, 49], log order burst < DROP 39 < reallocation.  --debug-gpu-scene at 1M with the burst: 16/16 both.
- Steps p, q, n (1M O7: forced_full_frames [9, 49], structure 0), h, i, j, k (20K drop rig, plain / overflow / validated), l, o, e
  (ocount) PASS as written; control OIT5.m on the patched build: red MET (frame 4 instances WRONG (72), 28/32 FAIL, exit 1).
- f9 proxy transitions native + apple9 (8): PASS, `forced_full 0 unacquired_redo 0`; with --debug-drop-drawable 9 (the edit's
  iteration unacquired) all 4 modes `forced_full 1 unacquired_redo 1 | PASS`, judge PASS, 0 disagreements, RT checks 24/24.
- Brute-force verify oit 8/8, grow 60/60 (also with drops), route x auto/raster 16/16; ocount 8/8 detection FAIL.  Identity vs a1:
  133 identical, 2 differ by design (oit-quads@overflow == a1 oit-quads, @generated == a1 @unsorted), 148/148 shortfall 0, only
  particles-pool@counts red (resim CLI not built), lists GREEN.  CPU: phosphor_tests 1976/1976.
Note: same-source rebuilds differ only in UUID, signature and stub GOT-slot bytes (a934c2f7 vs d3804653, checked with cmp/dyld_info).
Outside OIT5 ownership: scene_store.* (R7), emitter_table / particle_step_control / particle_passes (PAR5), tests 22c/24/27b/28,
tools/f16_battery/patches (CTRL).  Fragments: f16_closure_merge.py (closure/a7-bat4) in a scratch copy: 0 problems.  Cost (GPU p50/p95):
python3 -I tools/f16_costs.py run --only rep-overflow --binary B --binary-sha256 <sha of B> --out D, for B = phase a6 / bdae24f5 / this.
