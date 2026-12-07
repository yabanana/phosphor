# OIT5 report (closure attempt 7, branch closure/a7-oit5, base phase/f16 48201b7a)
Commits: 9cc079cd (fix), 715f6f21, a18fd197, 2c94284c; review 1: 66de0176, 9e66e0c5, bdae24f5, 270ad331; review 2: 01b8b2d9, 41b9ab6f,
e2451d0a, 808c59a4, 2d7f2327, eafb6eab, 6e105f32; review 3: cde94913, 6d73b5da, bc1dada7, 4910710d, 90a2e757, a216d57c, 859c0f9d,
e74ee3ff, 2644f994; review 4: 23b9cc22 (1), 08f0c2e2 (2), 65e32fd3 (3), 1fc87c3a (4), 8c77e551 (fragments n, o + control patch), then
this report.  Binary of every review-4 run: sha256 af7db6e5, left in build/release (review 3: a19e8ddd).
Fix: the overflow draw ran the F5 ICB in (class, bucket, slot) order (phase p99 0.0766 FAIL); a per-frame-slot order ICB is rewritten
every frame (command i = ordered pair i if admitted, else reset) and executed alone by the indexed overflow draw (no F5 fallback).
Owner choice (C) **guard = detection, bound proven**: pairs <= B = SceneStore::transparentCandidateInstances and <= slots, so commands
= min(B, slots) >= pairs every frame (doctest, exhaustive).  A break (only `--debug-meshlets-corrupt ocount`) resets every command and
is reported (`transparency.order_shortfall_frames`, WARN, self-checks and f16_check fail).  Order ICBs grow only in
requestTransparentKernels (prepareFrame throws otherwise; no device negative control of "the growth is listed").  Review 3: item 1
`SceneStore::requestFullUpload()` in the unacquired branch (next sync = the tested F5 full path, one-off, a structure change + bytes;
the unsubmitted particle step undone, emitter table / decals / lights stateless); items 2-5 routing recount, Vertex read declared,
shortfall key required with overflow, run-time ICB growth counted.
Review 4 item 1 (O7 at scale): the forced full goes through the staging path, not the frame ring: stageFrame waits idle (in-flight
frames read the buffers, as on reallocation) and GpuSceneBuffers::loadAll copies each buffer in staging-ring-sized chunks
(stagingAllocate / flushUploads); Scene update gets no scatter that frame.  Chosen over a mirror-sized frame ring: that ring is per
frame in flight (~3 x 310 MB resident at 1M for a one-off event); the 256 MiB staging ring exists and is reused per chunk.
Item 2: request only if `stats().hasGpuWork()` (records, any full flag, structure, motionParentsChanged, dirtyRoots); a lost forced
full renews itself.  The RT proxy rescan runs on `instancesOrMaterialsChanged` (own changes == old trigger on unforced syncs, doctest),
so hidden static iterations skip the O(N) scan.  Item 3: `scene.unacquired_frames` / `forced_full_uploads` in the key-table test.
Item 4: RtProxyTransitionCheck takes the full-upload expectation on a forced full (test, failing first; a Mask growth still fails).
Item 5 (by design): particles drop the lost iteration's dt -- an emission gap while hidden, consistent with the CPU twin, no pool jump.
Evidence, review 4 (scratchpad oit5/runs/gpu12-verdicts.txt; captures deleted):
- bench 8 1M inst, churn 64, 30 + 60, drops before frames 39 / 79: before (item-2 build 25144530) gpu_allocations 4 and "UploadRing
  'Frame uploads': growing 134217728 -> 404050624"; after 0, "frame ring 134217728 bytes (0 overflow buffers), staging ring 268435456
  bytes (0 overflow buffers)", unacquired 2, forced 2, whole mirror 309923628 B; no drops 0 / 0 / 0.  1M + --debug-gpu-scene + a drop
  every 5th: 24/24 PASS, 4 whole uploads.  Static oit-quads and lit-shadow-half (RT shadows), drop every 5th: frame 20 byte-identical
  to no drops (two no-drop runs identical too), structure_changes 0, forced 0, unacquired 4.
- Steps h, i, j, k, l, n (1M O7), o (static), e pass as written; control OIT5.m (regenerated patch 077c1ded, binary 13b539cf): frame 4
  instances WRONG (72), counters WRONG, 28/32 FAIL, exit 1.  ocount 8/8 detection FAIL; brute-force verify oit 8/8, grow 60/60 (also
  with drops), route x auto/raster 16/16; particles with drops all PASS; identity vs a1: 133 identical, 2 differ by design
  (oit-quads@overflow == a1 oit-quads, @generated == a1 @unsorted), 148/148 shortfall 0, only particles-pool@counts red (resim CLI not
  built), lists GREEN.  CPU: phosphor_tests 1967/1967.  Review 3: 20K drop rig 32/32 plain / overflow / validated (validation []).
Note: a same-source rebuild gave 2f766586 (only UUID, signature, 10 stub bytes picking one of two _objc_msgSend GOT slots differ).
Table (normal frames, commands alloc/exec, Scene MiB; phase / 66de0176 / bdae24f5 / fix): oit-quads 0, 2100/1400, 96/64, 96/64 --
  1.37 / 5.58 / 1.62 / 1.60; n=3000 4.48 / 19.67 / 13.58 / 13.48; tiny-quad 0.87 / 2.93 / 1.02 / 1.01; Irid. 77.39/143.58/77.95/77.53.
Outside OIT5 ownership: scene_store.* (R7), emitter_table / particle_step_control / particle_passes (PAR5), tests 22c/24/27b/28,
tools/f16_battery/patches (CTRL).  Fragments: f16_closure_merge.py (closure/a7-bat4) in a scratch copy: 0 problems.  Cost (GPU p50/p95):
python3 -I tools/f16_costs.py run --only rep-overflow --binary B --binary-sha256 <sha of B> --out D, for B = phase a6 / bdae24f5 / this.
