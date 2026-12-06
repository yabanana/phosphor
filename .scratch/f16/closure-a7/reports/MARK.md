# MARK report (F16 closure attempt 7, branch closure/a7-mark: markers, red-first and earlier-capture steps, stem a7m)

Commits on closure/a7-mark (`git log phase/f16..closure/a7-mark`): markers + steps, then the device results, the rig markers, the R13 exception and this
report, then 16c2 on the marker pair (at-16-f3).  Marker branches `f16-battery/*` are local and NOT pushed.  Files: `tools/f16_battery/markers.json`, `.scratch/f16/closure-a7/steps/MARK.json`
(45 steps, check-manifest 0 problems), `MARK.md`, `MARK-r13-pixels.txt`, `MARK-ras-budget-pane-scene-args.txt`.  Nothing outside ownership.
1. Markers (marker=commit/phosphor sha256, binary.sha256 in `build/mark/bin/<name>`): D4 F3 hand-ports pre-16-f3=18ffab7a/6a745c0a, at-16-f3=9f5938c1/da7f83d7,
   pre-17-f3=e6aa04af/39a2bde7, pre-19-f3=78aeb606/8ea94173, pre-26-f3=915d735c/3760a443, pre-26c-f3=835475ba/dbadb064, pre-27-f3=647ff875/49eade69,
   pre-27b-f3=683f04f9/49c00fc8, pre-27c-f3=5ca80193/0a031bd6, pre-29-f3=c67b0921/60568865; controls ctl-27-f3=ffc25ebf/49c00fc8 (= pre-27b-f3's host,
   different metallib: 27's delta is shader-only); rig ports at-27b1-f3-rig=181234fe/e6e3ca3b, ctl-27b-f3-rig=1bd3947f/2bbae5a5,
   pre-28-f3-rig=2bc10868/431d72e7, ctl-29-f3-rig=c9ac3daf/a09b3a2a; plain pre-10=779ae062/45494237, at-10=77b6eb99/5a4a2fce, pre-11=9290a7be/f41c9e37,
   pre-33b=9bc6ba4d/23285abf, pre-35a=0dcadc5c/a7dde679 (+ at-35a d2832b13/360f43fa, diagnostic); pre-f15-cache=260fcbec/f0db48fe; STEPS' at-13b=
   599bcffd/fc7ce6b9 and pre-09b-fix=67d649d4/82a34984 (delta = ee95ed08 + 948abeb1 exactly, 80 lines); reused a6 pre-13b 7a165041/369c6a1d.
   Superseded entries at-27b1-f3, ctl-27b-f3, pre-28-f3, ctl-29-f3 were removed from markers.json; their branches stay (CTRL regenerates from pre-28-f3).
2. Builds: `cp -cR` clones cannot build incrementally (CMake/Ninja trees embed absolute paths), so sequential checkouts in two build worktrees with
   APFS-clone snapshots (phosphor + metallibs).  The disk filled at about 17:51 (ENOSPC): 5 builds failed and the port checkout was left half-done (37
   files deleted, restored with checkout -f).  Every snapshot was checked (recorded sha256, codesign --strict, MTLB header size, archive Mach-O
   segment ends): none truncated; the 5 were rebuilt from the same branches.  Unused 506 MB archives were deleted (kept: at-13b, pre-26-f3,
   pre-26c-f3, pre-f15-cache), and every build tree was deleted after its snapshot.  Earlier, builds were starved by heavy_lock's weight-2 priority
   (from 13:54 UTC) until the orchestrator moved GPU runs to gpu_lock.
3. Device: session 1 (30 runs, gpu_lock): 24 as expected; session 2 (7 runs): 7 / 7.  CPU compares against {CHECK} = attempt 6's row-18 folder
   (a6 final binary 6861463b), the folder the a7 steps will replace with attempt 7's captures.
   D4 identity: 16c1 / 16at GREEN (re-captured for 16c2: same hashes); 17d1 GREEN, 17d2-d4 cmp PASS; 19c3 GREEN, 199/199; 19c4 GREEN
   (overflow), 83/83; 26i2 GREEN; 27g3 174/174; 27bh3 235/235; 27cg1 89/89; 27ch1 145/145; 28i3 296/296; 29g3 100/100 pfm identical.
   26cc3 + 26cc4: covered_pixels_last 21285 (final) < 23317.
   Red first: 25bred EXPECTED_RED_CONFIRMED (pre-26-f3's own runner, 5 controls fail); 27red RED + cause jq; 27abs ras-absorption passes on the
   pre-27 engine (exit 0, recorded); 27bred: RAS-1 mean 0.129933 / RAS-5 p99 2.733, controls no-foreground-test / edge-clamp NOT failing (engine =
   pre-27b model), runner exit 3; 29red: RAS-6 mean 0.104309, single-ior NOT failing, exit 3; 33ared EXPECTED_RED_CONFIRMED; 44bcache:
   cache@csm within 5 %, cachebefore@csm gate_pass false.  CTRL.27b-f1 / CTRL.29-e1 (final-tree patches) measured identical means and p99.
   Earlier capture: 10cmp 205/205, 11cmp 143/143 (pre-10 / at-10 / pre-11 / pre-13b runs RED by design: oit-occluded's /bg=1 need is unselected,
   oit-quads fails before 11), 35acmp 40/40, 29ctl GREEN + 586/586.  STEPS smoke: at-13b report run exit 0, a7s.09a-temporal RED as designed.
4. Rig finding: the first 27cg1 / 28i3 / 29ctl / 27bred runs differed only on ras-foreground keys; the battery attempt-4 testbench fix 69d23b36
   (slab 1.6 -> 2.0) postdates those markers (precondition: silhouette 340 not below 1 % of 33286).  The -rig markers fix it (patch-id equal, decision 1).
5. 16 R13 (a7m.16c2, decisions 4 + follow-up): judged on the two fixed markers, pre-16-f3 (a7m.16c1) vs at-16-f3 (a7m.16at), not on row 18:
   34 px, one channel each, all exactly 1 fp16 ULP (max abs 2^-9, rel 9.6e-4); at-16-f3 also equals a6's row 18.  The LOCAL never-committed
   at-16-f3 variant with compile-time gi = false (diff sha256 4d02d025, snapshot v16-r13 dab0732d) renders the pre-16-f3 capture byte for byte
   (ddea69b1), same 34-pixel set: codegen around the runtime select, F3-independent.  Pinned: pre16 ddea69b1, at16 5c7ba98c, 34 / 34 / 2^-9 /
   34 one-ULP, pixel-list sha256 25141412; negative controls at16 vs at16, swapped arms and an altered pin fail it.
6. Open: 29cost0 / 29cost1 (box 29:99) are TIMING, written only (orchestrator, quiet machine).  44b:41's doctest-before half is not re-run (its
   annotation names only cachebefore@csm as open).
