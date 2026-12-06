# OIT5 report (closure attempt 7, branch closure/a7-oit5, base phase/f16 48201b7a)

Commits: 9cc079cd (engine, tests, keys), 715f6f21 (fragments, report), a18fd197 (retired declarations), then this update.
Phase binary: attempt 6 (a2eb6287, sha 6861463b).  Mine: metallib 41c59f85; host 0ce06498 for the final images (a18fd197: support text only).
Root cause (task 1): on an overflow frame the joint gate empties the meshlet lists and the Transparency pass's indexed draw ran
`SceneRenderer::encodeIcb` (src/platform/metal/scene_renderer.cpp:657-682): the F5 ICB in (class, bucket, slot) order, never the sorted
order.  Phase evidence: `oit-quads@overflow` p99 0.0766 FAIL and its engine.pfm is byte-identical to `oit-quads@unsorted@overflow`.
Fix (task 2): `transparent_order_write` (shaders/meshlet_transparent_order.metal:220-234) rewrites one command per slot of a per-frame-slot
order ICB every frame (overflow frame: pair i's instance if admitted, else reset; rule `transparentOrderCommandDraws`,
src/renderer/transparent_order_math.h:121); the indexed overflow draw executes [0, slotCount) with the identity visible list
(mesh_renderer_transparent.cpp:372, transparency_passes.cpp:296-299); S7's every-frame ICB unchanged; ICBs allocated with the lists, RT
support with the sun ray.  13b's R9 control `oit-quads@generated` now adds `--debug-transparency-corrupt unsorted`.
Evidence (f16_check --no-pipeline-archive; folders under scratchpad/oit5/runs: E = build 1, F/FV = final, B/EB2 = phase):
- Failing-first OIT-5 (task 3): phase `oit-quads@overflow` p99 0.0766 FAIL; mine p99 0.000787 (max 0.00107) PASS, engine.pfm == the meshlet
  `oit-quads` capture (mine and phase a1, cmp 0 bytes); control `oit-quads@unsorted@overflow` p99 0.0766 fails the gate (== phase bytes);
  same-sequence@overflow pass; R9 `/order=sorted@ovf` pass (control generated-order 140544 px differ); oit-absorbers@overflow p99 0.000284.
- Identity vs attempt-6 a1 (same phase binary, f16-final-a6/f16-check/a1): 124 captures identical, 2 differ by design (`oit-quads@overflow`,
  the fix; `oit-quads@generated` = phase `oit-quads@unsorted` bytes).  Sets: 67 plain oit keys + 29 needs, row 18.2 + 18.4 variant keys.
  Every key passed except `particles-pool@counts` (particle_resim_cli not built in my worktree; capture bytes == a1).
- O7: 30 measured frames after 30 warm-up, GPU allocations 0 (forced overflow unlit, forced overflow RT sun ray, normal; phase 0).
- Validation (API + shader, build 1 and final): oit-quads, /order=front, lit-shadow-half@rt (RT order ICB) forced overflow, list captures: valid.
- Box 11:92 (task 4): key `oit-planes-4@lists` PASS on the final binary, native and `--family apple9`: 7 distinct material sequences
  ([2,3,4,5] [5,4,3,2] [3,5,4,2] [4,5,2,3] [3,2,4,5] [4,3,5,2] [4,2,5,3]), control sorted-keys 1 sequence (fails); phase binary FAILS (no dump).
- CPU (after a18fd197 too): phosphor_tests 1944/1944; ctest 171 run, 0 failed (particle_resim_cli_* not built); check-manifest 0 problems.
- Fragments steps/OIT5.{json,md}: merged into a scratch 11.json, check-manifest 0 problems, `plan` lists 18.11.oit5-a/b/c, 22.11.oit5-d;
  run as written on the final binary: all GREEN, OIT5.b holds (cmp 0 bytes, also == a1 `oit-quads`).

Boxes closed (pending the battery): 11:80 (OIT-5 overflow, coherent submission) and 11:92 (7 lists differ).
Retired (a18fd197): support id indexed_overflow_frames_not_sorted_back_to_front (ids 79 -> 78, alphaBlend 28 -> 27, retired-id rule +
control); rows.json 18.2 now expects GREEN; issues/11 :56 :59, issues/13b :129 :139, briefs/19.md:1369, issues/03:147 annotated.
(a) Normal frames, before: <= 3 executeCommandsInBuffer over the Scene ICB class ranges, one reset command per bucket (13b :140).  Now: one
  over [0, slotCount) of the order ICB, all reset; slotCount = SceneStore slotCapacity (every bucket region, max(64, 1.25 n), opaque too).
  oit-quads 1 -> 1400 commands; oit-quads/n=3000 1 -> 5070; corpus max 22144 (Iridescence*Spheres: 346 buckets x 64, blended), was <= 346.
  Bench 8 has no blended material: no order ICB, no transparent kernels (100 000 instances would give ~125 000 slots).  Memory (GpuMemory
  Scene bytes, not timing): ~700 B per command x 1.5 slotCount x 3 frame slots: oit-quads +4.4 MB, n=3000 +15.9 MB, spheres ~+70 MB.
  Cost unmeasured.  Candidate reduction (not done, review pending): size and execute by the transparent buckets' slots only.
(b) Yes: transparent_order_write already ran every frame whenever the transparent list runs (visibility + transparency + a blended
  material); the fix adds no dispatch, only slotCount command writes in it, on overflow and normal frames alike.
Files outside my ownership: meshlet_check.{h,cpp} (both), mesh_renderer.h, engine_f16_oit.cpp, material_support.cpp, tests
test_transparency_validation.cpp (266 -> 275) / test_f16_support_table.cpp, tools/f16_keys/{11,13b}.py + tests, rows.json, issues, brief 19.
