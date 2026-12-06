# OIT5 report (closure attempt 7, branch closure/a7-oit5, base phase/f16 48201b7a)

Commits: 9cc079cd (engine, tests, keys) and the commit after it (step fragments + this report).  Phase binary = attempt 6 (a2eb6287, sha 6861463b).
Mine: metallib 41c59f85 (build 1 = final); host binary bc86289e (build 1, old dump format) and 0ce06498 (final: dump format only).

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
- Validation (API + shader): oit-quads, /order=front, lit-shadow-half@rt (RT order ICB) under forced overflow, list captures: all valid.
  Final binary (FV): OIT5.d set + list captures under validation GREEN (exit 0).
- Box 11:92 (task 4): key `oit-planes-4@lists` PASS on the final binary, native and `--family apple9`: 7 distinct material sequences
  ([2,3,4,5] [5,4,3,2] [3,5,4,2] [4,5,2,3] [3,2,4,5] [4,3,5,2] [4,2,5,3]), control sorted-keys 1 sequence (fails); phase binary FAILS (no dump).
- CPU: phosphor_tests 1944/1944; ctest 171 run, 0 failed (1 skipped; particle_resim_cli_* not built); key tests 11: 28, 13b: 19 OK.
- Fragments `.scratch/f16/closure-a7/steps/OIT5.{json,md}`: check-manifest 0 problems when merged into a scratch copy of 11.json (with
  the procedure text appended and its sha refreshed); `plan --row 18 --row 22` lists 18.11.oit5-a/b/c and 22.11.oit5-d.
  The four steps ran as written on the final binary (runs/F, FV): all GREEN; OIT5.b holds (cmp 0 bytes, also == a1 `oit-quads`).

Boxes closed (pending the battery): 11:80 (OIT-5 overflow, coherent submission) and 11:92 (7 lists differ).
Remains / not done (decisions for the orchestrator):
- Stale declarations left as they are: support id `indexed_overflow_frames_not_sorted_back_to_front` (src/renderer/material_support.cpp:172,
  tests/test_f16_support_table.cpp:29 frozen list), issues/11 :55 and :59 (N/A), issues/13b :128-129 and :139, briefs/19.md:1369,
  rows.json 18.2 "why" (RED by design): row 18.2 is now expected green.  S7 (`--debug-transparency-indexed`) still runs ICB order.
- Cost not measured (correctness only): every frame now writes slotCount ICB commands and the pass executes slotCount resets on
  normal frames instead of the F5 class ranges.
Files outside my ownership: src/renderer/meshlet_check.{h,cpp}, src/platform/metal/meshlet_check.cpp, src/platform/metal/mesh_renderer.h,
src/app/engine_f16_oit.cpp, tests/test_transparency_validation.cpp (count 266 -> 275), tools/f16_keys/{11,13b}.py and their tests.
