# OIT5 report (closure attempt 7, branch closure/a7-oit5, base phase/f16 48201b7a)

Commits: 9cc079cd (fix), 715f6f21 (fragments), a18fd197 (retired declarations), 2c94284c (report), review: 66de0176 (R2/R3/R6),
9e66e0c5 (R1/R5), bdae24f5 (R4), then this update (report, fragment step OIT5.e).  Phase binary: attempt 6 (a2eb6287).
Root cause: on an overflow frame the joint gate empties the meshlet lists and the indexed draw ran `SceneRenderer::encodeIcb` (F5 ICB,
(class, bucket, slot) order); phase `oit-quads@overflow` p99 0.0766 FAIL, bytes == `oit-quads@unsorted`.  Fix: `transparent_order_write`
rewrites the frame's commands of a per-frame-slot order ICB every frame (overflow frame: ordered pair i if the cap admitted it, else
reset); the indexed draw executes them (identity visible list, base instance = slot); S7 unchanged; R9 control generated + unsorted.
Review of 9cc079cd:
- R1 (9e66e0c5): commands = min(B, slotCount), B = SceneStore::transparentCandidateInstances (valid slots whose applied material is
  BLEND or transmissive).  candidateTransparent implies candidateTransparentAnyBits for every list-bits value, so B >= pairs on every
  route (BLEND, held gate edits once applied, raster / pending transport, routeAll); doctests: flags x bits exhaustive, a real store
  through gate / held edit / routing / removal / material edits, verifyAgainstEcs recounts B.  ICB capacity B + held BLEND instances,
  grown x1.5 (min 64) only inside the activation accounting, never in a measured frame; fixed range [0, commands), unused ones reset.
  Guard: pairs > commands -> every command reset, MB_T_FALLBACK_ADMITTED = the cap's words, the F5 ICB (executed after the order ICB,
  all reset on normal frames) draws them, never truncated; counter `orderShortfall`, self-check reason `order icb` (the overflow variant
  rejects it), WARN + short-frame counter.  Negative control `--debug-meshlets-corrupt ocount` (one command, forced overflow).
- R2/R3 (66de0176): a new container per allocation (old one deferred-released); a null ICB throws with the command count.
- R4 (bdae24f5): TransparencyDrawRefs::indexedDraw carries StageVertex on the scene-data / meshlet-list reads (was draw.sceneLists);
  the new graph test fails on the old rule (3 checks, incl. the Dispatch -> Vertex barrier).  R5: behavioural tests as above + the
  self-check (test_transparent_list_check.cpp).  R6: FNV-1a comment (66de0176); support id retired (a18fd197).
Table (normal frames, 30 warm-up + 30, GpuMemory Scene bytes_last MiB; phase: no order ICB; before: 66de0176, one command per slot):
  scene               slots  transparent  commands before alloc/exec  now alloc/exec  Scene MiB phase / before / now
  oit-quads            1400      64          2100 / 1400               96 / 64       1.37 / 5.58 / 1.62
  oit-quads/n=3000     5070    3000          7605 / 5070             4500 / 3000     4.48 / 19.67 / 13.58
  tiny-quad             128       1          1024 / 128                64 / 1        0.87 / 2.93 / 1.02
  Iridescence*Spheres 22144       3         33216 / 22144              64 / 3       77.39 / 143.58 / 77.95 (both spheres equal)
  GPU allocations 0 in every run.  Normal-frame work: `commands` order resets + <= #buckets F5 resets (phase: the F5 resets only).
Evidence (bdae24f5 build, sha256 c6453b91; verdicts in scratchpad oit5/runs/gpu4-verdicts.txt, captures deleted after):
- Identity vs attempt-6 a1: 133 identical, 2 differ by design (`oit-quads@overflow` == a1 meshlet `oit-quads`, `@generated` == a1
  `@unsorted`, cmp 0); no failing capture, no `order icb` line; only `particles-pool@counts` (particle_resim_cli not built here).
- `oit-planes-4@lists` GREEN (the same 7 sequences, control sorted-keys 1 sequence).  ocount: exit 1, every frame `order icb: pairs CPU
  64 commands 1 GPU shortfall 63`, image == phase `oit-quads@overflow` (cmp 0), also under validation.
- O7 (30 + 30): forced overflow 0, RT sun-ray forced overflow 0, normal 0, ocount 0.  API + shader validation: oit-quads@overflow,
  /order=front@overflow, lit-shadow-half@rt@overflow, oit-quads, both list captures, ocount: 0 messages.
- CPU: phosphor_tests 1950/1950; ctest 171 passed (particle_resim_cli_* not built); trap semgrep: the 2 pre-existing findings only;
  fragments OIT5.{json,md} (+ OIT5.e ocount control) merged into a scratch manifest: check-manifest 0 problems, plan 18.11.oit5-a/b/c/e.
Cost: not measured here (handoff: f16_costs.py rows 2-4).  build/release rebuilt at bdae24f5 after the 66de0176 detour: host e3a8d1bf.
Files outside my ownership: scene_store, transparent_list, gpu_types (+ layouts test), launch_options, scene_renderer, transparency_
pass_rules, meshlet_check, engine_f16_oit, tests overflow_indexed / partial_render / transparent_list_check / transparent_order / f16_options.
