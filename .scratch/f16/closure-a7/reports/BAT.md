# WP BAT report (closure round, attempt 7)

Commits (`closure/a7-bat`, base 48201b7a; every path binary-neutral): 71f9406a contract, 7485fe2f D1, fdb538f0 46c / merge / twins /
timing rule, 7c2cb793 23.2 selection, 6ba91c9f allowlist, b90405aa patch-run / prebuild / delta / quiet gate, a4630c3a schema,
eb1e3f42 quiet waiters, c61049a8 key folder after success, 8efc47da prebuild CLI test, + this report.
**Schema**: `.scratch/f16/closure-a7/patch-run-schema.md` (fragments, ids, `patch-run`, cache, prebuild, invocations).
**Merge**: `<WP>.json` + `<WP>.md` into `.scratch/f16/closure-a7/steps/`, then `python3 -I tools/f16_closure_merge.py` (writes
`.scratch/f16/briefs/46c.md` + `tools/f16_battery/46c.json`, runs check-manifest, exit 0 only when clean); `--check` = staleness test.

**D1**: validated runs must carry `--no-pipeline-archive --pipeline-sync` (check-manifest + plan); row 22 = 22.1 / .api / .sv.
SV batch on the a6 binary (one gpu:bat weight-2 session): 22.1.sv 49 RT keys 0 messages (314 s); 22.19b.c11 / 22.25b.b / 22.26a1.c2
.sv 0 messages; twins 20/21 PASS; backends pyramid 155 processes / depth-copy 8, 0 messages. Twin 41-e: no Metal message, but 128
`DECALS rows frame N | PASS` self-check lines -> allowlisted (6ba91c9f); re-run under gpu_lock: PASS, collected nothing (21/21).
**23.1 tool scope**: 23.2 re-runs every row-18 key (capture per identity incl. `@overflow` / `@apple9`; script keys via the O7 shim
`tools/f16_o7_shim.py`, twin reports `*.o7.json`). On a6: 119/119 O7-MISSING folders (231 reports) covered; old selection 0/119.
**Speed directive**: (1)(2) `prebuild OUT [--reuse-markers build/f16-final-a6]`: 2 workers, weight 1, -j 4, `prebuild.jsonl`; patch
trees `{PHASE}/build/f16-patch-cache/<commit12>-<patch12>/root` from incremental builds in slots s0/s1 + `cp -cR`, build.json hashes
checked before use, same-source-key commits cloned; row 1.8 skips verified markers. Real a6 reuse (read/clone only): 17/17 markers in
1.6-1.9 s each, hashes identical, `plan --row 1` skips all 17; to build: pre-26c (required, not in a6), pre-18b, at-22.
(3) delta since the root's commit binary-neutral -> root moved, `heads.jsonl`, step 0.8 (re-verifies binary.sha256); else exit 2.
(4) row 24: invocation + 24.pre0 refuse on any heavy_lock holder / waiter / build process; 01a-QUIET stays.
Slot smoke (real repo): first slot build full (633 ninja steps, 240 s, -j4), cache hit 0.5 s, second patch incremental (engine.cpp
+ link, clone 2 s); both patched binaries print their marker, the base neither, all EXIT 0 from the cloned build folders.
**heavy_lock**: weight-1 requests yield to every pending weight-2 one and `status` hides weight-1 waiters (14 builds starved
14:24-15:30Z); after the orchestrator's rule change BAT's later device runs use `gpu_lock.py` (the SV batch ran at weight 2, before).

**Verification**: test_f16_battery 148 (imports closure / backend / merge cases), reader 65, manifest 21 / b 24 / c 9 / d 8, closure
18, backend 12, merge 8: all OK; each change failing-first on its previous commit. check-manifest 112 briefs, 1247 steps, 0 problems;
merge `--check` up to date (23 steps); `plan --row 22` 123 steps (23 from 46c); `plan --row 24` starts with 24.pre0.

**Expected wall time** (step time from a5 / a6 steps.txt, no gaps): rows 0 3m | 1 32m -> ~4m prebuilt | 2 5m | 3 1m | 4 2m | 5 20m |
6 5m | 7 0m | 8 4.0h | 9 2.9h | 10 24m | 11 1m | 12 26m | 13 8m | 14 1m | 15 15m | 16 0m | 17 25m | 18 5.2-5.6h | 19 39m |
20 40m | 21 1m | 22 40m -> ~48m (D1) | 23 4m -> ~25m (270 O7 jobs vs 102) | 25 9m | 26 6m | 24 2.5h (a6 full run).
Invocations: prebuild ~0.5-1h CPU, no weight-2 request pending (reuse 40 s, pre-26c ~3 min, ~30 patch trees: 2 full slot builds
~4 min, then incremental: a .cpp patch = 1 compile + link, headers / shaders more); (A) rows 0-23, 25, 26 on the frozen
binary ~17.5h; (B) 46c, same binary: BAT ~8 min + other fragments + ~30 patch-runs x 1-3 min; (C) row 24 alone, last, ~2.5h.

**Outside ownership**: `tools/f16_battery/26.json` (26.b1-b3 + `--no-pipeline-archive`, D1); `tools/testdata/metal_log_allowlist.txt`
(1 line); new tools `f16_backend_validation.py`, `f16_o7_shim.py`, `f16_patch_build.py`, `f16_closure_merge.py` + tests (imported
by test_f16_battery.py, no tests/ registration). **Open**: 46c holds BAT's fragment only; other WPs merge with the tool.
