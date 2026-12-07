# F16 closure (method 1, attempt 7): paused 2026-12-07 ~10:05 at the owner's request

Resume from this file, `.scratch/f16/closure-a7/plan.md` (decisions D1-D15, engine-freeze checklist items 1-7) and the per-WP pause
files written by the agents on their own branches: `.scratch/f16/closure-a7/pause/{R7,EXCL,HARV}.md` (read them with
`git show <branch>:.scratch/f16/closure-a7/pause/<WP>.md`).

## phase/f16 (local, never pushed)
- HEAD b5b1e31b (+ this pause commit). Merged in this closure: bat3, LINUX, F78, MARK, CTRL, TINY, PAR5, STEPS, STEPS2, G43 + G43b
  (6726069f), BAT/bat2/bat4, O7DEC, TESTS, CSM (2a447883), OIT5 (95089536), R7 at e7b9e7a1 (b5b1e31b).
- On b5b1e31b: Release build green, doctests 2068/2068 (1 skipped), test_f16_closure_merge / battery / collect / check OK;
  closure manifest 352 steps from 15 fragments, `check-manifest` 0 problems.
- Plan commits this segment: 9115a840 (D15: gate-43 legacy 1-px bounds at ClearCoatTest 741,240 = primitive-edge implicit dfdy,
  OPT-2.0), d8201e1e (freeze item 2 = TARGETED harvest, never tools/harvest_pipelines.sh; two rounds around the R7 merge).

## Open work packages (branches local, each in its own agent worktree)
| WP | branch @ pause | worktree | open |
|---|---|---|---|
| R7 | closure/a7-r7 @ 20ae52c2 | .claude/worktrees/agent-acb8f80866a1d8b32 | routing residual: generalise the routed half of the BLEND gate to (a) transmission / thickness / liquid added to a used blended material, (b) a new instance of an unused routed material, (c) an entity spawned with its own routed BLEND material, plus an instance moved to an unused routed material and a run-time rebuild; review LOWs: overflow_skip.cpp:260/265 desc copy before dedupe, engine.cpp:1401 reset setRoutedBlendGate at load, late-rig state reset + judge FAILs on a missing ROUTE-LATE line, log delayedCompletions/abandoned, waitAllFinal expediteAll scope, --pipeline-sync + delay, stale wording (h:96, item 3 text). Then device rigs (delay 0/3 + gate-off controls per case), identity, O7, doctests; short independent review; merge again (merge commit, 46c regenerated). |
| EXCL | closure/a7-excl @ 3a4b66cd | .claude/worktrees/agent-a03a1e5df302fd25b | activation-matrix/-sequence rig waits for the pending gated edit (bounded, ACTIVATION RIG TIMEOUT line), O7 window from `Bench toggle (frame F)` lines; battery runner takes heavy_lock weight 2 around every GPU correctness job (mock test); rebase onto phase/f16 b5b1e31b (or later); re-verify; short review of its engine diff (engine.cpp/h, engine_f16_oit.cpp, opaque_depth_copy, metalfx_denoise, rt_consumer, shadow_passes, rig); merge. Do not commit regenerated 46c/rows on the branch. |
| HARV | closure/a7-harv @ 648ba4d5 | .claude/worktrees/agent-acbc0d0f5605c4171 | targeted archive harvest round 1 (38b2:128, fog-pane csm, lit-textured x6, transparency_lit_fs_vc, gate-43 legacy lighting, remaining attempt-6 misses); round 2 after the R7 residual and EXCL merges (ras-blended-pane BLEND lit pair 5b5788565a379167 / 0a9684a4e8d76112 + any new visibility-path / edit-path specialisations). Row-10 limit 2876 descriptors (2830 before), last offset < 3.8e9. |

Agent ids (SendMessage resumes them with context, if the session still has them): R7 acb8f80866a1d8b32, EXCL a03a1e5df302fd25b,
HARV acbc0d0f5605c4171. If they are gone, start fresh agents with the pause file of their branch as the brief.

## State reported by the agents at pause (details in each pause file)
- R7 @ 20ae52c2 (after e7b9e7a1: 5eb1d0b9 generalised hold + review items 2-6, 43672143 coverage on the current union so a rebuild
  does not hide routed instances, f1b497ba rigs/judge/steps, 20ae52c2 pause notes). Tree builds (binary 5a6415ca...), doctests
  2071/2071. Hold rigs on device 20/21 as expected (7 controls fail, delay acted); hold-liquid-d3 RED with 1 fallback draw that happened
  BEFORE the edit, during a load compile slowed by a concurrent archive build: rerun on a quiet machine. NOT yet run: the 13 existing
  rigs, identity vs b5b1e31b, O7, harvest list (functions + constant 28), Linux check, report update. Then short review + merge.
- EXCL @ 3a4b66cd, already rebased onto b5b1e31b (semantic fixes aa3d603f, ad13062d; backup branch backup/a7-excl-pre-r7-rebase
  986fb609). Latency-robust rig (4c5dda98, 3c087c7b, b9ba1fd9) and runner weight-2 lock (65a85b8f) done and verified; doctests 2071,
  Linux PASS (ctest 83/83). Open: (1) the cold runs (coldH PASS, coldI O7-ACTIVATION) ran on a phosphor linked at 09:42 (d28d9009) that
  differs by 119 bytes from the clean build 37b8bc35 of identical sources: explain it or repeat coldJ/coldK on 37b8bc35; (2) EXCL.md
  report not yet updated to the rebased SHAs. Then short review of the engine diff + merge.
- HARV @ 648ba4d5 (WIP, script only partly GPU-verified): round-1 merge of the runs the battery judges (44 of 149): +23 new
  descriptors, 333 exact duplicates removed (count only, no bytes) -> 2830 -> 2520; floor archive last offset 3,770,257,328 (< 3.8e9,
  ~29.7 MB headroom). GPU: 0 misses on 18 capture keys; 18 script keys rc 0 (their 9 misses all in excluded controls). CPU tests green.
  NOT done: corpus columns, `verify` over 149 runs, negative control, archive_check.
  DECISION NEEDED at resume: the corpus legacy columns (49 descriptors, +9.54 MB native) push the last offset to 3,837,297,392 > 3.8e9
  (row-10 limit); excluded for now (cost per group in HARV.md). Options: judge the legacy folders archive-off (as G43b did), drop
  stale bytes elsewhere, or a measured case for the limit. Also excluded by the class-plan rule: MATERIAL_FEATURES 288 (stack folders).

## Housekeeping at pause (actual)
- GPU process watch: its last heartbeat in build/f16-w10/watch.jsonl is 2026-12-06T16:51:48Z (pid 14329 gone), so it was NOT running
  since 2026-12-06 17:51 local; `stop` returned 0. Record this gap; restart the watch at resume before any writer.
- Disk monitor stopped; 63 GB free at pause (agents' worktrees hold their raw outputs).
- No phosphor / ninja / cmake / runner process left; GPU and heavy locks free (lsof). The colima VM stays up (not ours to stop
  mid-pause); a `caffeinate -i -t 300` belongs to a Claude app process, not to this work.

## After the three WPs (unchanged plan, items 3-7 of the freeze checklist)
macOS ctest, `tools/linux_container_check.sh`, `tools/f16_gates.py --only <CPU gates>`, check-manifest 0, prebuild (markers incl.
pre-csm 94292fb2 / at-csm d495182c, patch-runs, denoised variant, particle resim CLI for particles-pool@counts), disk (free a6 PFMs once
a7 rows exist), attempt 7 (A correctness rows, B closure manifest on the same binary sha256, C timing windows on a quiet machine, AC power,
`.noindex`: row 7, tiny-quad R27, 01a A/A, 09a/12/13b, 28.k2/29.h1/29.h2, OIT5 rep-overflow + steady traffic, R7 GI caveat + load cost,
MARK a7m.29cost0/1, G43b costs). Attempt 6 took ~13.5 h (2026-12-05 05:36-19:15); expect 15-18 h. Then triage, handoff, perf-log /
opt-log, ROADMAP ticks on evidence only (F16.1-F16.4), ticket text updates, memory, Italian handoff, ask the owner about push/PR.

## Housekeeping at pause
- GPU process watch stopped (`python3 -I tools/gpu_process_watch.py stop --out build/f16-w10/watch.jsonl`); restart it at resume before
  any writer (memory f16-gpu-watch-restart).
- Disk monitor stopped; ~84 GB free at pause.
- Never run tools/gpu_lock.py with --help/status (it queues); inspect with `lsof /tmp/phosphor-gpu-verification.lock`.
