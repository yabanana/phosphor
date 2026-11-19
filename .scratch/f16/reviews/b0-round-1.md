# Review B0-1 of writer-protocol.md and b0-spec.md v1 (2026-11-19)

Fresh general-purpose subagent, read-only (no build, no GPU, no clang-tidy / semgrep run; one Claude Code doc lookup through a guide
subagent). Dispositions: `b0-spec.md` §11 (v2 applies all of them).

Blockers
1. GPU-process denylist incomplete (f16_exact.sh, f16_apple9.sh, f16_corpus_freeze.sh, the f16 *_check.sh scripts, f16_battery.sh;
   metalfx_lifetime_check.py:64,76,121, f15_transport_check.py:224 and other runners without --run; barrier_spike, timestamp_spike,
   agx_link_stress, cmake/App.cmake:264,271,280; ctest of registered tests; tokenizer evasions cmake -E env, cmake -P, find -exec,
   python3 -c, perl -e, written scripts). Fix: Bash allowlist, PHOSPHOR_NO_GPU_RUN process guard, merge check on add_test.
2. Ticket id from branch f16/<id>, `.claude/**` protected glob and worktree.baseRef do not match real subagent worktrees
   (agent-<hex>, worktree-agent-<hex>, base = main); the scope diff passes vacuously on a main-based branch.
3. A writer can rewrite its guardrails (brief in its own worktree, Bash sed/cp/cat bypassing Edit hooks, hook scripts, settings,
   .clang-tidy, semgrep rules and the ready script writable).

Majors
4. gh / ssh / git -c alias pushes not denied; the main checkout settings allow git push, checkout, pull, gh pr, cd; permissions.deny in
   shared settings would also block Opus and other sessions.
5. Hooks fail open on timeout; SubagentStop runs the whole ready script (can exceed the timeout); stop_hook_active and the cap not
   documented (labelled DOC).
6. Build parallelism not enforced (ninja default jobs, tickets say -j 8, PostToolUse outside the lock, shader-header edits rebuild all
   shaders); protocol "one heavy job" vs "two heavy builds"; no rule for writer builds during GPU runs.
7. One worktree per ticket ⇒ up to 128 cold builds without ccache.
8. Graph snapshots / new lint rules vacuous: F16 graph built in Metal code (engine.cpp:2527, mesh_renderer.cpp:497-498,517,555,
   scene_renderer.cpp:468, visibility_renderer.cpp:566); test_render_graph.cpp:587-588 is a stand-in; Usage::IndirectArgs
   (render_graph.h:121) cannot tell mesh from ICB arguments; 07 does not own graph_lint; capacity test already 07's.
9. f16_names.h ownership contradicts 02 ("single owner", gpu_types.h, variants.def:69, transparency_bindings.h) and 03
   (launch_options.cpp:737-749); lane files move cited locations; "the ticket wins" would make every brief stop-and-report.
10. Shared-maths rule breaks the independent references 05 / 25; `#pragma clang fp contract(off)` has no MSL effect (PHOSPHOR_FP_STRICT,
    transform_math.h:13-16, cull_math.h:51,62).
11. Ready checks block legitimate work: 03 must change test_bench_report.cpp:159-165; -Werror on changed files incl. engine.cpp; syntax
    emulation baseline 48/49; pipelines-script coverage needs Opus's harvest; base-red tests unhandled.
12. Weakened-test and red-then-green checks vacuous (thresholds in runners, CHECK→WARN, unregistered or conditionally registered
    tests: tests/CMakeLists.txt:139-160,192-193,199-205; no red mechanism; GPU-only red).
13. Triage misses lock-busy (4), no-quiet-window (75), environment-changed, base-red, merge-conflict, killed, writer-failed/blocked/
    max-turns; rerun-once contradicts "never re-run until green"; gpu-reset criterion; timing-void unbounded; blame of old lines.
14. run_checked integration in no ticket; per-pid .ips matching impossible for runners spawning many processes; subprocess.run
    timeout kills before sample.
15. Writer count 4 vs 2; merge at wave end vs per ticket; a running subagent cannot be paused; waves 1–5 "verified" could stall on
    timing gates; 09b's mesh-order fallback needs 13b (09b:152-157,198-199) while 13b is blocked by 09b.
16. Gates are prose; a machine-readable gates block is needed.
17. Bisect probe with archive OFF compares against archive-ON references; git bisect moves the HEAD of its worktree.
18. Global shader validation in the ladder could approach the 1 s command-buffer limit on large rigs.

Minors
19. FETCHCONTENT_BASE_DIR races; absolute paths belong in an untracked CMakeUserPresets.json.
20. Build directory names and tested builds differ (Release ctest missing).
21. clang-tidy sets differ between the documents.
22. Static-assert precedents weak; PHOSPHOR_STATIC_ASSERT is empty under MSL (gpu_types.h:18); better rt_common.h:21-22,
    rt_visibility.metal:10-11,142.
23. Brief template cites build/linux/_deps/… which does not exist on this Mac.
24. semgrep: baseline-commit needs a clean state; newTexture rule hits memory_-> / heap_-> receivers and misses newSharedBuffer,
    newTextureView; static rules for empty encoders / 1D grids impossible; justification outside the nosemgrep id list.
25. Threshold glob misses temporal_thresholds_v1/_v2.json.
26. Agent definition location (main checkout .claude/agents); Grep / Glob tool names.
27. rerere is repo-wide (73 worktrees); worktree.baseRef in shared settings changes every session.
28. Writer exits (report path allowed, blocked WIP commit, maxTurns ⇒ incomplete).
29. 10^6 property cases under ASan too costly.
30. .gputrace ladder step: needs no archive and the capture layer, changes the graph key, unreadable by agents.
31. Shader-log variant vs 02's frozen constant budget.
32. f16_select_checks map: hot shared file, vacuous catch-all.
33. B0 uses 01a's gpu_lock before 01a exists.
34. Negative controls missing for ready items 5–8, Edit allow-list, main-based branch.
35. Disk 87 % with 73 worktrees: cleanup.

Checked correct by the reviewer: the cited CMake options and lines, graph_dump / graph_lint APIs, every metal-cpp line, the feedback
handler, D08 and B0-T1, the PCRE result, the clang-tidy counts, the sanitizer run counts, run_checked features, the visual_check
allowlist, doctest version, dependency list, mikktspace as its own target, the engine options and report fields, ticket facts
(02:71-74 indices, waves 1–5 levels, the design-forking list) and the Claude Code doc facts.
