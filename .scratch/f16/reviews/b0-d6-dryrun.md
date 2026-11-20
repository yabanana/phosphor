# B0 spike D6: harness dry run (2026-11-20)

Ticket 99 (`.scratch/f16/briefs/99.md`, never merged): a Sonnet writer in slot `f16-slot-A` added `tools/f16_dryrun_hello.py`, its
test and `tests/f16/99.cmake`, following the brief (red, code, green, report) without Claude Code hooks (owner decision).

| check | result |
|---|---|
| writer's own run | red at the red commit (`--red`: `f16_dryrun_hello` failing), GREEN at the tip; report committed on `f16/99` |
| GPU-process watch | ran for the whole writing period (heartbeats every 5 s), no offender |
| writer audit (`tools/f16_writer_audit.py check`) | passed (phase worktree, main checkout and slot B unchanged, slot on `f16/99` from the brief base, remote refs and reflogs unchanged, no GPU `.ips`, watch coverage, every build under the heavy lock); negative control on the real snapshot: a GPU crash report placed in the interval makes item `ips` fail |
| gate runner (`tools/f16_gates.py --ticket 99`) | DRY-1 green; its control (no argument → usage, exit 2) fails for the stated reason |
| binding ready, canonical copy from `phase/f16` | first run RED (`f16_run_checked_self_test`), then, after the fixes below and a rebase of the three ticket commits onto the fixed tip with red evidence recorded again: GREEN at 709e8c7d in 3 min 42 s (builds incremental, ctest Release 46 s, ctest ASan on `phosphor_tests`) |

Harness defects found by the dry run (each fixed with a test that fails first):
1. The ready script counted a skipped test (`terrain_materials_verify`, exit 77) as failing in `--red` mode (console parsing) —
   now CTest junit (`c1894595`).
2. `run_checked --self-test` compared `env_delta` with an exact set, so it failed under the canonical re-exec
   (`F16_READY_CANONICAL=1`) — deterministic, not intermittent; now the self-test starts from a cleaned environment (`3c72255a`).
3. `heavy_lock status` could read a holder file between its creation and first write and return an entry without `holder`
   (KeyError, seen once under ctest -j4) — now retried and fully keyed; reproduced exactly by a new test that fails on the old code
   (`43dcd2d7`).
4. No progress output, ASan pass re-running Python tests, writer rules silent on waiting for background jobs — progress lines,
   ASan pass on `phosphor_tests` only, and the rule "run long commands in the background and wait for the notification, never poll"
   (`c1894595`).

Writer slips recorded by the writer itself: `pgrep`/Monitor/`sleep` loops while waiting, `date`, one output redirect into the session
scratchpad (outside the slot; the audit cannot see writes outside git worktrees — a declared limit), and the tool name `.sh` vs `.py`
in the protocol (fixed). The writer's own wall-clock estimate ("over an hour") was its waiting: the whole agent run took 12 min.
