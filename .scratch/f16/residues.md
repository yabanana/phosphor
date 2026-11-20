# F16 running residue ledger (writer-protocol §9.3)

Every deviation, partial item, `later` note and unverified point found while executing part B goes here with its source and status.
Ticket 46's residue audit starts from this file. Status: open | closed (with evidence) | declared (accepted limit, stated in the docs).

## Step B0 (2026-11-20)

| id | source | residue | status |
|---|---|---|---|
| B0-R1 | owner decision §10.1 | No Claude Code hooks: a writer's forbidden command (push, GPU run, network) is detected after the fact (writer audit, GPU watch), not prevented; the owner's settings already allow `git push *`, and a push cannot be undone | declared |
| B0-R2 | D6 dry run | The writer audit sees only git worktrees: a write outside every worktree (e.g. the session scratchpad) is invisible to it | declared |
| B0-R3 | review B0 | The GPU watch polls every 0.25 s: a GPU process shorter than that can still be missed (the writer builds cannot start one: `PHOSPHOR_NO_GPU_RUN`) | declared |
| B0-R4 | spike D3 | Crash frames of the main binary carry symbols but no file:line in Release (no dSYM; atos on the debug map not implemented) | open (implement if a crash needs it) |
| B0-R5 | review B0 | `run_checked` marks any `error:` line as a failure; callers whose control prints an expected compiler error must pass `allowed_error_lines` | declared |
| B0-R6 | review B0 | `--debug-shader-log` has no rate limit: log calls must be guarded (thread 0, one pixel) or the 1 MiB buffer drops messages | declared |
| B0-R7 | lint writer | semgrep parses 6 files only partially (Objective-C blocks, macros); range-for misuse is a regex rule | declared |
| B0-R8 | spike D2 | Per-pipeline shader validation does not work; `--debug-shader-validation` dropped; ladder step 3 uses the global layer + `MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1` | closed (decision recorded, opt-log 2026-11-20) |
| B0-R9 | b0-spec §8 | D4 (TSan) dropped (noise, no consumer) | declared |
| B0-R10 | b0-spec §10 | ccache not installed (a download, not asked; the persistent slots keep builds incremental) | open (ask when builds become the bottleneck) |
| B0-R11 | D6 | Branch `f16/99` (dry run) is kept unmerged as evidence; the B0 writer worktrees of the merged branches can be removed | open (housekeeping, with the owner's word) |
| B0-R12 | B0 writer | Hot reload under `--debug-shader-log` is refused, not supported | declared |
| B0-T1 | sanitizer probe | Third-party UB in `mikktspace.c:1667`, excluded from the sanitizer | declared |
| D08 | sanitizer probe | Use-after-free in `tests/test_terrain_fixture.cpp:152` | closed (4b69352b, red/green under ASan) |

## Wave 1 (2026-11-20)

| id | source | residue | status |
|---|---|---|---|
| W1-R1 | 01a audit | Opus edited harness files in the phase worktree during the writers' interval (commit of the GPU-set fix), so both wave-1 audits show `phase-worktree` changed for a reason that is not the writers'; every other audit item is judged normally. Rule from now on: harness fixes during writer runs go to a separate worktree and are merged after the writers | closed (explained; rule recorded in writer-protocol §8) |
| W1-R2 | 01a timing gates | Pending. Attempt 1 (2026-11-20, after the merges): 01a-QUIET non-discriminating because the `sleep 25` twin was disturbed (Google Chrome Helper renderer at 102 % / 53 %); the spinner control's record also showed the Claude desktop renderer (74 %) and `git` processes near 100 % (likely the app polling the 73 registered worktrees); the Mac was on battery (64 %, discharging), so no timing run was started (battery rule). Still to do in quiet windows on AC power: 01a-QUIET, calibration of N, A/A (`--two-sided`), known-cost, absolute, floor archive + `--fat`, `syntax_check_macos.sh --strict` (48 / 49 on f16-base), perf-log entry. The ticket's timebox allows three attempts; parameters are never relaxed | open |

