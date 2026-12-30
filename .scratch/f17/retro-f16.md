# What the F16 planning taught us (retrospective for F17)

Written on 2026-12-02 while the final F16 battery (attempt 2) was still running. Source: a read-only sweep of `.scratch/f16/`
(`residues.md`, `audit.md`, the battery triage and the closure audit drafts, the delegated decisions, the round closures, a
sample of brief reviews and amended briefs). `W…` is a row of `.scratch/f16/residues.md`. The counts are tallies of that sweep
and were not recounted line by line; ticket P10 turns them into the measured baseline. Nothing here is about GPU physics: it is
about how tickets, briefs and tracking were written.

## Numbers

| quantity | F16 |
|---|---|
| tickets planned (after four review rounds) | 64 active |
| briefs finally written, each with a writer report | 116 (62 with a ticket id, 40 runner-side halves, 7 fix rounds, 6 battery / manifest, 1 second engine half) |
| review rounds: blockers / majors / minors | 9/35/52 → 3/21/51 → 2/14/48 → 0/2/7 |
| residue rows | 110 |
| writer stops counted in 14 sampled briefs | 15 |
| battery attempts on the last day | 3 (attempt 0: driver bug; attempt 1: engine defect F3; attempt 2: running) |
| distinct battery failure causes | 9: five in the battery's own steps, manifest or driver; two tool bugs older than F16; one archive gap; one F16 engine defect |

## Defect classes, by cost

| # | class | evidence | root cause in the artifact | rule that prevents it (method.md) |
|---|---|---|---|---|
| 1 | Gates or controls that cannot fail, or cannot pass | at least 35: W4-R12, W5-R5, W6-R1, W9-R3, W10-R4/R8/R9, W11-R4/R5 (cannot fail); W4-R5, W8-R9, W10-R3, W11-R6 (cannot pass). Brief 17b demanded means below 1e-12 on float32 captures | the ticket model asked for a control's name and a prose feasibility argument, not an executed red run or a computed literal | M1, M2 |
| 2 | Device commands executed for the first time at the final battery | at least 12: W3-R7, W8-R12, W9-R1, W11-R1, W11-R9, triage steps 6.7 and 6.35b.g | device steps were prose in each ticket, transcribed on the last day into a manifest of about 1,220 steps by writers who could not run them | M3 |
| 3 | Tests that pin another ticket's code by exact counts | the main cause of writer stops: 14b1, 17 (twice), 39, 15a; W6-R5, W7-R5, W11-R3, W11-R5 | per-ticket registries existed only for keys and CMake; totals over open sets were pinned in several tests | M4 |
| 4 | Engine half and runner half split late | 40 runner-side briefs created at brief time; brief 37 had about 31 files and no split point that reached a green run | tickets sized "about one agent-day" bundled engine, rig, runner keys and device gate | M5 |
| 5 | Tracker drift | 35 tickets still "ready" though merged; 20 of 425 boxes ticked; state kept in ticket, ledger, a JSON file and session memory | status was a line edited by hand | M6 |
| 6 | Keys, placeholders and triggers that nobody owned | at least 8: a key never registered (W11-R4), a brief never drafted while "64/64 merged" was declared, unfired pending triggers | `pending:` markers relied on a later brief remembering | M6, M3 |
| 7 | Briefs drafted ahead of a moving base | about 50 briefs carry "re-anchor"; W10-R1, W10-R10; two briefs demoted to design drafts and rewritten | line-number anchors typed before the sibling tickets were merged | M7 |
| 8 | Commands that cannot run as written | 7: W11-R6 (a denied command held three manifest briefs), W9-R1, W9-R3, W7-R5, W8-R7, W8-R9 | commands were never run in the writer's shell and permission mode; the common rules were copied by hand and drifted | M3, M8 |
| 9 | Gates bound to a state of the branch | W7-R4, W8-R6 (tickets merged staged), W7-R7, W8-R5; 20 marker builds and a disk shortfall at the battery (W11-R10) | a gate defined against "the commit before ticket X" needs preserved binaries nobody planned | M9 |
| 10 | A device unknown shared by several tickets, parked as fallback prose | the engine defect F3 had been flagged as a risk in four brief reviews; W10-R5 | unknowns had no register and no owner; the typed fallback assumed a different failure | M10 |
| 11 | "Owner item" used as a parking lot | about 15 report items never asked; one waited five days and was then settled by a CPU probe in one | no triage between policy, technical and tracking questions | M11 |
| 12 | Review debt | W5-R11, W7-R6, W8-R1, W9-R3; an unreviewed fix edited 35 tickets | a fix did not get the review its original got | M12 |

Suspected and **not** supported by the files: thresholds drifting (they were frozen and never changed); owner decisions arriving
late in general (open decisions were 0 in every round; the late items were parked technical questions); shell-specific text in
briefs (rare); anchor drift stopping writers (it cost the orchestrator rework, not writer stops).

## What brief reviewers found (about 140 findings in 14 review files, 2026-11-27 to 12-02)

1. Stale lines and citations to re-anchor on merged siblings — about 23 %.
2. A wrong statement about engine or tool behaviour — about 17 %.
3. Another ticket's pin, count line or registry consumer missing from the allowed files — about 17 %.
4. A gate, control or red proof that cannot fail or cannot pass — about 15 %.
5. A device-only unknown turned into a fallback or a battery item — about 11 %.
6. An undeclared departure from the ticket or a decision — about 7 %.

## What worked and is kept unchanged

- Thresholds frozen in one file with a literal-copy test: no gate changed after a measurement.
- Independent brief review before launch and a correctness review after merge: they found a use-after-free before a writer
  started and real runner defects that unit tests missed.
- "Stop and report" and the refusal of weakening edits: the writer stops were correct.
- CPU identity gates and CPU probes in place of "identical by reasoning".
- The B0 dry run of the harness before wave 1 (four harness defects found before any ticket).
- Per-ticket key and CMake registries, lane files, one merge commit per ticket.
- The residue ledger feeding the closure audit.
- Intermittent failures reproduced and explained before any rerun.
- The roles: a stronger model plans, briefs, merges and judges; writers of the weaker class write; one GPU process at a time.

## The one structural cause

Device verification was deferred to the end of the phase by the owner's decision (the machine was needed for other work). That
choice stays the owner's. Its consequence is that anything only the device can refute accumulates silently, so F17 moves as much
as possible to where a CPU can refute it early: the maths (shared headers with a CPU twin), the commands (parsed by the real
launcher), the gates (rehearsed on the reference model), and it asks for one thing in exchange: seconds of device smoke per
merged ticket (method.md, M13).
