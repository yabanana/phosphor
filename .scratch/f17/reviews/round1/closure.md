# Round 1 — closure lane (tickets 90–96): resolution note

Written by the planner on 2026-12-13 after the closure reviser was stopped by a usage limit. The reviser had finished the
tickets and the `## Resolution` section of every review file (`reviews/90-r1.md` … `96-r1.md`, `coverage-r1.md`: 58 findings,
one resolution line each) but not this note. The lines below are compiled from those sections and from the tickets as they are
on disk; nothing here was re-derived by the reviser.

## 1. Findings

- Reviews 90–96: 9 blockers, 38 majors, 11 minors — every one has a resolution line `fixed`; none `rejected`.
- Coverage review: every item fixed, except two items listed open in section 3.
- New tickets of the lane (all kind `runner`): `90b` (`tools/f17_tip_check.py`: corpus identity legs of CHN-4, the one-effect
  keys of CHN-5), `92b` (`tools/f17_pipeline_harvest.py`: targeted, additive update of `shaders/pipelines.mtl4-json`, row table
  `tools/f17_pipeline_rows.json`, archive keys), `93b` (`tools/f17_budget.py`: the measurement of gate CST-1 and the off-cost
  gate CST-2), `95b` (`tools/f17_battery.py`: pre-flight and the driver that runs the manifest rows).
- The lane has 31 gates, each with `argv` and a control argv. Ticket 95 is blocked by every timing ticket (16b, 29b, 38b, 49c,
  50b, 54b, 93).

## 2. Requests to other lanes (applied at the next session)

1. Ticket 09b ↔ 92b: 09b calls `tools/f17_pipeline_harvest.py add --binary … --ticket <id> --lock held --out <DIR>/harvest`
   (harness note, section 5.1). 92b defines `add` with these options; the exit codes and the last line of 92b and the fake
   used by the unit tests of 09b must be compared literally once (not yet done by anyone).
2. Ticket 02: the CMake helper for MSL probes (`f17_<id>_msl_<stem>`, rule R7) does not exist; tickets 42 and 43 use
   `add_test` directly meanwhile.
3. Tickets 09b, 09d, 09e: sentences left stale by the round-1 changes (motion-blur note).
4. Ticket 93 and the bloom lane: ticket 93 depends on 54b (done in 95; check 93 itself).
5. Log files: ticket 96 owns `docs/perf-log.md` and `docs/opt-log.md` and writes them once from the records under
   `.scratch/f17/`. Tickets that still say they append to one of them: 16b, 17, 29b, 38b, 49c, 50b, 53, 54b, 93, 93b, P09 —
   each must write a record instead (or state it only reads the log).
6. Fixed output folders (`build/f17-args`, `build/f17-check`, `build/f17-baseline`, …): a rerun into a non-empty folder moves
   it to `.stale-<k>` in the tools of this lane; the tickets of other lanes that use a fixed folder must say the same.
7. Device gates without `timeout` (the pre-flight of 95b counts 600 s for each): 01 CHN-0; 07b CHN-S1…S3, CHN-1…3; 08b
   CHN-S4, CHN-S5, CHN-10; 08c CHN-S8; 09e CHN-S6, CHN-S7; 34 MBL-S1…S4; 35b MBL-S5…S7, MBL-S9; 36 MBL-S8; 45 GRD-S1, GRD-S2;
   46 LNS-S1, LNS-R1, LNS-R2; 47 GRD-S3. A timeout is a measured duration plus margin (rule M1), set when the smoke first runs.
8. Ticket 91: the reason "the @apple9 variant repeats the native run" holds only if its step 1 finds no family-dependent
   construct in the F17 shaders.
9. Ticket 48 cited D16 without `needs: owner` — fixed by the planner.

## 3. Open

- The log filter of `tools/visual_check.sh` and the watcher window of `tools/hot_reload_check.sh` with the F17 effects on:
  unverified until step 2 and gate CHN-8h of ticket 94 run.
- Every threshold of the lane that is a measurement (CST-1 on the device, the A/A bands) stays `open:` until its run.
