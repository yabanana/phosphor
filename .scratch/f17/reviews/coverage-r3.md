# Coverage review r3 — phase F17 (closure lane)

Sources:
- `coverage-r2.md`, re-checked section by section against the tickets at 9df8bb2a;
- the JSON blocks of the 96 tickets, read with `python3 -I`;
- the tools named in the per-ticket reviews `90-r3.md` … `96-r3.md`.

Linter: `python3 -I tools/phase_plan.py lint --anchors` → `96 tickets, 20 decisions: 0 problems`.

## 1. Roadmap coverage: rows that changed since r2

| Clause | r2 status | r3 status |
|---|---|---|
| **Exit** "post completo entro 2 ms su T0 incluso MetalFX" (CST-1) | not provable: control outside the sum, `bloom-off` refused | **provable in form**: `Known cost` is measured inside `budget_ms` (ratio and movement checks), and `dof-off` is accepted by 03a. **Not yet safe**: no test makes row (b) alone exceed the value, and no test rejects a statistic more lenient than the median. A tool that judges only `budget-temporal`, or the minimum, passes the 17 tests and the device control (93b/B1). T0 `EXTERNAL_VALIDATION_PENDING` (D16) |
| D14 "everything off: 0 px" for the F13/F14 corpus | never green (CHN-4b/4c) | **runnable**: f13 compares per-case metrics and oracle values, apple9 compares 36 PNGs after `steps.txt`. The f15 leg (CHN-4d) fails on any rerun, the battery's included, because the leg never re-creates the folder its private lock file needs (90b/M1) |
| F17.2 "bokeh fisico" (DOF-9) in the Apple9 table | no reason in 91 | **closed**: row with ticket 27's reason |
| plan exit "modalità nativa e fallback pertinenti" | table gap | **closed**: all 114 gate ids are named, in a range, or are smokes (0 missing, recomputed) |
| plan delivery "perf-log / opt-log" | P09 not an ancestor of 96 | **closed**: 96 → P09, P06, P10 |
| plan "pipeline archive serves F17" (CHN-7a/7c) | audit counted the probe kernel | **closed** for the audit (`not_pipelines`). The fallback "92 is correct whether or not the smokes harvested" is not true while `UNLISTED` compares with the row instead of the table (92b/M1) |

The other rows of r2 section 1 are unchanged (open thresholds and declared approximations in 96 step 1 item 6).

## 2. Gate coverage

- Counts today: 114 gates (73 L3, 35 L2, 6 L1). None lacks `argv`, `control_argv` or `timeout`. 37 thresholds are
  `open:` (r2 counted 32), a rehearsal number in every case. The closure lane holds 32 gates: CHN-8r is new, and
  CST-3 is now CHN-8j.
- Not usable as written:
  - CST-1: green with row (b) over the value (93b/B1, blocker).
  - CHN-4d: red at every rerun, so red at the final battery (90b/M1).
  - Everything else is runnable. The device-only unknowns (the controls of CHN-8d0–3, CHN-8h, CHN-8i and CST-5, and
    the A/A stability) are declared in the closure note.
- Reachability by the battery:
  - 95b reads `result.json` with `head`, mtime and exit, never `gates.json`.
  - CHN-8r comes before CHN-8d0–3 in manifest order, so the references are retaken at every battery commit.
  - The quiet-window tickets are 16b, 29b, 38b, 49c, 50b, 54b and 93 (plus the spike P09), so pass 2 starts every
    timing row, CST-4 included, which R12 now lists.
- `@apple9` variant or a reason: complete (91).
- Rename CST-3 → CHN-8j: complete. The old id survives only in three history sentences (93b:223, 94:563, conventions
  R12), and `index.md` holds neither CST-3 nor stale names.
- `bloom-off` remains only where no dirt path is in the argv: 16b `bloom-cost` (impulse fixture) and 50/50b
  `EFFECTS_ON`, which has no `--bloom-dirt`. 03a's row 8 does not apply there.

## 3. Dependency sanity

- Same-file owners: 19 files, 0 unordered pairs (recomputed).
- Longest chain: 19 tickets, unchanged — `02 → 04 → 03a → 06 → 07 → 07a → 07b → 08c → 09e → 35b → 36 → 37 → 38 → 50b
  → 54b → 90 → 91 → 95 → 96`.
- Owners reached since r2: 90b → 03b, 92b display row → 45's own table, 96 → P09/P06/P10.
- Owners not reached, new in r3:

| Ticket | Uses | Owner not reached | Finding |
|---|---|---|---|
| 92b | field `commit` of `build/f17-baseline/MANIFEST.json` (`--script-manifest`, `--old-manifest`) | 01 | 92b/M2 |
| 95b | `files[].path/bytes` of `MANIFEST.json`, `f13-corpus/frozen-manifest.json` | 01 | 95b/M2 |
| 90b, 93b, 92b | device data (`f17_identity33.cube`, `f17_look33.cube`, `f17_dirt128.png`, `identity17.cube`, `f17_fused_square17.cube`) | 47b, 15, 45, 50 | none: 03a checks these paths only as non-empty, and the gate tickets 90, 93 and the smokes reach the owners |

## 4. Pre-existing F16 checks

| Check | r2 | r3 |
|---|---|---|
| `tools/f16_corpus_freeze.sh` deletes `.pfm`, waits only on exit 4 | broken method in 90b | **closed**: compares the kept files; weight-2 child gets the private `$P/gpu.lock` |
| `tools/f16_apple9.sh` exits 0 always | broken method in 90b | **closed**: `steps.txt` rules, `--corpus build/khronos-corpus` |
| `tools/f15_check.py` raw flock | no workable lock | lock workable (private `--gpu-lock`). **New:** the lock file needs the leg's `--out` folder to exist (`open("a+")` before any `mkdir`, `f15_check.py:1357, 2589`), which a rerun removes (90b/M1) |
| `tools/visual_check.sh` log filter with `--post` and the effects on | unverified | still unverified; first shown by CHN-8r (a row now) |
| `tools/hot_reload_check.sh` watcher window | unverified | still unverified (CHN-8h) |
| `tools/archive_check.sh` | regression row CHN-8i | unchanged; no lock, listed by R12 |

## Re-check of the r2 resolution list
- Exit clause not provable: partly closed. The mechanism is right; the test gap is 93b/B1.
- D14 F13/F14 corpus never green: closed for CHN-4b/4c. CHN-4d has the rerun defect 90b/M1.
- f15 leg lock: closed, with 90b/M1 above.
- CHN-7a probe kernel: closed.
- CST-1/CST-4 `bloom-off`: closed (every budget argv and control is accepted by 03a).
- CHN-8d references not a row: closed (CHN-8r).
- Driver reads `gates.json`: closed.
- 91 table gaps: closed.
- 96 P09 edge: closed.

## Cross-lane observation (outside the assigned tickets)
- Ticket 01, Preconditions: "at least 40 GiB free under `build/`". Its own command 3.3 (the same
  `tools/f16_corpus_freeze.sh` run) holds up to 63037440000 bytes (58.7 GiB) of `.pfm` before the script deletes them.
  `f13_f14_check.py` deletes nothing per case. The precondition is below what step 3.3 needs. This is a request to the
  owner of 01: add the transient term (computed as in 90b).

## Unverified
- Run-to-run stability of the corpus legs (A/A, declared open).
- Whether `NaN` values appear in the F16 f13 `result.json` files (90b-r3 Unverified).
- Whether the base argv of the archive rows already builds pipelines absent from the committed script (92-r3).
