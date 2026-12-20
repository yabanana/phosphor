# Round-2 fix pass — closure lane, epic F17.9 (2026-12-18)

Tickets: 90, 90b, 91, 92, 92b, 93, 93b, 94, 95, 95b, 96. Each `reviews/<id>-r2.md` of these 11 tickets now ends with a
`## Resolution` section, and so does the coverage review's list for this lane (CHN-4b/4c/4d, CHN-7a, CST-1/CST-4,
CHN-8d0…8d3, the DOF-9 table row, P09). Documents only: no build, no test, no GPU process. Every statement about a tool
was checked against today's source in this worktree (`tools/f16_corpus_freeze.sh`, `tools/f13_f14_check.py`,
`tools/f16_apple9.sh`, `tools/f15_check.py`, `tools/f16_check.py`, `tools/gpu_lock.py`, `tools/f16_battery.py`,
`tools/f16_gates.py`, `tools/visual_check.sh`, `tools/archive_check.sh`, `tools/merge_pipeline_harvests.py`,
`tools/filter_pipeline_harvest.py`, `src/platform/metal/pipeline_cache.cpp`, `src/platform/metal/post_processor.cpp`,
`src/diagnostics/bench_report.cpp`). The F16 corpus record was read without changes in
`phase-f16/build/f16-baseline/f13-f14`. `python3 -I tools/phase_plan.py lint --anchors` → `96 tickets, 20 decisions: 0
problems`. A stdlib DFS over all `blocked_by` lists finds no cycle.

## 1. Counts

| severity | found | fixed | rejected | deferred to a contract |
|---|---|---|---|---|
| blocker | 9 (90 B1, 90b B1 B2, 92 B1, 92b B1, 93 B1 B2, 93b B1 B2) | 9 | 0 | 0 |
| major | 11 (90 M1, 90b M1 M2, 92b M1 M2, 93b M1 M2, 94 M1, 95 M1, 95b M1, 96 M1) | 11 | 0 | 0 |
| minor | 12 (90b m1 m2, 91 m1, 92b m1, 93 m1 m2, 94 m1 m2, 95 m1, 95b m1, 96 m1 m2) | 11 | 0 | 1 (93 m1 → R11, request 1) |
| `not closed` round-1 lines | 5 (90 B1, 90 M1, 91 m1, 92 m1, 93 B1) | 5 | — | — |
| decision rows | none name 90–96 | — | — | — |
| cross-lane request | bloom:2 (90b) | applied | — | — |

One correction to a reviewer's evidence (90b/B1, 90/B1). With the lock held, `tools/f13_f14_check.py` exits **1** (BUSY:
`F13/F14 run stopped: another cooperating Phosphor GPU verification owns the lock`), not 4. The script's retry loop
(`[[ $rc -eq 4 ]]`) therefore does not spin: the old leg failed at once. The finding stands.

Tickets edited: 90, 90b, 91, 92, 92b, 93, 93b, 94, 95, 95b, 96 (all eleven). No ticket added. Changed shapes:
- 90b: 20 tests; `blocked_by` + 03b, 15; legs `f13`, `apple9` (was `f13-apple9`), `f15`, `f16`, `f16-apple9`; `DIRT`
  added to `ALL_ON` (18 tokens).
- 92b: 15 tests; `blocked_by` + 05; table field `not_pipelines`; exit 6 on a refused harvest.
- 93b: 17 tests; control `dof-off` replaces `bloom-off`; the known-cost control is measured.
- 94: 14 gates. New CHN-8r takes the references. CST-3 is renamed CHN-8j (also in 93, 93b, 95).
- 95b: 12 tests; per-gate `result.json` with `head`; manifest copy and hash; f13 transient disk term.
- 96: `blocked_by` + P09, P06, P10.

The wrong implementation each new gate or check catches:
- CHN-4b (f13 leg): a corpus that changed one float metric by one ulp (control `nextafter`), a comparator of states
  only, or one that drops float metrics.
- CHN-4c (apple9 leg): a forced run that failed while the script exited 0 (`steps.txt` rules), a lost corpus model
  (count rule), a changed PNG.
- CHN-4d: a lock wired so that the checker cannot start (private `--gpu-lock`).
- CHN-7a: an audit that counts the ticket-05 probe, or silently forgets an excluded name (`NO SUCH EXCLUDED KERNEL`).
- CST-1: an evaluator that drops a pass (`missing pass`), or a sum that does not contain the measured units
  (`INVALID: the budget sum does not contain the known cost`).
- CHN-8r: a reference row that reports green while its runs fail (control: dirt decode refusal).
- 95b: a green row that rests on a result of another commit or a non-zero exit.
- 95: a battery whose rows disagree with `phase_status.py status --json`.

## 2. Requests to other lanes and to the contracts

1. **Contracts, rule R11, timing list (from 93/m1).** In `conventions.md`, replace "93 (CST-1, CST-2, CST-5)" with "93
   (CST-1, CST-2, CST-4, CST-5)". CST-4 is a timing gate of a quiet-window ticket: the budget rows under forced Apple9,
   reported, not judged.
2. **Contracts, rule R11, locks (from 94, gate CHN-8i).** In the list of F16 shell tools that take no lock, replace
   "(visual_check.sh, hitch_check.sh, hot_reload_check.sh)" with "(visual_check.sh, hitch_check.sh,
   hot_reload_check.sh, archive_check.sh)". Verified: `tools/archive_check.sh` holds no `flock`, `gpu_lock` or
   `LOCK`. CHN-8i already starts it under `python3 -I tools/gpu_lock.py`.
3. **Contracts, rule R11, locks (from 90/B1, 90/M1, 90b/B1, 90b/M1).** Append: "An F17 tool that holds
   `gpu_lock.hold` and starts an F16 script that locks by itself (`tools/f16_corpus_freeze.sh`, `tools/f16_apple9.sh`,
   `tools/f16_check.py`) gives that child `F16_HEAVY_LOCK_WEIGHT=2`, the `shared` hold of the F16 battery. A child that
   reads neither variable (`tools/f15_check.py`) gets a private `--gpu-lock` file. The command is
   `tools/f17_tip_check.py leg`, ticket 90b." This complements request 1 of the engine-harness note (09f `identity`).
4. **Contracts, rule R4 (from 94/m1), informational.** The allocation row is now `CHN-8j` in ticket 94, inside the
   `CHN-n` range, so R4 needs no exception.
5. **Harness lane, ticket 01 (from 90b/B1, B2).**
   - (a) Add to "Locks" or step 3: the F13/F14 baseline folder keeps no `.pfm` (the script deletes them, line 68). Ticket
     90b compares each `result.json` minus `lighting.volume_oracle` and `cross_check.twin`, the
     `volume-oracle/frame-*-view-*.json` files minus `provenance`, and reads `frozen-manifest.json`, which ticket 95b
     also reads for its disk term. Nothing in 01 may delete those files.
   - (b) Record in the baseline record how long the forced-Apple9 run of step 4 takes with `--corpus
     build/khronos-corpus`. F16 row 11.1 ran without `--corpus` under 7200 s, and CHN-4c's 14400 s limit is a safety
     bound until that number exists.
6. **Planning, generated index.** `.scratch/f17/index.md` still lists `CST-3 | 93` and does not have CHN-8r or CHN-8j.
   Regenerate it with `python3 -I tools/phase_plan.py index --phase f17` (that command is outside the commands this pass
   is allowed to run).
7. **Bloom lane, ticket 14, optional wording.** Item 2 of its verification paragraph can name the gates: CHN-8e (the
   `leaks` command of 90b) and CHN-8j (key `budget-memory`, ticket 94; it was CST-3).
8. **No request to 03a, 05 or 09b.** 03a: the budget keys use `dof-off`, which 03a accepts, so the refusal table stays
   as it is. 05: the probe is excluded by name in 92b. 09b: it already maps any status other than 0 or 3, so status 6
   included, to `HARVEST FAILED (exit <n>)` and relays `pipelines script: not written (<e> errors)` (09b, lines
   278–284).

## 3. Open items, and what closes them

- **A/A stability of the corpus legs.** Do the F13 metrics (`linear_rmse_max` and the others in `result.json`, the oracle
  values) and the 24 corpus PNGs repeat byte for byte at one binary? The A/A rerun in step 3 of ticket 90 decides. If
  they do not, the leg needs a stated tolerance, and that is a new finding of 90b.
- **Known-cost control bands** (93b): the ratio 1.5–2.5 and the sum-movement band 0.5–1.5 are design values. Closed by
  the first device run of CST-1, which prints both numbers.
- **Controls declared unverified until they run:**
  - CHN-8r (every bench reaches the dirt decode and exits 1);
  - CHN-8d0–8d3 (no log line of `--debug-post-corrupt bloom-weights` outside the allowlist of `visual_check.sh`);
  - CHN-8h (the watcher part on a Release build);
  - CHN-8i (scenario a on a valid archive);
  - CST-5.
  Each is closed by its first run in ticket 94 or 93. A control that does not fail makes its row non-discriminating.
- **Interpreter of the f16 legs:** `{NPY}` may lack pillow for some `tools/f16_check.py` keys (F16 row 8.1 used its
  pillow interpreter). Ticket 01 runs the baseline first, and 90b uses the interpreter that baseline needed.
- **Forced-Apple9 archive keys** (91, unverified): the script was harvested with native capabilities. If a forced run
  builds other descriptors, "hits above base" fails for a reason outside the stage. Closed by the first CHN-6a run.
- **Apple9 corpus duration** (request 5b).
- **R11 edits** (requests 1–3) and **the index** (request 6): coordinator and contracts.
