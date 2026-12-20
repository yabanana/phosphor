```json plan-ticket
{
 "id": "95b",
 "title": "Runner: tools/f17_battery.py, the pre-flight of the final battery and the driver that runs the manifest rows in order",
 "epic": "F17.9",
 "kind": "runner",
 "roadmap": [],
 "blocked_by": [
  {"id": "01", "why": "the baseline manifest build/f17-baseline/MANIFEST.json (ticket 01) that the pre-flight reads (round-3 finding 95b M2)"}, {
   "id": "02",
   "why": "its Python test becomes the ctest f17_95b_python through the helper f17_add_python, and the pre-flight lists the variants through f17_registry.load"
  },
  {
   "id": "00b",
   "why": "the manifest, its row format with the run argv, check-manifest, pending, check-thresholds and the per-gate result.json with head that the gate runner writes are defined there"
  },
  {
   "id": "09a",
   "why": "the pre-flight sums the last line TOTAL BYTES of tools/f17_check.py plan and feeds its --argv-json files to the argument checker"
  },
  {
   "id": "09c",
   "why": "the pre-flight starts the launch-argument checker on every argv file"
  }
 ],
 "needs": [],
 "decisions": [
  "D20",
  "D21"
 ],
 "lane": "closure",
 "owns": [
  "tools/f17_battery.py",
  "tools/test_f17_battery.py",
  "tests/f17/95b.cmake"
 ],
 "anchors": [
  {
   "file": "tools/f16_gates.py",
   "find": "timeout = gate.get('timeout', 600)",
   "why": "a manifest row without a timeout runs with 600 seconds: the number the pre-flight uses when it sums the time"
  },
  {
   "file": "tools/f16_gates.py",
   "find": "heavy_lock.py",
   "why": "the gate runner wraps every gate and control in the heavy lock itself: the driver takes no lock and never wraps a row"
  },
  {
   "file": "tools/f16_gates.py",
   "find": "return 0 if summary['green'] else 1",
   "why": "the gate runner exits 0 only when every selected gate is green: a row whose child exits non-zero is never green, whatever file it left"
  }
 ],
 "tests": [
  {
   "id": "test_95b_check_reports_a_dropped_row_through_the_manifest_tool",
   "level": "L1",
   "mutant": "check the manifest before dropping the row: check --drop-gate CHN-1 over the shared fixture exits 0 with the last line 'battery check: 2 rows, 0 problems' instead of 1 with the line 'uncovered: CHN-1 (ticket 07b): no row' and 'battery check: 2 rows, 1 problems'"
  },
  {
   "id": "test_95b_check_fails_on_a_refused_argv_file",
   "level": "L1",
   "mutant": "ignore the exit of the argument checker: over the shared fixture a fake checker that exits 1 on DIR/argv.json (and 0 on the three keys files) leaves 'battery check: 3 rows, 0 problems' with exit 0 instead of 'battery check: 3 rows, 1 problems' with exit 1"
  },
  {
   "id": "test_95b_check_sums_bytes_and_timeouts_over_every_variant",
   "level": "L1",
   "mutant": "plan the default variant only: the disk line reads 'captures 100 bytes' instead of 'captures 350 bytes' for the fake plans 100, 200 and 50 of the variants '', apple9 and temporal of the fixture keys folder"
  },
  {
   "id": "test_95b_check_counts_a_row_without_timeout_at_600_seconds",
   "level": "L1",
   "mutant": "take a missing timeout key as 0 (ticket 00b omits timeout from a row whose gate has none): over the shared fixture (timeouts 600 and 1200, the third row without the key) the time line reads 'time: 3600 s of timeouts over 3 rows (1 rows without a timeout counted at 600 s)' instead of 'time: 4800 s of timeouts over 3 rows (1 rows without a timeout counted at 600 s)'"
  },
  {
   "id": "test_95b_run_keeps_the_manifest_order_and_stops_at_the_first_red_row",
   "level": "L1",
   "mutant": "continue after a red row: with the test's own three rows (none needing the quiet window) and the second, CHN-5, ending red, the argv of the third row (CHN-4c) is recorded and the last line is 'BATTERY RED 1 of 3 rows' instead of no third argv and 'BATTERY STOPPED at CHN-5: red'"
  },
  {
   "id": "test_95b_run_separates_quiet_window_rows",
   "level": "L1",
   "mutant": "run every row in one pass: without --quiet-window the fake row of ticket 93 is started"
  },
  {
   "id": "test_95b_row_state_comes_from_the_result_json_of_the_gate",
   "level": "L1",
   "mutant": "read GDIR/<T>/gates.json: a left-over gates.json saying green while the gate's result.json is missing gives green instead of error"
  },
  {
   "id": "test_95b_a_stale_green_result_of_another_head_is_an_error",
   "level": "L1",
   "mutant": "accept any result.json: a green result.json with head 'aaaa' while HEAD is 'bbbb' gives green instead of 'error (stale result, head aaaa)'; stop only on red: with the stale record on the first row (CHN-1), the argv of the second row is recorded and the last line is not 'BATTERY STOPPED at CHN-1: error' instead of no second argv and that line"
  },
  {
   "id": "test_95b_a_nonzero_exit_is_never_green",
   "level": "L1",
   "mutant": "trust the status alone: a fresh green result.json with child exit 1 gives green instead of 'error (green result, exit 1)'"
  },
  {
   "id": "test_95b_run_resumes_and_skips_rows_green_at_the_same_commit",
   "level": "L1",
   "mutant": "skip a row that is green at any commit: after the recorded commit changes the row is not started again"
  },
  {
   "id": "test_95b_resume_refuses_a_changed_manifest",
   "level": "L1",
   "mutant": "read the manifest named on each start: a second run whose manifest hashes differently starts its rows instead of exit 2 with 'manifest changed'"
  },
  {
   "id": "test_95b_the_driver_never_wraps_a_row_in_a_lock",
   "level": "L1",
   "mutant": "prefix the row with tools/heavy_lock.py: the recorded command starts with python3 -I tools/heavy_lock.py instead of the row's run list"
  },
  {
   "id": "test_95b_check_counts_a_failed_pending_and_a_disk_shortfall",
   "level": "L1",
   "mutant": "two typed runs over the shared fixture (fake plans 350 bytes; baseline manifest files 1000 bytes at f17-baseline/exact/a.pfm and 5000 bytes at f17-base/phosphor, outside the listed prefixes), so the need is 1350; the test overrides only the exit of the fake pending and the free space: (a) the fake pending exits 1 and the injected free space is 1350: the last line must be 'battery check: 3 rows, 1 problems' with no 'disk: need' line; (b) pending exits 0 and the free space is 1349: the line 'disk: need 1350, free 1349' and 'battery check: 3 rows, 1 problems'. Mutants: ignore the exits of step 6: (a) ends '0 problems' with exit 0 instead of 1; never compare with the free space: (b) ends '0 problems' with exit 0; compare with >= instead of >: (a) prints 'disk: need 1350, free 1350' and '2 problems'; sum every entry of files (or test the prefix f17-base without its slash): (a) prints 'corpus reruns 6000 bytes', 'disk: need 6350, free 1350' and '2 problems', (b) 'disk: need 6350, free 1349' (review 95b-r3 m1; minor-pass check M4, m4; the f13 transient term removed by decision D21)"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
The final battery has a command and an owner: one tool checks, without the device, that the manifest covers every gate and
that every command line parses, sums the disk and the time the battery needs, and then runs the manifest rows one by one in
the manifest order, resumably, with the result of each row read from the record the gate runner writes.

## Contracts

**Why (review findings 95/B1, 95/B2, 95/M1 to 95/M4, 95/m1).** Ticket 00b generates the manifest and states that running
its rows belongs to ticket 95; nothing ran them. Gate CHN-9 was at once a row of the manifest and "the manifest ran". Here
the two halves are separate: `check` is CPU work and is what gate CHN-9 of ticket 95 calls; `run` is the battery and is
never a manifest row.

**What exists (ticket 00b).** `{PY} tools/phase_status.py manifest --phase f17 --out FILE` writes `{"schema":
"phos.phase-manifest.v1", "phase", "rows": [...], "uncovered": [...]}`; a row is `{"row", "ticket", "gate", "level",
"weight", "needs", "cmd", "expect_exit", "expect_regex", "control", "timeout", "run"}`, where `expect_regex` and `timeout`
appear only when the gate holds them (absent keys are omitted, never `null`) and every other key is always present, in
that order; `row` numbers the rows from 0 in their order; `run` is `["python3", "-I",
"tools/f16_gates.py", "--phase", "f17", "--ticket", T, "--only", GATE]`; rows of tickets without `quiet-window` come
first. `check-manifest FILE [--argv-json OUT]` exits 1 with one line per problem: `uncovered: …`, `stale row: …`,
`stale brief: …`, `pending: …` and `refused: …` lines (ticket 00b, "Manifest"). The gate
runner writes, per gate, `build/f17-gates/<T>/<gate>/result.json` = `{"ticket", "id", "status", "head"}` with `status`
one of `green`, `red`, `non-discriminating` and `head` = `git rev-parse HEAD`; a later call for the same gate replaces
it. `build/f17-gates/<T>/gates.json` holds the gates of the last call only and is not read here (review finding 95b/M1:
a call that ends before writing it — the heavy lock busy, a crash, a kill — leaves the file of an earlier call, possibly
green at another commit; ticket 00b computes `verified` from `result.json` for the same reason). The runner exits 0 only
when every selected gate is green (last anchor) and wraps the gate and its control in `tools/heavy_lock.py run --weight
W` itself (second anchor): weight 2 for a ticket that needs `quiet-window`, else 1.

**`tools/f17_battery.py`** (standard library). Every child starts through one injectable function `runner(argv) ->
(exit, output)`; the free space is read through a second injectable function `free_bytes(path) -> int`, by default
`st = os.statvfs(path)` and `st.f_bavail * st.f_frsize`; the working directory is the repository root.
- `check --phase f17 --out DIR [--drop-gate GATE] [--args-check PATH] [--base DIR] [--keys-dir KDIR]` (default `PATH`
  `build/f16-writer/tests/launch_args_check`, the file `{ARGS}` resolves to; default base `build`; default `KDIR`
  `tools/f17_keys`, the folder `plan` of ticket 09a reads; a test passes its own so that the variants are typed, not those
  registered at the time it runs). In this order, every
  child's output copied to standard output; a problem is counted and the next step still runs:
  1. `[python3, -I, tools/phase_status.py, manifest, --phase, f17, --out, DIR/manifest.json]` (exit 0 required).
  2. With `--drop-gate GATE`: the rows whose `gate` is `GATE` are removed from `DIR/manifest.json` (rewritten in place,
     the other rows unchanged); no such row → exit 2.
  3. `[…, phase_status.py, check-manifest, --phase, f17, DIR/manifest.json, --argv-json, DIR/argv.json]`; a non-zero exit
     is one problem per printed line.
  4. The variants: `""` and every suffix after `@` of a key name in `f17_registry.load(KDIR)` (today
     `apple9`, `temporal`, `apple9-budget`; the list is computed, not typed). Per variant `[python3, -I,
     tools/f17_check.py, plan, --keys-dir, KDIR, (--variant, V,) --argv-json, DIR/keys<-V>.json]`; its last line `TOTAL BYTES <n>` is summed;
     a non-zero exit is a problem.
  5. `[PATH, <file>]` for `DIR/argv.json` and every keys file; a non-zero exit is a problem (the checker prints the
     refused entries).
  6. `[…, phase_status.py, pending, --phase, f17]` and `[…, check-thresholds, --phase, f17, tools/f17_thresholds.json]`; a
     non-zero exit is a problem each.
  7. Time: `time: <s> s of timeouts over <n> rows (<m> rows without a timeout counted at 600 s)`, the sum over the rows
     of `timeout` (first anchor) times 2 (the gate and its control each get the timeout); a row without the key `timeout`
     (ticket 00b omits it) counts 600 s and is one of the `<m>`.
  8. Disk, two terms and the free space: `<a>` the sum of step 4, `<b>` the
     sum of the `bytes` of the entries of the list `files` of `<base>/f17-baseline/MANIFEST.json` (ticket 01's schema
     `{"schema": "phos.f17-baseline.v1", "commit", "paths", "files": [{"path", "bytes", "sha256"}]}`) whose `path` starts
     with one of
     `f17-baseline/apple9/`, `f17-baseline/f15-check/`, `f17-baseline/f16-check/`,
     `f17-baseline/f16-check-apple9/`, `f17-baseline/exact/`, `f17-baseline/exact-apple9/` (the folders gates CHN-1,
     CHN-4a and CHN-4c to CHN-4f capture again; a missing manifest file is the line `disk: no baseline manifest` and a
     problem), `<f>` = `free_bytes(<base>)`. The line reads `disk: captures <a> bytes, corpus reruns <b> bytes, free <f>
     bytes`, and `a + b > f` is the problem line `disk: need <a+b>, free <f>`. No term for the F13/F14 corpus: decision
     D21 removed its leg (gate CHN-4b) and ticket 01 freezes no `f13-corpus` folder. Then one line
     `stale: <n> folders, <bytes> bytes` for the folders under `<base>` whose name holds `.stale-` (the runner moves a
     non-empty output folder aside and deletes nothing: they are listed so that the orchestrator can decide).
  Last line `battery check: <rows> rows, <p> problems` (`<rows>` = the rows of `DIR/manifest.json` after step 2); exit 0
  when `p` is 0, else 1.
- `run --manifest FILE --out DIR [--gates GDIR] [--from ROW] [--only GATE]... [--quiet-window] [--keep-going]`. `GDIR` is
  the folder of the gate records, default `build/f17-gates` (the folder the gate runner of ticket 00b writes); every test
  passes `--gates <tmp>/gates` and no test writes under the real `build/f17-gates` (review 95b-r4, M1: the suite runs in
  the final battery after the gates and would replace their records). The manifest is read
  once (review finding 95b/m1): on the first run into `DIR` it is copied to `DIR/manifest.json` and its sha256 is written
  into `battery.json` (`manifest_sha256`); a later run into the same `DIR` (resume, pass 2) refuses a `FILE` whose sha256
  differs, with `manifest changed: <recorded> != <given>` and exit 2, and reads the copy. Rows in manifest order.
  Without `--quiet-window` only the rows whose `needs` does not hold `quiet-window`; with it only the rows that do (the
  orchestrator starts that pass when the machine is quiet; nothing else in the manifest waits for it). `H` =
  `git rev-parse HEAD`, read once per run through the injectable runner. For each selected row: when `DIR/battery.json`
  records it `green` for the commit `H` it is skipped (`skip <gate>`); otherwise the driver notes the time `t0`, starts
  exactly `row["run"]` — never wrapped in a lock tool, never with another working directory — and then reads
  `GDIR/<ticket>/<gate>/result.json`. The row's status is that file's `status` only when the file exists, its
  `head` equals `H` and its modification time is not before `t0`; otherwise `error` with the reason `no result`,
  `stale result, head <h>` or `result older than the row`. A `green` file beside a non-zero exit of the child is
  `error` with the reason `green result, exit <n>` (the gate runner exits 0 only when green).
  One line per row: `<status> <gate> (ticket <T>) <seconds> s`, followed by `  reason: <reason>` for `error`; the record
  `DIR/battery.json` is rewritten after every row: `{"schema": "phos.f17-battery.v1", "commit", "manifest_sha256",
  "rows": [{"row", "ticket", "gate", "status", "reason", "exit", "seconds", "commit"}]}`. A row that is not `green`
  stops the run unless `--keep-going`. Last line `BATTERY GREEN <n> rows`,
  `BATTERY RED <k> of <n> rows` (exit 1) or, when it stopped early, `BATTERY STOPPED at <gate>: <status>` (exit 1).
  `--from ROW` starts at the row whose `row` field is `ROW` (counted from 0, ticket 00b); `--only` restricts to the named gates.
- `status --out DIR`: the table of `battery.json` (row, ticket, gate, status, seconds), no process.
- Exit 2 for a usage error or an unreadable manifest.

**Locks (review finding 95/M6), as they are.** Every row runs under `tools/heavy_lock.py run --weight 1`, or weight 2 for
the tickets that need `quiet-window`; an application command inside a weight-1 row is prefixed with `tools/gpu_lock.py`;
a runner command takes the GPU lock itself. A weight-1 row occupies one of the two heavy slots, so one build may run
beside a correctness row; under weight 2 nothing else runs. The driver adds nothing to this: it holds no lock, so a
holder never acquires again.

## Steps
### Step 1 — Stub and tests
- **Do:** Write `tools/f17_battery.py` as a stub: the three commands accept their options, start no child, write nothing,
  print nothing and exit 0. Write `tools/test_f17_battery.py` with the thirteen tests of the JSON block. Each builds a
  temporary folder with a typed manifest of three rows in the row format of ticket 00b (`row` 0, 1, 2; tickets `07b`,
  `90`, `93`; gates `CHN-1`, `CHN-5`, `CST-1`; `timeout` 600 and 1200 on the first two, and the third with
  `"needs": ["quiet-window"]` and neither `expect_regex` nor `timeout`, the keys ticket 00b omits when the gate has none;
  test 5 replaces it with its own three rows without `needs`, tickets `07b`, `90`,
  `90`, gates `CHN-1`, `CHN-5`, `CHN-4c`, the second ending red, because the shared rows never run the third after the
  second in one pass: review 95b-r3, M1), a fake child runner that records every argv, writes under `<tmp>/gates`, answers `git rev-parse HEAD` with
  a typed commit, returns typed exits and writes typed `result.json` files (and, for the stale-file test, a typed
  `gates.json`). The five `check` tests (tests 1 to 4 and 13) share one fixture (minor-pass check M4): every call passes
  `--base <tmp>/build` and `--keys-dir <tmp>/keys` and injects `free_bytes` returning `10**12`; `<tmp>/keys/k.py` holds
  `KEYS = {"k": {}, "k@apple9": {}, "k@temporal": {}}` (variants `""`, `apple9`, `temporal`) and the fake runner answers
  `plan` without `--variant` with the last line `TOTAL BYTES 100`, with `--variant apple9` with `TOTAL BYTES 200` and with
  `--variant temporal` with `TOTAL BYTES 50` (`python3 -I -c "print(100+200+50)"` → `350`);
  `<tmp>/build/f17-baseline/MANIFEST.json` is `{"schema": "phos.f17-baseline.v1", "commit": "<typed>", "paths": [],
  "files": [{"path": "f17-base/phosphor", "bytes": 5000, "sha256": "<64 zeros>"}, {"path": "f17-baseline/exact/a.pfm",
  "bytes": 1000, "sha256": "<64 zeros>"}]}` (only the second entry lies under a prefix of step 8). The fake `manifest` writes the
  typed rows to its `--out` file; the fake `check-manifest` reads the manifest file it is given and, when no row has gate
  `CHN-1`, prints `uncovered: CHN-1 (ticket 07b): no row` and exits 1, else exits 0; the fake checker, `pending` and
  `check-thresholds` exit 0. Test 2 changes only the checker (exit 1 on `DIR/argv.json`, 0 on the three keys files);
  test 13 changes only the exit of the fake `pending` and the free space. Expected over this fixture: test 1
  (`--drop-gate CHN-1`) exit 1 with `battery check: 2 rows, 1 problems`; test 2 exit 1 with `battery check: 3 rows, 1
  problems`; tests 3 and 4 exit 0 with `disk: captures 350 bytes, corpus reruns 1000 bytes, free 1000000000000 bytes`, no
  `disk: need` line and `battery check: 3 rows, 0 problems`, and test 4 with the line `time: 4800 s of timeouts over 3
  rows (1 rows without a timeout counted at 600 s)` (`python3 -I -c "print((600+1200+600)*2, (600+1200+0)*2)"` → `4800
  3600`, the second the mutant's); test 13 as its JSON entry
  (`python3 -I -c "a=100+200+50; b=1000; o=5000; f=10**12; print(a, b, a+b, a+b-1, a+b+o, f, a+b>f)"`
  → `350 1000 1350 1349 6350 1000000000000 False`; the problem counts of tests 1 to 3 and 13 and of their mutants were
  replayed on a stdlib model of steps 1 to 8 on 2026-12-18 with a third disk term; decision D21 removed that term,
  which changes the disk numbers and, since each case keeps its relation between need and free, no problem count; without the baseline manifest a correct `check` ends test 2 with `3 rows, 2
  problems`). Last line `OK` or `FAILED <n>`. Register with
  `f17_add_python(95b stdlib tools/test_f17_battery.py)` in `tests/f17/95b.cmake` (ctest `f17_95b_python`).
- **Red:** `{PY} tools/test_f17_battery.py` ends with `FAILED 13`: the stub starts no child, prints no line and exits 0
  where 1 is expected, and writes no `battery.json`.
- **Green:** after step 3.
- **Stop if:** a test passes against the stub.

### Step 2 — `check`
- **Do:** Write the eight steps of `check`.
- **Green:** tests 1 to 4 and test 13 pass.
- **Stop if:** `tools/phase_status.py` prints other line prefixes than the ones Contracts quotes from ticket 00b.

### Step 3 — `run` and `status`
- **Do:** Write the two commands.
- **Green:** `{PY} tools/test_f17_battery.py` prints `OK` (13 tests).
- **Stop if:** a row of a real manifest has no `run` list (ticket 00b changed its row format: report).

### Step 4 — Dry use on the tickets
- **Do:** `{PY} tools/f17_battery.py check --phase f17 --out build/f17-battery/preflight`.
- **Green:** the command ends with a line `battery check: <rows> rows, <p> problems`; before the last ticket of the
  phase is merged `p` is above 0 (uncovered gates, keys of tickets not merged): the lines are quoted in the report, none
  is fixed here.
- **Stop if:** the command ends without that last line.

## Done when
ctest `f17_95b_python` passes (`{PY} tools/test_f17_battery.py` → `OK`, 13 tests) and the dry use of step 4 ends with its
summary line (writer, L1). No GPU process starts in this ticket.

## Out of scope
Running the battery and the triage of its results (ticket 95). The manifest, the states and the threshold file (ticket
00b). The gate runner (existing `tools/f16_gates.py`). Deleting anything, a stale folder included.

## Cold-read answer key
- Files touched: the three files of `owns`.
- First red test: `test_95b_check_reports_a_dropped_row_through_the_manifest_tool`, failing by value against the stub
  (exit 0, expected 1); the script ends with `FAILED 13`.
- Command that proves the ticket is written: `{PY} tools/test_f17_battery.py` printing `OK`.
- What gate CHN-9 calls: `check`; what runs the battery: `run`, which is never a row of the manifest.
- Where the status of a row comes from: `build/f17-gates/<ticket>/<gate>/result.json`, written by the gate runner, accepted
  only with the current `head`, newer than the start of the row and beside exit 0; never `gates.json`.
- Which lock the driver takes: none.
- Stops: a test green against the stub; changed line prefixes or row format of ticket 00b; a check without its last line.
