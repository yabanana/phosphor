```json plan-ticket
{
 "id": "47a",
 "title": "The performance history refuses a null metric instead of hiding it",
 "epic": "R2",
 "kind": "runner",
 "roadmap": [],
 "blocked_by": [],
 "needs": [],
 "decisions": [],
 "lane": "options-and-report",
 "owns": ["tools/perf_record.sh","tools/test_perf_record.py"],
 "shares": [],
 "anchors": [
  {"file":"tools/perf_record.sh","find":"def trio(","why":"drops null values before the mean"}
 ],
 "tests": [
  {"id":"rf.47a.record","level":"L1","mutant":"remove the null check before the first append: perf-history.csv gets a row whose gpu_mean uses two of three runs"},
  {"id":"rf.47a.absent","level":"L1","mutant":"treat an absent gpu_pass_sum_ms as null: a schema v1 report without that key is refused"}
 ],
 "gates": [],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | certainty |
|---|---|---|---|---|
| L02-07 (one reader) | S3 | P1: prerequisite of 47 | bugfix, no effect on today's reports | reproduced with fabricated reports, no renderer |

## Objective
A report whose metric is `null` stops `perf_record.sh` with the name of the file and of the field, and no row is computed from fewer runs than it declares.

## Evidence
- `tools/perf_record.sh:76` (`trio`) keeps only the values different from `null`. Reproduced with a stub application and three runs, the second with `gpu_ms.mean = null`: a row with `runs = 3` and a mean of two values is appended to `perf-history.csv`.
- In the same trial the pass query then failed with `null (null) and number (...) cannot be subtracted`, exit 5. The wrong row was already in the file. With `null` only in the frame metrics nothing fails: no pass value is involved.

## Contracts
- Absent and `null` are different. A schema v1 report has no `gpu_pass_sum_ms`: its cells stay empty.
- CSV headers, columns and digits do not change for reports without `null`.

## Solution
Before the first append of a bench and configuration, one `jq` query over its reports looks at `frame_ms`, `cpu_ms`, `gpu_ms`, `gpu_pass_sum_ms` and the `gpu_ms` of each pass, selects objects, and lists the entries whose value is `null`. If any exists, print `error: <file>: <field> is null` and exit 1.

Rejected: writing an empty cell. It already means "not reported by this version".

## Removable
Nothing. One check is added because it changes an outcome.

## Callers, dependencies, risks
- `perf_record.sh` is started by hand. `perf_table.py` reads the CSV and sees no new form.
- Rows of benches recorded before the failing one stay in the history. The message must say which bench stopped.
- Today the engine writes 0 and never `null`, so this ticket can be merged before the decision on D16. Ticket 47 waits for it. If D16 is declined, neither is needed.

## Metrics
- Rows computed from fewer runs than declared, in the three test cases: 1 → 0. Output for reports without `null`: 0 changed bytes, dates excluded.

## Steps
### Step 1 — Performance history
- **Do:** create `tools/test_perf_record.py` (`unittest`, standard library, skipped without `jq` or `bash`). In a temporary directory put executables named `git`, `sysctl`, `sw_vers`, `pmset` and `stat` first in `PATH`, and a stub `phosphor` that writes a fabricated report to the path after `--report`. Cases: all finite; second run with `null`; no `gpu_pass_sum_ms`. Then add the query.
- **Red:** `rf.47a.record` finds one data row in `perf-history.csv` instead of none.
- **Green:** exit 1, message with the file and the field, headers only; the two other cases record all 16 rows.
- **Stop if:** the stub `git` is not used: the script would write into the real `docs`. The test asserts that the root is the temporary directory before it runs the script.

## Verification
- CPU only: no renderer, no GPU, no write outside the temporary directory.
- Formal: not needed; three classes per field (number, `null`, absent), all tested.

## Done when
1. `python3 -I tools/test_perf_record.py` reports 0 failures and 0 skipped tests on the development machine.
2. `bash -n tools/perf_record.sh` exits 0.

## Rollback
Revert the commit. Revert 47 first if it is already integrated.

## Out of scope
- Writing `null` in the report: 47. `tools/scenario_table.py`: deleted by 50. Other readers: arithmetic on `None` raises an error there. Registering the test in CTest: 98, with the other unregistered runner tests.

## Cold-read answer key
- Files touched: the two files of `owns`.
- First red test: `rf.47a.record` finds a row computed from two of three runs.
- Command that proves the ticket is written: `python3 -I tools/test_perf_record.py`.
- Stops: a stub that is not used.
