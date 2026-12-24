```json plan-ticket
{
 "id": "47",
 "title": "The report writes null for a value that is not finite",
 "epic": "R2",
 "kind": "contract",
 "roadmap": [],
 "blocked_by": [
  {"id":"47a","why":"the performance history would hide a null: it must refuse it before the report can contain one"}
 ],
 "needs": ["owner"],
 "decisions": ["D16"],
 "lane": "options-and-report",
 "owns": ["src/diagnostics/bench_report.cpp","src/diagnostics/bench_report.h","tests/test_bench_report.cpp"],
 "shares": ["src/diagnostics/bench_report.cpp","src/diagnostics/bench_report.h"],
 "anchors": [
  {"file":"src/diagnostics/bench_report.cpp","find":"float finiteOrZero(float v)","why":"turns NaN and infinity into a plausible zero"},
  {"file":"src/diagnostics/bench_report.cpp","find":"auto num = [](float v) { return std::to_string(v); };","why":"writes nan, which is not JSON"},
  {"file":"tests/test_bench_report.cpp","find":"F9 RT report keeps JSON valid for non-finite diagnostic samples","why":"the test that fixes the value 0 today"}
 ],
 "tests": [
  {"id":"rf.47.null","level":"L1","mutant":"return \"0.0000\" for a non-finite value in jsonFloat: the rt fields compare equal to 0 instead of null"},
  {"id":"rf.47.valid","level":"L1","mutant":"write rendering.exposure_last with std::to_string again: a NaN exposure makes the document unparsable"},
  {"id":"rf.47.digits","level":"L1","mutant":"use six digits in summaryToJson: the summary of finite values differs from the frozen text"}
 ],
 "gates": [],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | certainty |
|---|---|---|---|---|
| L02-07 | S3 | P2 | contract change (value of a field) and bugfix (invalid document) | read from source; that a real run produces such a value is a hypothesis |

## Objective
The report is valid JSON for every input, and a reader can tell "not measurable" from zero.

## Evidence
- `src/diagnostics/bench_report.cpp:38` `finiteOrZero` maps NaN and infinity to 0. It is used by every timing summary (44-45) and by the RT proxy metrics (108-112). An infinite proxy error is written as `0.000000`, the best possible value.
- The same file writes other floats without a guard: `exposure_last` (427), `display_headroom_last` and `display_potential_headroom` (428-429), `mip_bias_last` (454), all floats of the `post` object (271) and `fps` (309). `std::to_string(NaN)` gives `nan`: the whole document no longer parses.
- `tests/test_bench_report.cpp:104-121` fixes the value 0 for the RT fields. Its title asks only for valid JSON.

## Contracts
- The text of every finite value stays byte-identical, including the number of digits: four in summaries, six elsewhere, two for `fps`.
- Key names, order and `schema_version` do not change. Readers check minimum versions, and four tests fix the number 14, which belongs to the F17 `post` object.
- A field that is `null` means "computed and not finite". A metric that was not measured stays absent, as today.

## Solution
One function in the anonymous namespace: `std::string jsonFloat(float v, int digits)` returns `null` when `!std::isfinite(v)`, otherwise the `%.*f` text. `summaryToJson`, the RT fields, the `rendering` floats, `fps` and the `num` lambda of `postToJson` use it. `finiteOrZero` disappears. Document the meaning of `null` next to `BENCH_REPORT_SCHEMA_VERSION`.
`std::to_string(float)` is specified as `%f`, so `digits = 6` reproduces it.
Rejected: building the document with `nlohmann::json`. It would remove much more code, but it changes the digits of every float and the order of the keys; that is a different ticket with a different proof.
Rejected: omitting the field. Readers that use `get(key, 0)` would read zero again.

## Removable
`finiteOrZero`, the local `num` lambda and the fixed 192-byte buffer of `summaryToJson`.

## Callers, dependencies, risks
- Python readers get `None`. Arithmetic on it raises `TypeError`, which is the wanted loud failure. `run_tool` of `tools/capture_run.py` already turns that error into an invalid run of the decal and blend ray checks.
- `tools/perf_record.sh:76` selects the values different from `null`, so a mean of runs would silently use fewer runs: 47a corrects it first. `tools/scenario_table.py:58-60` would fall back from `gpu_frame_span_ms` to `gpu_ms`: 50 deletes that file. If D12 keeps the optimiser, `load_reports` must refuse a `null` before this ticket is merged.
- `bench_report.cpp` is also changed by F17 report tickets: rebase, do not regenerate.

## Metrics
- Float fields that can write an invalid document: 5 forms (`rendering` four, `post` one) plus `fps` → 0. Fields that write a false zero: 6 per summary and 5 RT fields → 0.

## Steps
### Step 1 — Freeze the finite text
- **Do:** add `TEST_CASE("RF 47: finite values keep their text")`: a report with fixed finite values in a summary, in `rt`, `rendering` and `post`; compare the complete text with a literal taken from the current code.
- **Red:** change one digit count locally and see the test fail, then restore it.
- **Green:** the test passes on the unchanged source.
- **Stop if:** the text differs between the Linux and the macOS build: report it, because the contract would then depend on the platform.
### Step 2 — One formatter
- **Do:** change the existing non-finite test to expect `is_null()` for its eight fields; add cases with NaN and both infinities for `exposure`, `headroom`, `potentialHeadroom`, `mipBias`, `fps` and one `post` float, each parsed with `nlohmann::json`. Then add `jsonFloat` and use it.
- **Red:** `rf.47.null` reports 0 instead of null; `rf.47.valid` reports that parsing throws.
- **Green:** both pass and the test of step 1 is unchanged.
- **Stop if:** a runner test with a report produced by the engine code expects the zero.

## Verification
- CPU: the three tests and the complete suite; the Python tests of the runners in `tools` (`python3 -m unittest discover -s tools -p "test_*.py"`).
- Formal: not needed. The domain has two classes, finite and not finite, both tested for each writer.
- Device: none. A real non-finite value has not been observed.

## Done when
1. `ctest --test-dir build/linux -R phosphor_tests` reports 0 failures.
2. `rg -n "finiteOrZero" src` finds nothing, and no float of `bench_report.cpp` is written with `std::to_string`.
3. D16 is decided by the owner. Until then the current conversion stays; if it is declined, this ticket and 47a are closed as declined.

## Rollback
Revert the commit of step 2; the frozen text of step 1 can stay.

## Out of scope
- `tools/perf_record.sh`: 47a. `tools/scenario_table.py`: removed by 50.
- Detecting why a metric is not finite: the producer of the metric. Failure of the write itself: 33.

## Cold-read answer key
- Files touched: the three files of `owns`.
- First red test: `rf.47.null` fails because `blas_build_ms` is 0.
- Command that proves the ticket is written: `ctest --test-dir build/linux -R phosphor_tests`.
- Stops: platform-dependent text; a runner that expects the zero.
