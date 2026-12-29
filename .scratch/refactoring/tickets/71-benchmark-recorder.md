```json plan-ticket
{
 "id": "71",
 "title": "BenchmarkRecorder: one start of the measurement, one owner of the samples",
 "epic": "R4",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"report counters and images of the parent are the before image"},
  {"id":"33","why":"it fixes the exit status of failed report writes in finishBenchmark, which this ticket moves"}
 ],
 "needs": ["owner","gpu-window"],
 "decisions": ["D01"],
 "lane": "engine-orchestration",
 "owns": ["src/diagnostics/benchmark_recorder.h","src/diagnostics/benchmark_recorder.cpp","src/app/engine.h","src/app/engine.cpp","CMakeLists.txt","tests/test_benchmark_recorder.cpp","tests/CMakeLists.txt","tests/test_visibility_feature_union.cpp","tests/test_blend_gate.cpp","tests/test_transparent_order_icb.cpp"],
 "shares": ["src/app/engine.h","src/app/engine.cpp","CMakeLists.txt","tests/CMakeLists.txt","tests/test_visibility_feature_union.cpp","tests/test_blend_gate.cpp","tests/test_transparent_order_icb.cpp"],
 "size_waiver": "ten files: three are existing tests that name the moved fields as text and change by one expression each; leaving them out would leave the suite red",
 "anchors": [
  {"file":"src/app/engine.cpp","find":"if (options_.warmup == 0 && !denoisedFixture_) {","why":"first copy of the measurement start"},
  {"file":"src/app/engine.cpp","find":"if (presentedFrames_ == options_.warmup) {","why":"second copy, the only one that reserves samples_ and trace_"},
  {"file":"src/app/engine.cpp","find":"measureFirstFrame_=frame.index;measureLastFrame_=frame.index+options_.frames-1;","why":"third copy, for the denoiser fixture"},
  {"file":"src/app/engine.cpp","find":"void Engine::finishBenchmark() {","why":"339 lines that mix samples, module reports and printing"},
  {"file":"tests/test_visibility_feature_union.cpp","find":"pipelineStatsAtStart_=pipelines_->stats();overflowSkipAtStart_=overflowSkipCounters();\") == 3u","why":"the pin that fixes the three copies"}
 ],
 "tests": [
  {"id":"rf.71.reserve","level":"L1","mutant":"remove samples_.reserve from BenchmarkRecorder::begin(): adding the requested frames moves the data pointer"},
  {"id":"rf.71.window","level":"L1","mutant":"set the last measured frame to first + frames: a run of 10 frames reports 11 as measured"},
  {"id":"rf.71.partial","level":"L1","mutant":"compare the per-pass count with 0 instead of the measured frames: a restart in the middle gives no warning"}
 ],
 "gates": [
  {"id":"RF71-1","level":"L2","metric":"differences in the report values and stdout lines, times excluded, against the parent revision over the case list of ticket 07","threshold":"0","control":"the same comparison with --frames 9 instead of 8 must differ"},
  {"id":"RF71-2","level":"L2","metric":"gpu_allocations of the measured frames","threshold":"0","control":"a single --capture-linear frame that grows its readback inside the measured frames must report at least 1"}
 ],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | certainty |
|---|---|---|---|---|
| L01-07 | S3 | P2 | bugfix (step 1) | deduced from source |
| L01-06 | S4, lowered from S3 | P3 | contract addition: one warning (step 2) | deduced from source |
| L01-08, recorder part | S3 | P2 | behaviour-preserving (steps 2, 3) | fields counted |

L01-06 was overstated: the report already gives, per pass, the number of frames summarised (`PassReport::frames`, `src/diagnostics/bench_report.h:76`, written as `frames`). What is missing is a visible sign that it is lower than the measured frames.

## Objective
The samples of a run have one owner, started in one place with the same reservations, and a partial per-pass measurement is announced.

## Evidence
- The start of the measurement is written three times: `Engine::run` (`src/app/engine.cpp:657-667`), `recordBenchmarkFrame` (875-888) and the fixture branch of `frame` (2031-2039). Only the second reserves `samples_` (880) and `trace_` (884).
- Counterexample: `--warmup 0`. The two vectors grow during the measured frames, after `heapUsage` took its base (666), so `cpu_heap_blocks_delta` and `cpu_heap_bytes_delta` include the recorder itself.
- `buildFrameGraph` reconfigures `passTimings_` and clears `passMeasureStarted_` on each compile (2929-2932), so a compile inside the measured frames restarts the per-pass statistics. The behaviour is tested on purpose (`tests/test_pass_timings.cpp:261`). No line or log says it.
- 38 of the 190 fields of `Engine` belong to this owner; `finishBenchmark` (937-1275) has cyclomatic complexity 94.

## Contracts
- The report schema, its key names and the stdout lines `BENCH`, `SCENE`, `SWITCH`, `RT` stay equal. `tools/perf_table.py` and the batteries read them.
- No allocation during the measured frames (rule O7).
- GPU times of a frame are attached after its slot has completed, never by waiting.
- `passTimings_` also feeds the panel and the overlay in interactive runs: the recorder exists without `--frames`.

## Solution
- Portable class `BenchmarkRecorder` in `src/diagnostics`. It owns `samples_`, `trace_`, `sceneSamples_`, `meshletSamples_`, `f16Memory_`, `passTimings_`, the first and last measured frame, the frame flags and the values at start.
- `begin(firstFrame, StartValues)` is the only start. `StartValues` holds the allocations, command buffer rebuilds, pipeline and overflow counters and heap use that the engine reads from its modules just before the call.
- `finishBenchmark` becomes: recorder closes the samples; `Engine::fillModuleReport(report)` copies the module values; a free function prints the lines from the filled report.
- At the end of the run, if a pass has fewer valid frames than were measured because of a restart, one `LOG_WARN` gives both numbers.
- `timestamps_` stays in the engine: it is a Metal object owned with the executor.
- Rejected: a new report field for the restarts. `passes[].frames` against `frames` already carries the information.
- Rejected: always declaring the capture passes to avoid the recompile (L01-06, option B). It changes the measured frames of every run that captures.

## Removable
Two of three copies of the start (about 20 lines) and one behaviour that differs. The rest moves: this ticket does not shrink the code by itself.

## Callers, dependencies, risks
- `sceneSamples_.structureChanges` is also written by the F16 lane and read by the UI (`drawUi`, 2446). It gets one accessor.
- Three tests pin the moved names as text. The pin `== 3u` (`tests/test_visibility_feature_union.cpp:1379`) becomes a behaviour test of `begin()`.
- Risk: the order of `heapUsage` and the reservations. The base value is read after the reservations, as in the second copy.
- Starts after the F17 tickets that own `engine.cpp` (D01). Ticket 44 removes `reacquireFulls_`; it is not moved here.

## Metrics
- Initial: 3 starts, 190 fields in `Engine`. Target: 1 start, at least 30 fields fewer in `Engine`.
- `./phosphor quality diff --base <sha>`; `grep -c "beginGpuTimeCapture" src/app/engine.cpp` from 3 to 1.

## Steps
### Step 1 — One start
- **Do:** create the class with `begin()` that sets the window and reserves the scene and meshlet samples only, as the first and third copies do. Test: after `begin(first, 10 frames)` adding 10 samples and 10 trace rows never moves the data.
- **Red:** `samples_` and `trace_` reallocate.
- **Green:** all vectors are reserved, the three call sites call `begin()`, `./build/linux/tests/phosphor_tests -tc="RF 71:*"` passes.
- **Stop if:** the fixture branch needs a base taken at a different moment than the two others.
### Step 2 — Move the samples and announce partial statistics
- **Do:** move the fields listed above; adapt the three text pins in the same commit; add the comparison between valid and measured frames.
- **Red:** `rf.71.partial` with a `configure()` after 4 of 10 frames expects the pair 6 of 10 and the stub returns nothing.
- **Green:** the suite passes and `metal_syntax_check` exits 0.
- **Stop if:** a moved field is written by a module other than the engine and the F16 lane.
### Step 3 — Split the end of the run
- **Do:** separate `fillModuleReport` and the printing. Characterisation test: the lines printed from a filled `BenchReport` equal the text recorded before the split.
- **Green:** RF71-1 is 0.
- **Stop if:** a line needs a value that is not in `BenchReport`: add it to the function's arguments, not to the schema.

## Verification
- Regression: `tests/test_bench_report.cpp`, `test_pass_timings.cpp`, `test_frame_trace.cpp` unchanged.
- Formal: not applicable; the property is a capacity, tested for the three starts.
- Device (coordinator): RF71-1 and RF71-2; one run with `--warmup 0` where the heap delta may only fall.

## Done when
1. `ctest --test-dir build/linux -R phosphor_tests` passes and `metal_syntax_check` exits 0.
2. The two gates are recorded.

## Rollback
Steps revert in reverse order. Ticket 72 builds on step 2 and must be reverted first.

## Out of scope
- Captures and self checks: 72. Non-finite values in the JSON: 47. Module interface for bench counters: not promoted.

## Cold-read answer key
- Files touched: the ten files of `owns`.
- First red test: `rf.71.reserve` fails because `begin()` reserves neither `samples_` nor `trace_`.
- Command that proves the ticket is written: `./build/linux/tests/phosphor_tests -tc="RF 71:*"`.
- Stops: a different base for the fixture; a hidden writer of a moved field; a printed value outside the report.
