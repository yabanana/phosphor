```json plan-ticket
{
 "id": "33",
 "title": "A requested output file exists and is complete, or the run exits 1",
 "epic": "R1",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "options-and-report",
 "owns": ["src/core/write_text_file.h","src/app/engine.cpp","src/app/engine.h","tests/test_write_text_file.cpp","tests/CMakeLists.txt"],
 "shares": ["src/app/engine.cpp","src/app/engine.h","tests/CMakeLists.txt"],
 "anchors": [
  {"file":"src/app/engine.cpp","find":"LOG_ERROR(\"No frame captured\");","why":"a missing capture that leaves exit 0"},
  {"file":"src/app/engine.cpp","find":"out << reportToJson(report);","why":"the report writer"},
  {"file":"src/app/engine.cpp","find":"frames << passTimings_.framesCsv();","why":"the per-frame CSV writer"},
  {"file":"src/app/engine.cpp","find":"out << dumpGraphviz(frameGraph_, graphExecutor_->compiled());","why":"the graph dump writer"},
  {"file":"src/app/engine.cpp","find":"out << matclass::serialize(manifest);","why":"the class manifest writer"},
  {"file":"src/platform/metal/frame_capture.cpp","find":"void FrameCapture::prepare(u32 width, u32 height) {","why":"replaces the read-back buffer on a resize, also after the capture"}
 ],
 "tests": [
  {"id":"rf.33.short_write","level":"L1","mutant":"test the stream before close() in writeTextFile: with the file size limit the function returns true for a truncated file"},
  {"id":"rf.33.missing_directory","level":"L1","mutant":"return true unconditionally from writeTextFile: the missing directory is reported as written"}
 ],
 "gates": [
  {"id":"RF33-1","level":"L2","metric":"exit status of a two-frame run whose --report path lies in a missing directory","threshold":"exit 1 and one ERROR line with the path","control":"the same run with an existing directory: exit 0 and a JSON document that parses"},
  {"id":"RF33-2","level":"L2","metric":"PNG of an interactive --capture run resized after its first frame, compared with the PNG of the same run without a resize","threshold":"0 different pixels","control":"the base binary: the PNG has the new size or no captured content"}
 ],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | certainty |
|---|---|---|---|---|
| L02-03 | S2 | P1 | bugfix | stream behaviour measured with a file size limit; exit status read from source |
| L01-02 | S2 | P1 | bugfix | read from source |
| L01-12 | S4 | P1, same fix | bugfix | read from source |

## Objective
When the application exits 0, every output file requested on the command line exists and holds its complete content.

## Evidence
- `src/app/engine.cpp:1137-1139` (`--report-frames`), `1266-1268` (`--frame-trace`), `1271-1273` (`--report`), `2960-2963` (`--dump-graph`): the stream is tested while the data may still be in its buffer. Even a detected failure only logs; `exitCode_` stays 0.
- Counterexample, isolated program with `RLIMIT_FSIZE` 4096: a 6000-byte insertion leaves 4096 bytes on disk and `operator!` returns false; after `flush()` it returns true.
- `engine.cpp:1975-1979` (`--export-class-manifest`) flushes, then only logs. `engine.cpp:2315-2323` (metadata of `--capture-sequence`) sets the exit status but tests before the flush.
- `engine.cpp:803-804`: "No frame captured" leaves exit 0. `engine.cpp:1136`: `--report-frames` with `--no-gpu-timing` writes nothing and says nothing. Without `--frames` the three report files are never written, because `finishBenchmark` does not run (`engine.cpp:755-757`).
- L01-02: without `--frames` the first frame is captured (`engine.cpp:1897-1898`) and written at exit (799-802). A resize rebuilds the graph and calls `capture_->prepare` (2824), which releases the buffer that holds the pixels (`src/platform/metal/frame_capture.cpp:16-26`). The PNG is then an empty image, exit 0.

## Contracts
- File formats and contents do not change. `writePng` and `writeHarvest` already set exit 1.
- Files are written after the measured frames. No write and no `waitIdle` may enter a measured frame.
- `--capture-sequence` captures many frames, so its buffer must follow the drawable size.

## Solution
- One inline function in `src/core/write_text_file.h`, `[[nodiscard]] bool writeTextFile(const std::filesystem::path&, std::string_view)`: open binary with truncation, write, `close()`, return whether the stream is good.
- `void Engine::writeOutput(const std::string& path, std::string_view text)`: calls it; on failure logs `Failed to write <path>` and sets `exitCode_ = 1`. All six writers use it.
- At the end of `Engine::run`: `--capture` without a captured frame, `--report-frames` without GPU timing, and any of the three report paths without `--frames` log the option name and set exit 1.
- The call of `prepare` gets the condition `!captured_ || !options_.captureSequence.empty()`. After a single capture the buffer keeps its pixels and size; the pass then only copies one texel into the scratch buffer, as it does today.
- Rejected: writing the PNG in the frame that captures it (L01-02, option A). It adds `waitIdle` and PNG compression to the last measured frame and changes the CPU time of every benchmark with `--capture`.
- Rejected: temporary file plus rename. No reader opens these files during a run.

## Removable
Six copies of the open, insert and test sequence. No state and no type is added.

## Callers, dependencies, risks
- Runners that read these files already need them. In 568 distinct recorded command lines `--report` occurs 476 times, always with `--frames`; `--report-frames` never occurs.
- `--debug-hot-reload` reads `capture_->pixels()` with the width and height of the same object: still consistent.
- The import `Capture readback` is declared with `readbackSize()` after a resize: it stays the size of the kept buffer. Check that the pass declares no larger range.
- `engine.cpp` is shared with many tickets; 71 and 72 later move these calls and must keep the function.

## Metrics
- Writers whose failure leaves exit 0: 5 of 6 (all but the sequence metadata) → 0. Requested files silently absent: 3 cases → 0.

## Steps
### Step 1 — Checked writer
- **Do:** add the header with a stub that returns true and `tests/test_write_text_file.cpp`: missing directory; complete file; POSIX file size limit with `SIGXFSZ` ignored, restored at the end of the test.
- **Red:** `rf.33.short_write` and `rf.33.missing_directory` report true instead of false.
- **Green:** `phosphor_tests -tc="RF 33:*"` passes.
- **Stop if:** the platform ignores the size limit: use a full device file or report it, do not drop the case.
### Step 2 — Six writers and missing outputs
- **Do:** route the six writers through `Engine::writeOutput`; add the end-of-run checks.
- **Red:** no CPU test can construct `Engine`; gate RF33-1 on the base binary exits 0.
- **Green:** `metal_syntax_check` passes; no `std::ofstream` remains in `src/app/engine.cpp`.
- **Stop if:** a runner expects exit 0 for one of these cases.
### Step 3 — Capture buffer after the capture
- **Do:** add the condition at the `prepare` call.
- **Red:** gate RF33-2 on the base binary; no CPU test reaches this line.
- **Green:** `metal_syntax_check` passes and RF33-2 gives 0 different pixels.
- **Stop if:** another reader needs the buffer at the new size after a single capture.

## Verification
- CPU: two tests, complete doctest suite, `metal_syntax_check`.
- Formal: not needed.
- Device (coordinator): RF33-1, RF33-2, and one bench of `tools/visual_check.sh` with pixels equal to the parent revision.

## Done when
1. `ctest --test-dir build/linux -R phosphor_tests` reports 0 failures.
2. `cmake --build build/linux --target metal_syntax_check` exits 0.
3. The coordinator records RF33-1 and RF33-2 with their controls.

## Rollback
Revert the three commits; step 3 is independent of the other two, step 2 needs the header of step 1.

## Out of scope
- Writers outside `engine.cpp` (`linear_capture.cpp`, `metalfx_denoise_fixture.cpp`, `offline_reference.cpp`, others): they throw or test on their own and were not audited here; follow-up of this ticket.
- Moving captures and reports out of `Engine`: 71 and 72. Non-finite values in the report: 47.

## Cold-read answer key
- Files touched: the five files of `owns`.
- First red test: `rf.33.short_write` fails because the stub returns true.
- Command that proves the ticket is written: `ctest --test-dir build/linux -R phosphor_tests` and `metal_syntax_check`.
- Stops: ignored size limit; a runner that expects exit 0; a second reader of the resized buffer.
