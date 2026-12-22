```json plan-ticket
{
 "id": "52",
 "title": "Remove the isolated MetalFX process",
 "epic": "R3",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its tool captures the parent revision and compares two folders"},
  {"id":"17","why":"it changes the compile queue calls of pipeline_cache.cpp first, among them the job this ticket deletes"}
 ],
 "needs": ["owner","gpu-window"],
 "decisions": ["D07"],
 "lane": "metalfx",
 "size_waiver": "Mechanical deletion of one optional mode that crosses the parser, post stage, executor, submission, report and its own tools. The tools that start the mode must change in the same merge, or they fail on an unknown option.",
 "owns": ["src/platform/metal/temporal_worker.h","src/platform/metal/temporal_worker.cpp","src/renderer/temporal_worker_layout.h","src/platform/metal/process_footprint.h","cmake/App.cmake","src/main.cpp","src/rendergraph/pass_context.h","src/platform/metal/metal_graph_executor.cpp","src/platform/metal/metal_context.h","src/platform/metal/metal_context.cpp","src/platform/metal/pipeline_cache.h","src/platform/metal/pipeline_cache.cpp","src/platform/metal/post_processor.h","src/platform/metal/post_processor.cpp","src/app/engine.cpp","src/app/engine_f16_oit.cpp","src/core/launch_options.h","src/core/launch_options.cpp","src/diagnostics/bench_report.h","src/diagnostics/bench_report.cpp","tests/test_temporal.cpp","tests/test_launch_options.cpp","tests/test_blend_gate.cpp","tests/test_bench_report.cpp","tools/metalfx_isolation_bench.py","tools/metalfx_protocol_check.py","tools/metalfx_lifetime_check.py","tools/f16_gpu_process_set.json"],
 "shares": ["cmake/App.cmake","src/main.cpp","src/rendergraph/pass_context.h","src/platform/metal/metal_graph_executor.cpp","src/platform/metal/metal_context.h","src/platform/metal/metal_context.cpp","src/platform/metal/pipeline_cache.h","src/platform/metal/pipeline_cache.cpp","src/platform/metal/post_processor.h","src/platform/metal/post_processor.cpp","src/app/engine.cpp","src/app/engine_f16_oit.cpp","src/core/launch_options.h","src/core/launch_options.cpp","src/diagnostics/bench_report.h","src/diagnostics/bench_report.cpp","tests/test_temporal.cpp","tests/test_launch_options.cpp","tests/test_blend_gate.cpp","tests/test_bench_report.cpp","tools/f16_gpu_process_set.json"],
 "anchors": [
  {"file":"src/core/launch_options.h","find":"bool isolatedMetalFX = false;","why":"the option, off by default"},
  {"file":"src/main.cpp","find":"if (argc == 2 && std::strcmp(argv[1], \"--metalfx-worker\") == 0) {","why":"child-process entry"},
  {"file":"src/rendergraph/pass_context.h","find":"struct ExternalDependency {","why":"interface with one caller"},
  {"file":"src/platform/metal/post_processor.cpp","find":"if (temporalReady() && usesWorker()) {","why":"second upscale path"},
  {"file":"src/platform/metal/temporal_worker.cpp","find":"u64 TemporalWorker::localPhysicalFootprint() {","why":"the one function that must survive"},
  {"file":"tests/test_blend_gate.cpp","find":"return inOrderOnce(body, {\"constu64now=context_->memory().allocationCount()+TemporalWorker::totalGpuAllocations();\",","why":"source-text assertion that names the class"}
 ],
 "tests": [
  {"id":"rf.52.report_keeps_parent_footprint","level":"L1","mutant":"delete parent_physical_footprint_last together with the worker fields: the key is missing from the JSON"}
 ],
 "gates": [
  {"id":"RF52-1","level":"L2","metric":"exit status of tools/metalfx_lifetime_check.py and its METALFX-LIFETIME line","threshold":"exit 0 and PASS, retained 0 unknown 0","control":"the negative control documented for the plain SDK reduction (scaler not released)"},
  {"id":"RF52-2","level":"L3","metric":"differing pixels against the parent revision: case list of ticket 07 plus the same benches with --upscaler temporal, captured by this ticket on both","threshold":"0","control":"one flipped byte in a copied folder: compare must exit 1"},
  {"id":"RF52-3","level":"L2","metric":"gpu_allocations in measured frames, --upscaler temporal","threshold":"0","control":"run with a resize inside the measured frames: greater than 0"}
 ],
 "state": "draft"
}
```

> **Declined by the owner on 2026-12-22 (D07).** Kept as analysis; do not implement.

## Classification
- Finding: L05-04 · S3 · P2 · certainty: deduced from the source; the owner's refusal of the cost is documented.
- Steps 1 and 2: behaviour-preserving for the direct path. The removed options and seven report fields are an intentional contract change and need D07.

## Objective
MetalFX temporal upscaling has one implementation, in process.

## Evidence
- The mode is off by default (`src/core/launch_options.h:683`) and starts only with `--metalfx-mode isolated` (`src/core/launch_options.cpp:1158`). `docs/F8_METALFX_LIFETIME.md` records that its cost was refused.
- Dedicated code: 762 lines (`temporal_worker.h` 47, `temporal_worker.cpp` 648, `temporal_worker_layout.h` 67).
- Branches it needs elsewhere: child entry and final check in `src/main.cpp:24-48`; `ExternalDependency` in `src/rendergraph/pass_context.h:23`, with one caller (`src/platform/metal/post_processor.cpp:432`); the submission split in `src/platform/metal/metal_graph_executor.cpp:723-742`; six `external*` fields per submission (`metal_context.h:77-80`); two scaler lifetimes in `post_processor.cpp`; `TemporalWorker::totalGpuAllocations()` added to the zero-allocation counter in `engine.cpp:663, 885, 957, 2036` and `engine_f16_oit.cpp:537`.

## Contracts
- The direct path keeps its images, reset rules, jitter, exposure and the `metalfx_lifetime` release protocol with its `METALFX-LIFETIME` line.
- `parent_physical_footprint_last` stays in the report with the same meaning: `tools/f12_gi_cost.py` reads it. Its source is `TemporalWorker::localPhysicalFootprint()`, so the function moves before the class is deleted.
- External passes stay: the direct path uses `commandBuffer()`, `externalFence()` and the two anchor encoders.
- `--debug-frame-delay-ms` and `--metalfx-resize-settle` stay.
- Scaler creation and retirement stay on the compile queue, with generation `~0u`.

## Solution
Move the footprint function to `src/platform/metal/process_footprint.h`. Then delete the mode, from the option to the class. `--metalfx-mode` disappears completely: with one implementation, `direct` is not a choice. `tools/metalfx_lifetime_check.py` keeps the direct resize run and loses the isolated run, the parent-death control and the crash and timeout controls.

The in-process lifetime workaround remains. Its removal criterion, written next to it: on a new MetalFX version, the plain SDK reduction releases the scaler without the workaround.

Rejected: moving the mode to `bench/`. It would keep 762 lines and a process protocol to compare against a refused variant; the recorded results and Git history are enough.

## Removable
- 762 dedicated lines; two tools (142 lines).
- Six submission fields, one struct and one virtual method, one future and two vectors or pointers in `PostProcessor`, one graph buffer, three launch options, seven report fields, the process counters.
- Other branches: not quantified; report `git diff --stat`.

## Callers, dependencies, risks
- Lost guarantee: if an unknown MetalFX version makes the direct release unsafe, there is no process boundary to reclaim memory. The fallback is then the native upscaler, the product default.
- The report loses `worker_device_allocated_bytes_last`, `worker_physical_footprint_last`, `worker_shared_bridge_bytes_last`, `workers_spawned_total`, `workers_reaped_at_report`, `workers_peak_live`, `worker_failures`. In `tools/` only the isolation bench and the isolated half of the lifetime check read them. The schema number stays 14 until F17 has closed, then rises once for all report changes.
- `tests/test_blend_gate.cpp` lines 1216 and 1358 compare source text with the class name. Change the expected text, and replace the damage at 1358 with one that removes the allocation count itself.
- `tools/f16_gpu_process_set.json` lists the two deleted tools.
- `CLAUDE.md` says that the option keeps the workers; the coordinator updates it after the decision.
- Shared files with 17, 47, 51, 53, 71-77 and 94. After 51 in the integration table of the plan; the edits do not overlap: this ticket deletes the `external*` fields, 51 the fence fields.

## Metrics
- Upscale implementations in `encodeUpscale`: 3 today (worker, direct, native), 2 after.
- Dedicated lines: 762 today, 0 after. Fields per `Submission` for this mode: 6 today, 0 after.
- No timing target.

## Steps
### Step 1 — Keep the footprint, remove the options
- **Do:** move `processFootprint` to the new header and use it in `engine.cpp`; add `rf.52.report_keeps_parent_footprint` in `tests/test_bench_report.cpp` (green before and after). Remove the parser branches of `--metalfx-mode`, `--debug-metalfx-worker-delay-ms` and `--debug-metalfx-worker-crash`, the fields and their check; adapt the existing case, keeping its frame-delay assertion.
- **Red:** apply the mutant of `rf.52.report_keeps_parent_footprint`: the key is missing. The options are a removal, checked by the search of Done when.
- **Green:** unit tests pass.
- **Stop if:** a tool outside `owns` passes `--metalfx-mode`.

### Step 2 — Delete the mode
- **Do:** delete the three files, the child entry and the `METALFX-WORKERS` block of `main.cpp`, `requestTemporalWorker`, the worker branch and members of `PostProcessor`, `ExternalDependency` with its executor branch and submission fields, the counter terms, the seven report fields, the IPC layout case of `tests/test_temporal.cpp`, the CMake line; correct the two source-text assertions.
- **Red:** with the class deleted and the report test unchanged, the test of step 1 still passes; apply its mutant to see it fail.
- **Green:** unit tests and `metal_syntax_check` pass.
- **Stop if:** the direct path calls a function of `temporal_worker.cpp` other than the footprint.

### Step 3 — Reduce the tools
- **Do:** delete the two tools and their entries in the process set; reduce the lifetime check to the direct run and remove its `--direct-only` option (no script passes it).
- **Red:** none on the CPU. After step 2 the unchanged lifetime check stops on an unknown option (RF52-1).
- **Green:** `python3 -I tools/test_gpu_process_watch.py` passes and `python3 -I -m py_compile tools/metalfx_lifetime_check.py` exits 0.
- **Stop if:** another tool imports a deleted one.

## Verification
- Regression: `tests/test_temporal.cpp`, `tests/test_launch_options.cpp`, `tests/test_blend_gate.cpp`, `tests/test_bench_report.cpp`, `tools/test_f12_gi_cost.py`.
- Argument: with the option off, `usesWorker()` is false, `dependency.resume` is null and all counters are 0, so no deleted branch runs and no sum changes.
- Device (coordinator): RF52-1, RF52-2, RF52-3, API validation.

## Done when
1. `cmake --build build && ctest --test-dir build --output-on-failure` exits 0 (writer).
2. `cmake --build build/linux --target metal_syntax_check` exits 0 (writer).
3. `grep -rnE "TemporalWorker|temporal_worker|isolatedMetalFX|ExternalDependency|metalfx-worker|metalfx-mode" src tests tools cmake` prints nothing.
4. RF52-1, RF52-2 and RF52-3 recorded; the lines of `CLAUDE.md` on the option updated (coordinator).

## Rollback
Revert the three commits together: parser, report and tools must agree.

## Out of scope
- The native MetalFX denoiser: ticket 53. The post-stage contract: ticket 94.
- Branches of `MetalContext` for a null layer: only the worker passes null explicitly, but the engine's layer was not proven non-null in every mode. Follow-up of this ticket.

## Cold-read answer key
- Files touched: the files of `owns` (five are deleted, one is new).
- First red test: `rf.52.report_keeps_parent_footprint` under its mutant, because the key disappears with the worker fields.
- Command that proves the ticket is written: the search of point 3 with the unit tests.
- Stops: another tool uses the option; the direct path needs worker code; a deleted tool is imported.
