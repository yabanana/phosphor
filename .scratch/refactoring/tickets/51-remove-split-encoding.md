```json plan-ticket
{
 "id": "51",
 "title": "Remove multi-thread split encoding and its worker pool",
 "epic": "R3",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "07",
   "why": "its tool captures the parent revision and compares images, graph dumps and counters"
  }
 ],
 "needs": [
  "owner",
  "gpu-window"
 ],
 "decisions": [
  "D09",
  "D01"
 ],
 "lane": "frame-encoding",
 "size_waiver": "Mechanical deletion of one debug path. The option, its three layers and the scripts that pass it must disappear together: a partial removal either does not build or leaves verification scripts with an unknown option.",
 "owns": [
  "src/core/worker_pool.h",
  "src/core/worker_pool.cpp",
  "tests/test_worker_pool.cpp",
  "CMakeLists.txt",
  "tests/CMakeLists.txt",
  "src/platform/metal/metal_graph_executor.h",
  "src/platform/metal/metal_graph_executor.cpp",
  "src/platform/metal/metal_context.h",
  "src/platform/metal/metal_context.cpp",
  "src/platform/metal/scene_renderer.h",
  "src/platform/metal/scene_renderer.cpp",
  "src/rendergraph/pass_context.h",
  "src/rendergraph/render_graph.h",
  "src/rendergraph/render_graph.cpp",
  "src/app/engine.h",
  "src/app/engine.cpp",
  "src/core/launch_options.h",
  "src/core/launch_options.cpp",
  "tests/test_launch_options.cpp",
  "tests/test_render_graph.cpp",
  "tests/test_timing_plan.cpp",
  "tests/test_scene_store.cpp",
  "tools/f16_battery.py",
  "tools/hot_reload_check.sh",
  "tools/hitch_check.sh",
  "tools/f16_battery/02.json",
  "tools/f16_battery/03.json",
  "tools/f16_battery/20a.json",
  "tools/f16_battery/20b.json"
 ],
 "shares": [
  "CMakeLists.txt",
  "tests/CMakeLists.txt",
  "src/platform/metal/metal_graph_executor.h",
  "src/platform/metal/metal_graph_executor.cpp",
  "src/platform/metal/metal_context.h",
  "src/platform/metal/metal_context.cpp",
  "src/platform/metal/scene_renderer.h",
  "src/platform/metal/scene_renderer.cpp",
  "src/rendergraph/pass_context.h",
  "src/rendergraph/render_graph.h",
  "src/rendergraph/render_graph.cpp",
  "src/app/engine.h",
  "src/app/engine.cpp",
  "src/core/launch_options.h",
  "src/core/launch_options.cpp",
  "tests/test_launch_options.cpp",
  "tests/test_render_graph.cpp",
  "tests/test_timing_plan.cpp",
  "tests/test_scene_store.cpp",
  "tools/f16_battery.py",
  "tools/hot_reload_check.sh",
  "tools/hitch_check.sh"
 ],
 "anchors": [
  {
   "file": "src/app/engine.cpp",
   "find": "b.setParallelChunks(4);",
   "why": "the only production caller"
  },
  {
   "file": "src/platform/metal/metal_graph_executor.cpp",
   "find": "void MetalGraphExecutor::cutSubmissionForSplit(MetalContext::Frame& frame) {",
   "why": "start of the split block"
  },
  {
   "file": "src/platform/metal/metal_graph_executor.cpp",
   "find": "ensureParallelResources(maxChunks);",
   "why": "this call also creates the extra command buffers that stay"
  },
  {
   "file": "src/platform/metal/scene_renderer.h",
   "find": "static constexpr u32 kMaxChunks = 16;",
   "why": "per-chunk counters"
  },
  {
   "file": "src/platform/metal/metal_context.h",
   "find": "MTL::SharedEvent* fenceEvent  = nullptr;",
   "why": "submission fields only the split path sets"
  },
  {
   "file": "tools/f16_battery.py",
   "find": "flags = (\"\", \"--debug-async-compute\", \"--debug-graph-transients\", \"--debug-split-encoding\")",
   "why": "battery row that runs the option"
  }
 ],
 "tests": [
  {
   "id": "rf.51.external_async_still_refused",
   "level": "L1",
   "mutant": "delete the whole external-pass test instead of its chunk half and accept AsyncCompute in compile(): no test fails"
  }
 ],
 "gates": [
  {
   "id": "RF51-1",
   "level": "L3",
   "metric": "differing pixels against the parent revision: case list of ticket 07 plus benches 1-8 with --gpu-driven off and with --debug-async-compute, captured by this ticket on both",
   "threshold": "0",
   "control": "one flipped byte in a copied folder: compare must exit 1"
  },
  {
   "id": "RF51-2",
   "level": "L2",
   "metric": "graph dumps, and draw and encoder command counters of the report, same runs",
   "threshold": "equal to the parent revision",
   "control": "parent run of another bench: counters differ"
  }
 ],
 "state": "draft"
}
```

> **Declined by the owner on 2026-12-22 (D09).** Kept as analysis; do not implement.

## Classification
- Finding: L05-07 · S3 · P2 · certainty: deduced from the source (one caller, behind a debug option).
- Every step: behaviour-preserving for all remaining options. Step 1 also removes a debug option, an intentional change that needs D09.

## Objective
A frame is encoded by one thread, and no code or state remains for the other case.

## Evidence
- `src/app/engine.cpp:2793` is the only production call of `setParallelChunks`. It needs `--debug-split-encoding` and `--gpu-driven off`. The comment at lines 2788-2792 records the reason: the default path encodes about 7 commands, and an indirect command buffer in a resumed encoder makes the GPU fault.
- Behind it: `WorkerPool` (191 lines); `encodeSplitGroup`, `cutSubmissionForSplit` and `encodeChunkJob` (`src/platform/metal/metal_graph_executor.cpp:543-628`); the setup at lines 270-299; branches in `execute`; the fence fields of `MetalContext::Submission` (`metal_context.h:74-76`), written only by these paths; chunk arguments in `SceneRenderer` and `PassContext`.
- Two scripts run the option: row 4 of `tools/f16_battery.py` and `tools/hot_reload_check.sh:191`. They verify the option itself, not a product path.

## Contracts
- `--debug-async-compute` keeps its submissions, timelines and extra command buffers.
- The external MetalFX dependency keeps its submission split until ticket 52 removes it.
- The barrier rule of a normal render group, its timestamp and its label do not change.
- Command counters: index 0 counts scene passes and overlays; the forward pass keeps its own counter.
- An External pass on the async queue is still refused by `compile()`.

## Solution
Delete the path from the caller down to the submission fields. `ensureParallelResources` becomes a function without argument that only creates the extra command buffers. `SceneRenderer::encode` and `encodeForward` lose the chunk arguments and draw the full range.

Rejected: keeping it as an experiment. No measurement asks for it, and it adds a second submission protocol to every reading of the executor. If a CPU-bound scene appears, Git has the code; the experiment then needs a one-encoder baseline.

## Removable
- 191 lines of `WorkerPool` and 125 lines of its test.
- Executor: three functions, `ChunkJob`, `splitPosition_`, `hasSplit_`, `splitFence_`, `splitFenceValue_`, `workers_`, the capacity error at line 291.
- Three fields per submission, one graph field, one field of the graph key, one launch option, 16 per-chunk counters.
- Total outside the pool: not quantified before the change; report the number from `git diff --stat`.

## Callers, dependencies, risks
- D01: this ticket starts after F17 has closed. Gate CHN-8d2 of F17 runs `tools/visual_check.sh` with `--debug-split-encoding`: without the option it would fail as an unknown argument.
- Four battery briefs (`02`, `03`, `20a`, `20b` in `tools/f16_battery/`) name row 4 as the proof of split encoding. Retire that part of their coverage in the same commit, or they stay covered only on paper.
- `beginExtraCommandBuffer`, `openSubmission` and `extra_` stay: async compute and the external dependency use them.
- `MAX_FRAME_COMMAND_BUFFERS` was sized for chunks. Do not change it here.
- The graph key loses a field that is always false in product runs, so recompilation does not change.
- `CLAUDE.md` and historical documents name the option. The coordinator updates the living documents after the owner's decision; history stays.
- `tools/testdata/triage` and `tools/test_f16_collect.py:326` contain the name of the deleted test as recorded data. Leave them.
- Shared files with tickets 40, 41, 50, 52, 70, 74, 76, 77 and 85. Merge it when no other writer holds the executor.

## Metrics
- Production callers of `setParallelChunks`: 1 behind a debug option today, 0 after.
- Dedicated lines: 316 (pool and test, counted with `wc -l`), 0 after.
- No performance target: the product path does not execute this code.

## Steps
### Step 1 — Remove the option and its users
- **Do:** remove the parser branch, the field, the help text, the graph-key field and its initialiser, the call in `engine.cpp` with its comment. Drop the option from the long command of the existing parser test, from the battery row, from `hot_reload_check.sh` and from the comment of `hitch_check.sh`.
- **Red:** none: this is a removal, checked by the search of Done when. The parser already refuses unknown options and has its own test for that.
- **Green:** unit tests pass; `python3 -I tools/test_f16_battery_closure.py` passes.
- **Stop if:** a tool outside `owns` passes the option.

### Step 2 — Remove the graph field and the executor path
- **Do:** delete `parallelChunks`, `setParallelChunks`, the chunk methods of `PassContext`, and the executor code listed above; delete the split case of `tests/test_timing_plan.cpp` and only the chunk half of the external-pass case in `tests/test_render_graph.cpp` (new name `rf.51.external_async_still_refused`).
- **Red:** apply the second mutant: accepting AsyncCompute for External must fail the kept half.
- **Green:** unit tests and `metal_syntax_check` pass.
- **Stop if:** a submission fence field has a writer outside the deleted code.

### Step 3 — Remove the pool, the renderer arguments and the fence fields
- **Do:** delete `WorkerPool`, its test and the two CMake lines; remove chunk arguments and `kMaxChunks` (two counters remain); remove the three fence fields and their two uses in `submitFrame`; correct the comment of `tests/test_scene_store.cpp:29`.
- **Red:** none new; the compiler is the check of a complete deletion.
- **Green:** the search in Done when prints nothing.
- **Stop if:** the forward counter changes in RF51-2.

## Verification
- Regression: `tests/test_render_graph.cpp`, `tests/test_barrier_plan.cpp`, `tests/test_timing_plan.cpp`, `tests/test_launch_options.cpp`.
- Argument: with the option off, `parallelChunks` is 1 for every pass, so `hasSplit_` is false and no deleted branch runs. The chunk formulas give the full range for chunk 0 of 1.
- Device (coordinator): RF51-1, RF51-2, API validation, `tools/hot_reload_check.sh`.

## Done when
1. `cmake --build build && ctest --test-dir build --output-on-failure` exits 0 (writer).
2. `cmake --build build/linux --target metal_syntax_check` exits 0 (writer).
3. `grep -rnE "WorkerPool|parallelChunks|ParallelChunks|splitFence|[sS]plitEncoding|debug-split-encoding" src tests tools CMakeLists.txt --include='*.cpp' --include='*.h' --include='*.py' --include='*.sh' --include='*.json' --include=CMakeLists.txt` prints only the recorded data in `tools/testdata/triage`.
4. RF51-1 and RF51-2 recorded; the line of `CLAUDE.md` that names the option updated (coordinator).

## Rollback
Revert the three commits in reverse order, together: the scripts and the parser must agree.

## Out of scope
- Frame barriers and declaration rules of the graph: tickets 40 and 41.
- The external dependency of the isolated MetalFX process: ticket 52.
- The graph key as a whole: ticket 70.

## Cold-read answer key
- Files touched: the files of `owns` (three are deleted).
- First red test: `rf.51.external_async_still_refused` under its mutant, in step 2. Step 1 is a removal without a new test.
- Command that proves the ticket is written: the search of point 3 with the unit tests.
- Stops: another tool uses the option; a fence field has another writer; a counter changes.
