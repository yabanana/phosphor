```json plan-ticket
{
 "id": "50",
 "title": "Remove the render graph optimiser, its plans and the policies only it uses",
 "epic": "R3",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"04","why":"its two-tree comparison shows that only the command lines of the three removed options change"},
  {"id":"05","why":"its recorded counts show that removing the policies leaves the default planner unchanged"},
  {"id":"07","why":"its case list and compare command are used on the parent revision"}
 ],
 "needs": ["owner","gpu-window"],
 "decisions": ["D12"],
 "lane": "render graph",
 "owns": ["src/rendergraph/optimizer/cost_model.h","src/rendergraph/optimizer/cost_model.cpp","src/rendergraph/optimizer/optimizer.h","src/rendergraph/optimizer/optimizer.cpp","src/rendergraph/optimizer/plan.h","src/rendergraph/optimizer/plan.cpp","shaders/graph-plans.json","tools/graph_opt/graph_opt.cpp","tools/graph_opt/plan_merge.h","tools/graph_select.py","tools/graph_scenarios.sh","tools/scenario_table.py","bench/opt1_spike/graph_solver.cpp","bench/opt1_spike/README.md","tests/test_graph_plan.cpp","tests/test_graph_opt_tool.cpp","src/rendergraph/render_graph.h","src/rendergraph/render_graph.cpp","src/rendergraph/aliasing.h","src/rendergraph/aliasing.cpp","src/rendergraph/barrier_plan.h","src/rendergraph/barrier_plan.cpp","src/rendergraph/scenario.h","src/rendergraph/scenario.cpp","src/rendergraph/graph_lint.h","src/rendergraph/graph_lint.cpp","src/rendergraph/graph_budget.cpp","src/rendergraph/graph_dump.cpp","src/rendergraph/timing_plan.cpp","src/platform/metal/gpu_timestamps.h","src/platform/metal/render_state_tracker.h","src/app/engine.h","src/app/engine.cpp","src/core/launch_options.h","src/core/launch_options.cpp","src/diagnostics/bench_report.h","src/diagnostics/bench_report.cpp","CMakeLists.txt","cmake/App.cmake","tests/CMakeLists.txt","tests/estimated_sizer.h","tests/test_aliasing.cpp","tests/test_barrier_plan.cpp","tests/test_imageblock_capacity.cpp","tests/test_graph_lint.cpp","tests/test_bench_report.cpp","tests/test_f16_options.cpp","tests/test_f16_report.cpp","tests/f17/test_f17_report.cpp","docs/opt-log.md"],
 "shares": ["src/rendergraph/render_graph.h","src/rendergraph/render_graph.cpp","src/rendergraph/aliasing.h","src/rendergraph/aliasing.cpp","src/rendergraph/barrier_plan.h","src/rendergraph/barrier_plan.cpp","src/rendergraph/scenario.h","src/rendergraph/scenario.cpp","src/rendergraph/graph_lint.h","src/rendergraph/graph_lint.cpp","src/rendergraph/graph_budget.cpp","src/rendergraph/graph_dump.cpp","src/rendergraph/timing_plan.cpp","src/platform/metal/gpu_timestamps.h","src/platform/metal/render_state_tracker.h","src/app/engine.h","src/app/engine.cpp","src/core/launch_options.h","src/core/launch_options.cpp","src/diagnostics/bench_report.h","src/diagnostics/bench_report.cpp","CMakeLists.txt","cmake/App.cmake","tests/CMakeLists.txt","tests/test_aliasing.cpp","tests/test_barrier_plan.cpp","tests/test_imageblock_capacity.cpp","tests/test_graph_lint.cpp","tests/test_bench_report.cpp","tests/test_f16_report.cpp","tests/f17/test_f17_report.cpp","docs/opt-log.md","tools/scenario_table.py","tests/test_f16_options.cpp"],
 "size_waiver": "50 files: 16 are deleted whole and most others lose a few lines. Engine and tools go together because graph_opt links the optimiser and the scripts pass the removed options; a split would leave targets that do not build.",
 "anchors": [
  {"file":"src/app/engine.cpp","find":"compileOptions.aliasPolicy   = plan ? plan->aliasPolicy : AliasPolicy::Coloring;","why":"the only place where the product selects the removed policies"},
  {"file":"src/core/launch_options.cpp","find":"} else if (arg == \"--graph-opt\") {","why":"first of the three removed options"},
  {"file":"src/rendergraph/aliasing.cpp","find":"if (policy != AliasPolicy::Greedy) {","why":"start of the colouring block"},
  {"file":"src/rendergraph/barrier_plan.cpp","find":"const bool minimal = policy == BarrierPolicy::Minimal;","why":"every branch on this flag goes away"},
  {"file":"src/rendergraph/render_graph.cpp","find":"if (!forcedOrder.empty()) {","why":"start of the imposed-order block"},
  {"file":"cmake/App.cmake","find":"set(PHOSPHOR_GRAPH_PLANS ${PHOSPHOR_SHADER_OUT}/graph-plans.json)","why":"copy rule of the plan file"}
 ],
 "tests": [
  {"id":"rf.50.greedy_reaches_bound","level":"L1","mutant":"sort the first-fit candidates by resource index instead of size: the heap exceeds the live bytes on a scenario"},
  {"id":"rf.50.report_graph_object","level":"L1","mutant":"drop heap_bytes from the graph object: the key list and the readers f7_f8_bench.py and f15_costs.py break"}
 ],
 "gates": [
  {"id":"RF50-1","level":"L2","metric":"images, graph dumps and counters that differ from the parent revision, on the case list of ticket 07 and the four graph scenarios","threshold":"0","control":"the same comparison with --graph-no-alias on the changed binary must report differing dumps"}
 ],
 "state": "draft"
}
```

> **Declined by the owner on 2026-12-22 (D12).** Kept as analysis; do not implement.

## Classification
| Finding | Severity | Priority | Nature | Certainty |
|---|---|---|---|---|
| L04-06 optimiser and stale plans (Steps 1 to 4) | S3 | P2 | contract change: three options and five report fields disappear | measured on the real sources |
| L04-05 wrong soundness argument of Minimal (Step 4) | S3 | P2 | removal of a defective opt-in path | proven on the model |
| L04-10 repeated rules, unread members (Step 5) | S4 | P3 | behaviour-preserving | deduced from the source |

## Objective
The render graph compiler has one placement rule, one barrier rule and one order, and the default frame is identical.

## Evidence
Snapshot 81d38a9ce6b9.
- `src/app/engine.cpp:2848-2866` and `2888-2892`: plans apply only to `--graph-scenario`; Coloring, Minimal and the lint mode need `--graph-opt`, off by default.
- All four plans of `shaders/graph-plans.json` are refused. The key hashes the numeric value of `Format` (`src/rendergraph/optimizer/plan.cpp:46`), and `RGBA32Uint` was inserted in the middle of the enum (`render_graph.h:83`) by c5945e98 on 2026-10-07; the engine logs a warning and continues. No test loads the file. Proof: `../proofs/L04-plan-key.cpp`.
- Greedy reaches the lower bound (heap size = largest sum of live footprints) on the four scenarios with 1, 2 and 3 views, 12 cases of 12, recounted for this ticket. It also does on the two F16 dumps (195.1 MiB). Colouring cannot improve them.
- `src/rendergraph/barrier_plan.cpp:137` treats two reads in one render group as ordered. Fragment then Vertex are not; the plan drops a stage (5 random graphs of 4000).
- `resourceBytes` exists four times: `graph_lint.cpp:32`, `graph_budget.cpp:18`, `timing_plan.cpp:7`, `graph_dump.cpp:14`. Never read: `validBytes_` (`gpu_timestamps.h:144`), `skippedDepth` and `skippedViewport` (`render_state_tracker.h:23`), `depthTarget` (`scenario.h:86`). `render_graph.h:212` names a header that does not exist.

## Contracts
- With default options: same order, barriers, placements, images and dump text.
- The report keeps `passes`, `render_passes`, `memoryless`, `barriers`, `dram_bytes`, `heap_bytes`, `heap_unaliased_bytes`, `max_live_bytes` in `graph`. Five string fields leave the object, so the schema number must rise; it stays 14 until F17 has closed, then rises once for all report changes.
- `--graph-scenario` and its parameters, `--graph-remat`, `--graph-remat-cost` and `--graph-no-alias` stay: they build a graph or disable aliasing, they do not optimise.
- The lint and the budget stay. The dump calls `lintGraph` directly.

## Solution
Option B of D12. Delete `src/rendergraph/optimizer/`, the plan file, `graph_opt`, `graph_select.py`, `graph_scenarios.sh`, `scenario_table.py` and `bench/opt1_spike`. Remove `AliasPolicy`, `BarrierPolicy`, `LintMode`, `CompileOptions::order`, `PassCost` and `setCost`, whose only consumers disappear. Move `EstimatedSizer` (used by kept tests) to `tests/estimated_sizer.h`. Keep `scenario.cpp`: `test_graph_lint.cpp` uses its four graphs, and they are the only multi-pass graphs with a known image for any correct schedule.

Rejected: option A (move to a tool target and hash format names). It keeps the optimiser, its tools and their tests alive for plans that no engine graph uses. What is lost: a ready search for candidate OPT-4.15 (plans for the real frame). The recorded gains on the scenarios (frame time -8.4, -3.5, -0.5 and -2.3 %, `docs/opt-log.md:1159`) stay in the log and the code stays in history.

## Removable
| Part | Lines |
|---|---|
| optimiser / plan file | 1181 / 176 |
| tools (graph_opt 383, graph_select 200, graph_scenarios 211, scenario_table 178) | 972 |
| bench/opt1_spike | 750 |
| two test files; colouring and Minimal sections of two others | 336; about 580 |
| colouring block, Minimal helpers | 70, about 65 |

## Callers, dependencies, risks
- `tools/f11_energy_check.py` copies the plan file only if it exists. `f16_patch_build.py` and `f16_gpu_process_set.json` name removed tools as text only (ticket 98).
- This ticket comes before 40: it deletes `Minimal`, `PassCost` and their tests, so 40 does not have to update them. The barriers it leaves are those of today, with the hazards recorded by ticket 05.
- `tools/scenario_table.py` is also corrected by 47a: once this ticket is merged that step is void. Shared option, report and engine files: 15, 42, 43 and 70 to 77 also change them.
- `CLAUDE.md` and `docs/plans/OPT-1.md` describe the removed options: the coordinator updates them at merge.

## Metrics
Initial: the table above. Target: those lines gone, no new branch, default dump identical. Compare with `./phosphor quality diff --base` on `src/rendergraph`.

## Steps
### Step 1 — Fix the kept behaviour in tests
- **Do:** add `rf.50.greedy_reaches_bound` (four scenarios, 1 to 3 views) and `rf.50.report_graph_object`; move `EstimatedSizer` to the test header. Append one closing paragraph to `docs/opt-log.md`: decision, last revision that applied the plans (4f3b9eb1), reason.
- **Red:** the mutants of both tests, applied and reverted.
- **Green:** both pass before any removal.
- **Stop if:** a scenario needs more than the bound.
### Step 2 — Remove the options from the engine and the report
- **Do:** delete `--graph-opt`, `--graph-plan`, `--graph-order`, the plan loading and the policy selection in `engine.cpp`, five string fields of `GraphReport`, the plan copy in `App.cmake`. Leave the schema number alone: the coordinator raises it once, after F17.
- **Red:** the comparison of ticket 04 between the parent and an unchanged copy prints nothing: the three options are still accepted.
- **Green:** the comparison prints only the lines of the three options, now refused as unknown.
- **Stop if:** a tool outside this ticket passes one of the three options.
### Step 3 — Delete the tools and the spike
- **Do:** delete the tool and bench files, the target `graph_opt`, `test_graph_opt_tool.cpp`.
- **Red:** not applicable (deletion).
- **Green:** configure and build of all portable targets succeed.
- **Stop if:** another target links `plan_merge.h` or the solver.
### Step 4 — Delete the optimiser and the unused policies
- **Do:** delete `optimizer/`, `test_graph_plan.cpp`, the policy types and branches, the imposed order, `PassCost`, `LintMode`; drop their test sections. `test_graph_lint.cpp` checks `lintGraph` directly.
- **Red:** not applicable (deletion); Step 1 tests and the ticket 05 oracle guard it.
- **Green:** full suite; the violation counts recorded by ticket 05 do not move.
- **Stop if:** a default placement or barrier changes.
### Step 5 — One definition per rule, no unread member
- **Do:** one `resourceBytes(const ResourceNode&)` in `render_graph.h`; delete the four unread members; correct the comment at `render_graph.h:212`.
- **Red:** not applicable (no behaviour).
- **Green:** suite and dump tests unchanged.
- **Stop if:** a dump text changes.

## Verification
CPU: full suite, `metal_syntax_check`, ticket 05 oracle with unchanged counts, ticket 04 comparison. Formal: none new; with one policy the enumeration of ticket 05 covers the only planner left. Device, coordinator only: RF50-1.

## Done when
1. `ctest --test-dir build/linux` and `cmake --build build/linux --target metal_syntax_check` exit 0.
2. `grep -rnE "AliasPolicy|BarrierPolicy|GraphPlan|graph-opt" src tests tools cmake CMakeLists.txt` prints nothing: this search replaces a test of the removed options.
3. RF50-1 passes. No image and no dump changes, so no new base is recorded.

## Rollback
One commit per step, reverted in reverse order. Ticket 40 builds on this one: revert it first.

## Out of scope
- Follow-up of this ticket: the runtime part of the scenarios (`scenario_passes`, `scenario.metal`, 688 lines), once ticket 40 is accepted, because its Step 2 uses the four scenarios; the two bandwidth estimates and duplicated stage names; the shared parts of `GraphDebugPasses` and `AsyncComputeProbe`. Frame barrier: 40. Stage checks: 41. Option table: 76. Phase tool lists: 98.

## Cold-read answer key
- Files touched: the list in `owns`; 16 of them are deleted.
- First red test: `rf.50.greedy_reaches_bound` under its mutant, because the size order is what makes first fit reach the bound.
- Command that proves the ticket is written: the grep of "Done when" prints nothing and the suite passes.
- Stops: a changed default dump, a scenario above the bound, an external user of a removed option.
