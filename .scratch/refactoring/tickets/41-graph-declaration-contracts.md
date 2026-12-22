```json plan-ticket
{
 "id": "41",
 "title": "Render graph: refuse impossible stages and check every placement size",
 "epic": "R2",
 "kind": "contract",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its case list builds every engine graph that the new refusals must accept"}
 ],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "render graph",
 "owns": ["src/rendergraph/render_graph.h","src/rendergraph/render_graph.cpp","src/rendergraph/barrier_plan.h","src/rendergraph/barrier_plan.cpp","src/platform/metal/metal_graph_executor.cpp","tests/test_render_graph.cpp","tests/test_barrier_plan.cpp","tests/test_aliasing.cpp"],
 "shares": ["src/rendergraph/render_graph.h","src/rendergraph/render_graph.cpp","src/rendergraph/barrier_plan.h","src/rendergraph/barrier_plan.cpp","src/platform/metal/metal_graph_executor.cpp","tests/test_render_graph.cpp","tests/test_barrier_plan.cpp","tests/test_aliasing.cpp"],
 "anchors": [
  {"file":"src/rendergraph/render_graph.cpp","find":"if (version == 0 && !(r.imported && (r.importFlags & ImportContentsDefined))) {","why":"addRead: the stage check goes after the existing checks of this function"},
  {"file":"src/rendergraph/render_graph.cpp","find":"if (version + 1 != r.versions) {","why":"addWrite: same check for writes"},
  {"file":"src/rendergraph/render_graph.h","find":"    TextureRef write(TextureRef texture, Usage usage, Stages stages);","why":"where the overwrite rule is documented"},
  {"file":"src/rendergraph/barrier_plan.cpp","find":"if (!raster && ((after | before) & ~rules.computeEncoderStages)) {","why":"branch that the declaration check makes unreachable"},
  {"file":"src/platform/metal/metal_graph_executor.cpp","find":"PHOSPHOR_DIAGNOSTIC_MOTION_READBACK","why":"the size check that runs only with this variable"}
 ],
 "tests": [
  {"id":"rf.41.stage_refused","level":"L1","mutant":"use StageRaster | StageDispatch as the legal set of a compute pass: a Fragment read in a kernel is accepted again"}
 ],
 "gates": [
  {"id":"RF41-1","level":"L2","metric":"setup errors and placement refusals over the case list of ticket 07","threshold":"0","control":"a scratch build whose Sizer reports half of the texture size must stop with the placement error"}
 ],
 "state": "draft"
}
```

## Classification
| Finding | Severity | Priority | Nature | Certainty |
|---|---|---|---|---|
| L04-04 missing or impossible stages accepted (Step 1) | S2 | P1 | contract change: invalid declarations become errors | shown by a probe on the real sources |
| L04-07 a write without a read drops the earlier producer (Step 1) | S3 | P3 | documentation only | shown by the same probe |
| L04-09 placement size checked only with an environment variable (Step 2) | S3 | P2 | contract change: the check always runs | deduced from the source |

## Objective
A pass declaration that cannot be synchronised, or a texture that does not fit its placement, stops with a named error instead of continuing.

## Evidence
Snapshot 81d38a9ce6b9; probe `../proofs/L04-contracts.cpp`.
- `src/rendergraph/render_graph.cpp`, `addRead` 307-340 and `addWrite` 342-397: usage, version and format are checked, stages are not. A compute read declared `StageNone` compiles and gives the barrier `dispatch->none`; declared `StageFragment` it gives `dispatch->fragment`. In both cases the kernel does not wait for its producer.
- `src/rendergraph/barrier_plan.cpp:14-17`: the only legitimate default is Fragment for attachments. Lines 198-205 refuse raster stages only for a barrier inside one compute encoder; across encoders nothing is refused.
- `render_graph.cpp:463-469`: a producer is live only if a live pass reads its version. Probe: `FirstHalf` and `SecondHalf` each write half of one buffer, `Use` reads it; the compiled order is `SecondHalf Use`. `PassBuilder::write` (`render_graph.h:286-288`) does not state the rule. Attachments state it with `LoadIntent`.
- `src/platform/metal/metal_graph_executor.cpp:361-368`: the final descriptor becomes Untracked after `Sizer` (108) measured one without that mode, and the comparison of the two sizes runs only when `PHOSPHOR_DIAGNOSTIC_MOTION_READBACK=1`. `TransientHeap::fits` (`transient_heap.cpp:40-48`) checks alignment and the end of the heap, not the neighbour.

## Contracts
- Legal stages by pass type: Raster = `StageRaster`; Compute and Blit = Dispatch | Blit | AccelerationStructure (both record into a compute encoder); External = `StageExternal`.
- An empty stage set is legal only for attachment usages, where it means Fragment. The `Preserve` write and `readColor` call `addRead` with a shader usage and set the attachment usage afterwards: the check must see the final usage.
- Existing messages keep their precedence: an attachment in a compute pass still reports "attachments need a raster pass".
- Order, culling, barriers and heap layout of every valid graph are unchanged.
- The other reader of the environment variable (`direct_lighting_passes.cpp:35`) is a different diagnostic and stays.

## Solution
1. One function `legalStages(PassType)` in `render_graph.cpp`. `addRead` and `addWrite` record a setup error that names pass, resource and stages.
2. The branch `barrier_plan.cpp:198-205`, the field `computeEncoderStages` of `BarrierRules` and its value become unreachable and are removed: two passes in one compute encoder can only declare its stages.
3. Two comment lines above `PassBuilder::write`: "Replaces the whole resource. To keep earlier contents, read it in the same pass." No check: in the two F16 dumps no live pass overwrites without reading.
4. `textureDescriptor` sets `HazardTrackingModeUntracked` for private storage, so `Sizer` and `createResources` use the same descriptor. The size comparison always runs; `getenv`, the log line and the includes that only they need go away.

Rejected: deduce the stage from the pass type for Compute and Blit. It removes a parameter but changes every caller, and Raster still needs it. Rejected: a mandatory intent on every `write`, or a lint finding for a blind overwrite: new code for a case that no engine graph has.

## Removable
Branch of 8 lines and one field in the planner, one environment switch, one log line.

## Callers, dependencies, risks
- A textual census of the Metal, application and renderer sources found 179 pass declarations and no stage outside the table above. Stages held in variables are not covered by it; RF41-1 covers them.
- Prototype on the real sources: of 878 graph-related test cases, 4 change result. Two build intervals with a raster stage in a compute pass (`test_aliasing.cpp`, `buildIntervals`), one declares the impossible stage on purpose (`test_barrier_plan.cpp`, "raster stages inside a compute encoder"), one checks the older attachment message, which the precedence rule above restores.
- No engine graph has an invalid stage today. The check is kept because it costs one short function and removes a branch and a field of the planner.
- Risk: a new setup error stops the program at start. That is the intent; the message must name the pass.
- Files shared with tickets 40, 50 and 51: any order works, one ticket at a time.

## Metrics
| Measure | Today | Target |
|---|---|---|
| Invalid declarations accepted by the probe | 2 of 2 | 0 of 2 |
| Existing tests that change result | not applicable | the 3 named above, and no other |
| Placement sizes compared in a normal run | 0 | every transient texture |

Compare size and complexity with `./phosphor quality diff --base`.

## Steps
### Step 1 — Check stages when a pass declares an access
- **Do:** points 1, 2 and 3 of the solution. In `buildIntervals` declare raster intervals from a raster pass, or keep the pass compute and drop the stage difference where the test does not need it. Turn the "raster stages inside a compute encoder" case into a refusal at declaration.
- **Red:** `rf.41.stage_refused` reads `ok == true` for a compute read with no stage and for one at Fragment.
- **Green:** both report an error that names the pass. The existing raster tests, whose attachments carry no explicit stage, still pass.
- **Stop if:** a graph declared by `src/` is refused: it is a real defect of that pass, report it.
### Step 2 — Compare every placement with the final descriptor
- **Do:** point 4 of the solution.
- **Red:** none on the CPU; the control of RF41-1 plays this role on the device.
- **Green:** `metal_syntax_check` exits 0; the log of a normal run has no placement error (coordinator).
- **Stop if:** a real graph reports a mismatch: record the two sizes and stop.

## Verification
- Regression: the two probe cases and all existing graph tests.
- Formal: after Step 1 every barrier names at least one stage that the consumer can run. It follows from the declaration rule by cases on the pass type; no model is needed.
- CPU: full suite and `metal_syntax_check`. Device, coordinator only: RF41-1, and equal images and dumps against the parent revision, because no valid graph changes.

## Done when
1. `ctest --test-dir build/linux` and `cmake --build build/linux --target metal_syntax_check` exit 0 (writer).
2. `grep -rn computeEncoderStages src tests` prints nothing.
3. RF41-1 passes; images, dumps and counters equal those of the parent revision (coordinator). No new base is recorded.

## Rollback
The two steps are independent commits. Reverting Step 1 restores the planner branch and its field with it.

## Out of scope
- Frame barrier, group lifetimes, fusion rule: ticket 40. Policies and optimiser: ticket 50.
- Texture usage summed before culling (`metal_graph_executor.cpp:234-248`): follow-up of this ticket if a footprint is shown to change.

## Cold-read answer key
- Files touched: the 8 files of `owns`.
- First red test: `rf.41.stage_refused`, because the graph compiles with a consumer that waits at no stage.
- Command that proves the ticket is written: `phosphor_tests -tc="rf.41.*"` passes.
- Stops: a refused engine pass, a size mismatch on a real graph.
