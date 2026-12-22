```json plan-ticket
{
 "id": "40",
 "title": "Render graph: one frame barrier per queue, group-wide lifetimes, no fusion of two shader writers",
 "epic": "R2",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"05","why":"its oracle holds the counterexamples and the violation table this ticket sets to zero"},
  {"id":"07","why":"its case list and compare command are used on the parent revision"},
  {"id":"50","why":"it removes the Minimal policy, the cost model and their tests from the lines and expectations this ticket rewrites"}
 ],
 "needs": ["owner","gpu-window","quiet-window"],
 "decisions": ["D03"],
 "lane": "render graph",
 "owns": ["bench/barrier_spike/barrier_spike.cpp","bench/barrier_spike/README.md","src/rendergraph/barrier_plan.h","src/rendergraph/barrier_plan.cpp","src/rendergraph/aliasing.cpp","src/rendergraph/tbdr_passes.cpp","src/platform/metal/metal_graph_executor.cpp","src/platform/metal/denoise_passes.cpp","tests/graph_hazard_oracle.h","tests/test_graph_hazards.cpp","tests/test_barrier_plan.cpp","tests/test_render_graph.cpp","tests/test_blend_clip.cpp"],
 "shares": ["src/rendergraph/barrier_plan.h","src/rendergraph/barrier_plan.cpp","src/rendergraph/aliasing.cpp","src/platform/metal/metal_graph_executor.cpp","src/platform/metal/denoise_passes.cpp","tests/graph_hazard_oracle.h","tests/test_graph_hazards.cpp","tests/test_barrier_plan.cpp","tests/test_render_graph.cpp","tests/test_blend_clip.cpp"],
 "size_waiver": "13 files: 6 engine files with few changed lines each, the spike and its results table, and 5 test files whose expectations encode the old rule. The removal in the planner and the new barrier in the executor cannot land apart without an unsynchronised state.",
 "anchors": [
  {"file":"src/rendergraph/barrier_plan.cpp","find":"if (!written) continue; // read-only in the graph: no hazard between frames","why":"inside the per-import block that is removed"},
  {"file":"src/rendergraph/aliasing.cpp","find":"c.life     = compiled.lifetimes[r];","why":"lifetime of a placement candidate, widened to its render group"},
  {"file":"src/rendergraph/tbdr_passes.cpp","find":"if (contains(g.readNonAttachment, w.resource)) return false;","why":"the fusion rule gains the write-after-write case next to it"},
  {"file":"src/platform/metal/metal_graph_executor.cpp","find":"void MetalGraphExecutor::encodeBarriers(MTL4::CommandEncoder* encoder, u32 position) const {","why":"the one place every encoder path calls; emits the frame barrier"},
  {"file":"src/platform/metal/denoise_passes.cpp","find":"its cross-frame queue barrier before either physical side is used.","why":"comment that credits the graph with a barrier it does not emit"},
  {"file":"bench/barrier_spike/barrier_spike.cpp","find":"Result caseComputeToRender(Rig& r, const Barrier& b, bool fragmentReads) {","why":"producer and vertex and fragment consumers that the new cases reuse"}
 ],
 "tests": [
  {"id":"rf.40.first_on_queue","level":"L1","mutant":"return position == 0 from firstOnQueue: the first pass of the second queue is not reported"}
 ],
 "gates": [
  {"id":"RF40-1","level":"L2","metric":"wrong repetitions of each barrier_spike case frame_to_compute, frame_to_vertex, frame_to_fragment and frame_to_mesh, variant q_all_all_both, producer in the previous commit","threshold":"0 of 20 in each case","control":"variant none of each case reports at least 1 wrong repetition of 20"},
  {"id":"RF40-2","level":"L2","metric":"API validation messages on the case list of ticket 07, plus three runs of this ticket: --resize-every 20, --debug-async-compute, and the mesh path with --debug-meshlets 1","threshold":"0","control":"barrier_spike legality render_e_vertex_dispatch aborts with a validation message"},
  {"id":"RF40-3","level":"L2","metric":"image files that differ from the parent revision, case list of ticket 07, same mode and build type","threshold":"0","control":"the same comparison on a copy with one changed byte exits 1"},
  {"id":"RF40-4","level":"L3","metric":"GPU frame span p50 at saturated clocks, parent and change interleaved, on the simple forward bench and the Sponza preset","threshold":"open:noise band measured on the parent in the first quiet window","control":"--debug-gpu-cost adds a known cost that the comparison must report"}
 ],
 "state": "draft"
}
```

## Classification
| Finding | Severity | Priority | Nature | Certainty |
|---|---|---|---|---|
| L04-01, L13-01 hazards between frames (Steps 1, 3, 4) | S2 | P1 | bugfix of a latent defect; Step 4 also removes code | proven on the model with the real C++; no failure observed on the device |
| L04-02 shared bytes in one render encoder, L04-03 fused shader writers (Step 2) | S2 | P1 | bugfix | proven on the model; no engine graph reaches them |
| L11-09 particle pools depend on two uses in one pass (Step 4) | S3 | P1 | contract change: the constraint disappears | deduced from the source, modelled |

## Objective
Every conflicting pair of accesses is ordered, inside a frame and between consecutive frames, by a rule that does not depend on what an import declares.

## Evidence
Snapshot 81d38a9ce6b9; ticket 50 shifts these lines.
- `src/rendergraph/barrier_plan.cpp:276-308`: a persistent import waits at the stages of its first access only (302-307). Witness W1 of ticket 05.
- An engine graph has this shape: two-phase meshlet culling with `--debug-meshlets` (`src/platform/metal/mesh_renderer.cpp`). "Meshlet check history" reads `Hi-Z history` at Blit (540-541), phase A reads it at Object (571), "Hi-Z final" writes it at Dispatch. The planned wait names Blit only. The Object read is ordered by the barrier of another resource, `graphFrame_` at Object and Mesh (570).
- Line 300: an import that the graph only reads leaves the loop, so the read side of a previous/next pair gets no barrier. Three pairs are covered by the barrier of the other side, because one pass uses both: `denoise_passes.cpp:199-200`, `shadow_passes.cpp:678`, `particle_passes.cpp:365-367`.
- The GI pair is not. "DDGI radiance trace" (`gi_passes.cpp:134`) reads only the previous atlases, before the pass that writes the next ones (136). It is ordered today because it also reads `DDGI states`, a persistent buffer written by the graph. Without that unrelated read the hazard is real (witness W2).
- `src/app/engine.cpp:2173-2187` recompiles without waiting for the GPU and `src/platform/metal/transient_heap.cpp:26` reuses the heap: the new barriers name only the stages of the new graph (witness W5).
- `src/rendergraph/aliasing.cpp:75`: lifetimes are per position, while attachment loads and stores act on the whole fused group (W3). `src/rendergraph/tbdr_passes.cpp:159-160`: `canJoin` does not compare writes with `writtenNonAttachment`; `barrier_plan.cpp:175` then drops the dependency (W4).
- Proofs in `../proofs/`: `L13-graph-exhaustive.cpp`, `L04-hazard-enumeration.cpp` (random graphs, second queue, graph change), `L11-pool-barrier.cpp`, prototype `L04-frame-barrier.patch`.

## Contracts
- Pass order, dependencies, fusion of attachment-only groups, queue events and every barrier between two passes of one frame stay as they are.
- SDK text of `barrierAfterQueueStages(after, before)`: `after` covers the earlier encoders of the queue, `before` the current encoder and the later ones. The two queues are ordered by events at the frame boundary (`metal_graph_executor.cpp:637-639` and `663-667`); this ticket does not touch them.
- Recorded in `bench/barrier_spike/README.md`: validation accepts a queue barrier with all stages on both sides in render and compute encoders. Every data case there uses one command buffer and puts the barrier in the consumer encoder. Not recorded: an earlier commit as producer, a later encoder as consumer, Object and Mesh. Step 1 measures them. `StageExternal` (`render_graph.h:44`) names every stage except Tile, whose writes complete at Fragment (`defaultBarrierRules`).

## Solution
1. One pure function in `barrier_plan.h`: `firstOnQueue(graph, compiled, position)`, true when no earlier position uses the same queue. No new field: the answer follows from the order. `encodeBarriers` emits, before the planned barriers of such a position, one queue barrier with `StageExternal` on both sides and visibility Device | ResourceAlias. All four encoder paths already call this function.
2. The first use of a transient waits only for earlier occupants of its bytes in the same frame. The per-import block disappears.
3. `planAliasing` widens a candidate lifetime to the first and last position of its render groups, next to the existing rule for the second queue. `canJoin` refuses a write to a resource the group already wrote outside an attachment, and a non-attachment write to a resource the group wrote.

Rejected: option A of D03 (add the missing readers): it leaves the swapped pairs and the graph change uncovered. Rejected: storing the frame barrier in `CompiledGraph::barriers`, as the prototype patch does: 26 of 878 graph-related test cases then change, against 9 with the barrier outside the list (before ticket 50, which removes 3 of the 9).

## Removable
33 lines of `barrier_plan.cpp` (276-308), the rule "persistent and written" for imports, the need to use both sides of a swapped pair in one pass, and the violation table of ticket 05.

## Callers, dependencies, risks
- Graph dump, report counter and tests read `CompiledGraph::barriers`. The frame barrier is constant and outside that list, so dumps lose the removed barriers and gain nothing.
- Risk: less overlap between consecutive frames. In the two F16 dumps the frame is already nearly serialised (`@0` waits for six stages, `@7` for eight); a small forward graph is not. RF40-4 decides. If the barrier held only for its own encoder the change would be worse than today (1105 random graphs of 4000 with violations against 128). Hence Step 1 comes first. The model does not cover External passes that own their encoders, or render passes split over command buffers (ticket 51).

## Metrics
| Measure | Today | Target |
|---|---|---|
| Violating graphs, 3 passes 1 texture / 4 passes 1 texture / swapped pair | 20 / 364 / 4850 | 0 / 0 / 0 |
| Violating random graphs of 4000: 5 passes / 8 passes / 5 passes with async | 106 / 167 / 100 | 0 / 0 / 0 |
| Changes between unrelated random graphs with a reused heap, violating (same domains; not a frequency in the engine) | 933, 854, 688 | 0 |
| Queue barriers over 4000 graphs, 5 passes, frame barrier included | 10161 | 8899 |

A scratch build of this design on the real portable sources reached these targets; it stored the position in a field instead of computing it. Compare code size with `./phosphor quality diff --base`.

## Steps
### Step 1 — Measure the barrier across commits and encoders
- **Do:** one case function in `barrier_spike.cpp`, four consumers: compute, vertex, fragment, object with mesh. Per repetition: commit 1 holds the slow compute producer; commit 2 follows without a CPU wait and holds an encoder that carries the barrier over trivial work, then the consumer in the next encoder without a barrier. The carrier alternates compute and render. Add the results to the README table.
- **Red:** RF40-1 control: `none` reports wrong repetitions in each case.
- **Green:** `q_all_all_both` reports 0 of 20 in each case, with and without validation (coordinator).
- **Stop if:** one wrong repetition with the barrier: D03 goes back to the owner. If `none` reports 0 for a consumer, that case proves nothing: make the producer slower or report it as open.
### Step 2 — Render groups: lifetimes and shader writers
- **Do:** point 3 of the solution; W3 and W4 in `rf.05.witnesses` change from "hazard expected" to "none".
- **Red:** with the new expectation W3 finds A and B at the same offset and W4 finds one render group.
- **Green:** both pass and the heap size of the four graph scenarios does not change.
- **Stop if:** a fused group of an engine dump of the parent revision splits.
### Step 3 — Emit the frame barrier
- **Do:** point 1; the oracle adds the same barrier at each position where `firstOnQueue` holds.
- **Red:** `rf.40.first_on_queue`, on a graph with an async pass, with the function returning false; the oracle still reports 20, 364 and 4850.
- **Green:** the table of ticket 05 is zero. The old barriers are still there, so this step only adds order.
- **Stop if:** a count stays above zero.
### Step 4 — Remove the rules the frame barrier replaces
- **Do:** delete the per-import block; skip the resource itself and later positions in the first-use loop; add no barrier when no stage remains. Correct the comment in `denoise_passes.cpp`. Update six expectations: `test_barrier_plan.cpp` (aliased first use, non-aliased first use, aliasing in a compute encoder, persistent import), `test_render_graph.cpp` (engine frame), `test_blend_clip.cpp` (F16 20b L2: the frame barrier covers the previous copy).
- **Red:** with the block deleted and the oracle blind to the frame barrier, `rf.05.exhaustive_small` fails.
- **Green:** the table stays at zero and the whole suite passes.
- **Stop if:** a test outside those six cases changes result.

## Verification
- Regression: ticket 05 oracle with a zero table, five witnesses, both negative controls. Run `../proofs/L04-hazard-enumeration.cpp` once for the second queue, with the frame barrier added to its model. Formal: complete enumeration of the small domains. Assumptions: SDK meaning of the barrier (Step 1) and real work in every declared stage. CPU: full suite, `metal_syntax_check`. Device, coordinator only: RF40-1 to RF40-4, plus `--debug-graph-transients`.

## Done when
1. `ctest --test-dir build/linux` and `cmake --build build/linux --target metal_syntax_check` exit 0 (writer).
2. The violation table of ticket 05 holds only zeros. RF40-1, RF40-2 and RF40-3 pass; RF40-4 is recorded against the noise band. If a preset regresses beyond it, the result goes to the owner before the merge.
3. New base recorded: sha of the parent, list of the changed captures (graph dumps and the `barriers` counter; no image). In each dump only barrier lines differ.
4. `CLAUDE.md`, architecture rules: the sentence that a written import "is treated as persistent and its first access waits for the previous frame" is replaced by the frame barrier rule (coordinator, at merge).

## Rollback
One commit per step. Revert Step 4 alone to restore the old barriers beside the new one; revert Step 3 only after Step 4. Restore the table of ticket 05 and the `CLAUDE.md` sentence with them.

## Out of scope
- Stage validation at declaration: ticket 41. Split encoding: ticket 51. Graph key: ticket 70. Dropping barriers already covered by an earlier one (21 of 53 and 23 of 55 in the two dumps): follow-up of this ticket, only after a measured gain.

## Cold-read answer key
- Files touched: the 13 files of `owns`.
- First red test: `rf.05.witnesses` with W3 expected clean, because A and B share offset 0 inside one encoder.
- Command that proves the ticket is written: `phosphor_tests -tc="rf.05.*,rf.40.*"` with a zero table.
- Stops: a wrong repetition in Step 1, a split engine group, a count above zero, a changed test outside the six cases.
