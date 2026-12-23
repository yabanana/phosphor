```json plan-ticket
{
 "id": "40",
 "title": "Render graph: one frame barrier per queue, group-wide lifetimes, no fusion of two shader writers",
 "epic": "R2",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"05","why":"its oracle holds the counterexamples and the violation counts this ticket sets to zero"},
  {"id":"07","why":"its case list and compare command are used on the parent revision"}
 ],
 "needs": ["owner","gpu-window","quiet-window"],
 "decisions": ["D03"],
 "lane": "render graph",
 "owns": ["bench/barrier_spike/barrier_spike.cpp","bench/barrier_spike/README.md","src/rendergraph/render_graph.h","src/rendergraph/barrier_plan.h","src/rendergraph/barrier_plan.cpp","src/rendergraph/aliasing.cpp","src/rendergraph/tbdr_passes.cpp","src/platform/metal/metal_graph_executor.cpp","src/platform/metal/denoise_passes.cpp","tests/graph_hazard_oracle.h","tests/test_graph_hazards.cpp","tests/test_barrier_plan.cpp","tests/test_render_graph.cpp","tests/test_blend_clip.cpp"],
 "shares": ["src/rendergraph/render_graph.h","src/rendergraph/barrier_plan.h","src/rendergraph/barrier_plan.cpp","src/rendergraph/aliasing.cpp","src/platform/metal/metal_graph_executor.cpp","src/platform/metal/denoise_passes.cpp","tests/graph_hazard_oracle.h","tests/test_graph_hazards.cpp","tests/test_barrier_plan.cpp","tests/test_render_graph.cpp","tests/test_blend_clip.cpp"],
 "size_waiver": "14 files: 7 engine files with few changed lines each (two of them comments only), the spike and its results table, and 5 test files whose expectations encode the old rule. The removal in the planner and the new barrier in the executor cannot land apart without an unsynchronised state.",
 "anchors": [
  {"file":"src/rendergraph/barrier_plan.cpp","find":"if (!written) continue; // read-only in the graph: no hazard between frames","why":"inside the per-import block that is removed"},
  {"file":"src/rendergraph/aliasing.cpp","find":"c.life     = compiled.lifetimes[r];","why":"lifetime of a placement candidate, widened to its render group"},
  {"file":"src/rendergraph/tbdr_passes.cpp","find":"if (contains(g.readNonAttachment, w.resource)) return false;","why":"the fusion rule gains the write-after-write case next to it"},
  {"file":"src/platform/metal/metal_graph_executor.cpp","find":"void MetalGraphExecutor::encodeBarriers(MTL4::CommandEncoder* encoder, u32 position) const {","why":"the one place every encoder path calls; emits the frame barrier"},
  {"file":"src/platform/metal/denoise_passes.cpp","find":"its cross-frame queue barrier before either physical side is used.","why":"comment that credits the graph with a barrier it does not emit"},
  {"file":"bench/barrier_spike/barrier_spike.cpp","find":"Result caseComputeToRender(Rig& r, const Barrier& b, bool fragmentReads) {","why":"producer and vertex and fragment consumers that the new cases reuse"},
  {"file":"src/rendergraph/barrier_plan.cpp","find":"if (ga != kNone && ga == gb) return a.resource == b.resource;","why":"Minimal takes two stages of one render group as ordered"}
 ],
 "tests": [
  {"id":"rf.40.first_on_queue","level":"L1","mutant":"return position == 0 from firstOnQueue: the first pass of the second queue is not reported"},
  {"id":"rf.40.minimal_group","level":"L1","mutant":"treat two accesses of one render group as ordered again: the fragment read of the old occupant is not waited for"}
 ],
 "gates": [
  {"id":"RF40-1","level":"L2","metric":"wrong repetitions of each barrier_spike case frame_to_compute, frame_to_vertex, frame_to_fragment and frame_to_mesh, variant q_all_all_both; producer in the previous commit; consumer once in the next encoder of the same commit and once in the next commit","threshold":"0 of 20 in each case","control":"variant none of each case reports at least 1 wrong repetition of 20"},
  {"id":"RF40-2","level":"L2","metric":"API validation messages on the case list of ticket 07, plus these runs: --resize-every 20; --debug-async-compute; the mesh path with --debug-meshlets 1; --debug-split-encoding --gpu-driven off; --upscaler temporal --metalfx-mode isolated; --tile-resolve --meshlet-cull frustum; --graph-scenario 0 to 3 with --graph-opt greedy","threshold":"0","control":"barrier_spike legality render_e_vertex_dispatch aborts with a validation message"},
  {"id":"RF40-3","level":"L2","metric":"image files that differ from the parent revision: the case list of ticket 07 and the runs of RF40-2, same mode and build type","threshold":"0","control":"the same comparison on a copy with one changed byte exits 1; a scratch build whose encodeBarriers skips the firstOnQueue block changes at least one image. If none changes, record that these images do not detect a missing frame barrier"},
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
Snapshot 81d38a9ce6b9.
- `src/rendergraph/barrier_plan.cpp:276-308`: a persistent import waits at the stages of its first access only (302-307). Witness W1 of ticket 05.
- An engine graph has this shape: two-phase meshlet culling with `--debug-meshlets` (`src/platform/metal/mesh_renderer.cpp`). "Meshlet check history" reads `Hi-Z history` at Blit (540-541), phase A reads it at Object (571), "Hi-Z final" writes it at Dispatch. The planned wait names Blit only. The Object read is ordered by the barrier of another resource, `graphFrame_` at Object and Mesh (570).
- Line 300: an import that the graph only reads leaves the loop, so the read side of a previous/next pair gets no barrier. Three pairs are covered by the barrier of the other side, because one pass uses both: `denoise_passes.cpp:199-200`, `shadow_passes.cpp:678`, `particle_passes.cpp:365-367`.
- The GI pair is not. "DDGI radiance trace" (`gi_passes.cpp:134`) reads only the previous atlases, before the pass that writes the next ones (136). It is ordered today because it also reads `DDGI states`, a persistent buffer written by the graph. Without that unrelated read the hazard is real (witness W2).
- `src/app/engine.cpp:2173-2187` recompiles without waiting for the GPU and `src/platform/metal/transient_heap.cpp:26` reuses the heap: the new barriers name only the stages of the new graph (witness W5).
- `src/rendergraph/aliasing.cpp:75`: lifetimes are per position, while attachment loads and stores act on the whole fused group (W3). `src/rendergraph/tbdr_passes.cpp:159-160`: `canJoin` does not compare writes with `writtenNonAttachment`; `barrier_plan.cpp:175` then drops the dependency (W4).
- `src/rendergraph/barrier_plan.cpp:137` (L04-05): under `BarrierPolicy::Minimal` two accesses of one resource in one render group count as ordered, whatever their stages. A fragment read followed by a vertex read leaves only Vertex in the wait of the next occupant. 5 of 4000 random graphs. The policy is used with `--graph-opt`, off by default.
- Proofs in `../proofs/`: `L13-graph-exhaustive.cpp`, `L04-hazard-enumeration.cpp` (random graphs, second queue, graph change), `L11-pool-barrier.cpp`, prototype `L04-frame-barrier.patch`.

## Contracts
- Pass order, dependencies, fusion of attachment-only groups, queue events, split fences and every barrier for a dependency inside a frame stay as they are, with one exception: a pass that writes a resource again waits for every access of its previous writer, not only for the writes. The barriers between frames used to hide some of these pairs. A search of the declarations in `src` finds one such pair: `mesh_renderer.cpp`, where phase A reads the meshlet lists at Object and Mesh and writes them at Object. "Meshlet B" now waits for `object|mesh` instead of `object`.
- SDK text of `barrierAfterQueueStages(after, before)`: `after` covers the earlier encoders of the queue, `before` the current encoder and the later ones. The two queues are ordered by events at the frame boundary (`metal_graph_executor.cpp:637-639` and `663-667`).
- One frame can be several graphics commits: async compute, split encoding and isolated MetalFX cut the submission. The frame barrier is in the first encoder of the queue, so it must also hold for encoders of later commits.
- A resource touched by the async queue is placed for the whole frame (`aliasing.cpp:77-80`): it never shares bytes with another resource.
- Minimal plans no barrier that Conservative does not plan, and each one names a subset of its stages and resources. It may leave a barrier out.
- An access waits for an earlier one in one scope: Encoder inside one compute encoder, Queue otherwise. The after-stages of a queue barrier cover "prior command encoders, and not for the current encoder" (`MTL4CommandEncoder.h`), so a queue barrier that names the accesses of its own encoder orders nothing for them.
- The executor encodes the barriers of a render encoder where it opens (`metal_graph_executor.cpp`, `encodeBarriers` with `group.firstPosition`). A planned barrier inside one is an error.
- The first encoder of a queue must record work: the driver drops an empty encoder, and whether its barriers then still hold was not measured.
- Recorded in `bench/barrier_spike/README.md`: validation accepts a queue barrier with all stages on both sides in render and compute encoders. Every data case there uses one command buffer and puts the barrier in the consumer encoder. Not recorded: an earlier commit as producer, a later encoder or commit as consumer, Object and Mesh. Step 1 measures them, with `MTL::StageAll` on both sides, and the executor encodes that same barrier.
- Naming Tile protects nothing (README). That the writes of a tile kernel complete at Fragment (`barrier_plan.h`) is an assumption, not a measurement. "On-tile material resolve" writes its outputs only at Tile: the `--tile-resolve` runs of RF40-2 and RF40-3 cover it.

## Solution
1. One pure function in `barrier_plan.h`: `bool firstOnQueue(const CompiledGraph&, u32 position)`, true when the position opens its encoder and no earlier encoder uses the same queue. No new field. `encodeBarriers` emits at such a position, before its early return for positions without planned barriers, one queue barrier with `MTL::StageAll` on both sides and visibility Device | ResourceAlias. Its four callers (raster group, split group, External boundary, compute position) need no change.
2. The first use of a transient waits only for earlier occupants of its bytes in the same frame: the loop skips the resource itself and the positions from its first use on, and adds nothing when no stage remains. Each earlier access goes to the scope that can order it, by the rule of the dependencies. Minimal leaves out an access that a planned barrier orders before another one of the list. The list of all accesses and the `crossQueue` flag disappear: async memory is never shared. The per-import block disappears for both policies.
3. `ordered` returns false for two accesses of one render group. Equal stages still merge, so only a pair with different stages widens a barrier.
4. `planAliasing` widens a candidate lifetime to the first and last position of its render groups, next to the rule for the second queue. `canJoin` refuses a write to a resource the group already wrote outside an attachment, and a non-attachment write to a resource the group wrote.

Rejected: option A of D03 (add the missing readers): the swapped pairs and the graph change stay uncovered. Rejected: storing the frame barrier in `CompiledGraph::barriers`, as the prototype patch does: 26 of 878 graph-related test cases change, against 9 with the barrier outside the list.

## Removable
33 lines of `barrier_plan.cpp` (276-308), the vector `all` and the `crossQueue` branches, the test case "barriers minimal: memory shared with another queue keeps the conservative stages" (its input cannot come from `planAliasing`), the test case "barriers minimal: persistent import waits for the maximal accesses of the previous frame" (its subject disappears), the need to use both sides of a swapped pair in one pass, and the violation counts of ticket 05.

## Callers, dependencies, risks
- Graph dump, report counter, cost model and tests read `CompiledGraph::barriers`. The frame barrier is constant and outside that list: dumps and the counter only lose the removed barriers.
- Cost model (`optimizer/cost_model.cpp:37-45`, `66-68`, `106-109`): it simulates one frame, so stages that a first use named only for the previous frame were charged as waits inside the frame. Predictions can decrease. Plan keys do not contain barriers. The four plans of `shaders/graph-plans.json` are already refused for another reason (L04-06): do not count that as a result of this ticket.
- Risk: less overlap between consecutive frames. In the two F16 dumps the frame is already nearly serialised (`@0` waits for six stages, `@7` for eight); a small forward graph is not. RF40-4 decides.
- If the barrier held only for its own encoder the change would be worse than today (1105 random graphs of 4000 with violations against 128). Hence Step 1 comes first.
- Not in the model: the encoders that MetalFX owns, and the cuts of the submission. The device runs of RF40-2 and RF40-3 cover them.

## Metrics
| Measure | Today | Target |
|---|---|---|
| Violating graphs, 3 passes 1 texture / 4 passes 1 texture / swapped pair | 20 / 364 / 4850 | 0 / 0 / 0 |
| Violating random graphs of 4000: 5 passes / 8 passes / 5 passes with async | 106 / 167 / 100 | 0 / 0 / 0 |
| Changes between unrelated random graphs with a reused heap, violating (same domains; not a frequency in the engine) | 933, 854, 688 | 0 |
| Queue barriers over 4000 graphs, 5 passes, frame barrier included | 10161 | 8899 |
| Violating graphs, 3 passes 1 texture, encoder barriers erased (control) | 320 | 304 |
| Same domain, queue barriers erased, frame barrier kept by the oracle (control) | 1273 | 1113, predicted by a model that reproduces 1672, 1273 and 304 |
| Violating random graphs of 4000 under Minimal | 5 | 0 |

These controls count the per-frame imports. The test no longer enumerates them: no code on the path of `compile()` reads `ImportPerFrame`, so their graphs repeat the persistent ones. It compiles 943 graphs of 3 passes and 8447 of 4, and its controls read 174 and 633. The persistent graphs alone give 729, 6561, 130 and 480, exactly the differences.

A scratch build of this design on the real portable sources reached these targets; it stored the position in a field instead of computing it. With one scope per access the planner's own part of the 8899 queue barriers falls from 4922 to 4399, to 4275 under Minimal with `Coloring`; the violations stay at 0. Compare code size with `./phosphor quality diff --base`.

## Steps
### Step 1 — Measure the barrier across commits and encoders
- **Do:** one case function in `barrier_spike.cpp`, four consumers: compute, vertex, fragment, object with mesh. The rig has one command buffer per run and no mesh pipeline: add the second and third commit and one object/mesh pipeline. Per repetition: commit 1 holds the slow compute producer; commit 2 follows without a CPU wait and holds an encoder that carries the barrier over trivial work; the consumer, without a barrier, is in the next encoder of commit 2 or in commit 3. The carrier alternates compute and render. Add the results to the README table.
- **Red:** RF40-1 control: `none` reports wrong repetitions in each case.
- **Green:** `q_all_all_both` reports 0 of 20 in each case, with and without validation (coordinator).
- **Stop if:** one wrong repetition with the barrier: D03 goes back to the owner. If `none` reports 0 for a consumer, that case proves nothing: make the producer slower or report it as open.
### Step 2 — Render groups: lifetimes, shader writers, Minimal
- **Do:** points 3 and 4 of the solution. W3 and W4 in `rf.05.witnesses` change from "hazard expected" to "none". Add `rf.40.minimal_group`: compute writes T; two fused raster passes read T, the first at Fragment, the second at Vertex; a later pass creates U on the bytes of T; compiled with Minimal.
- **Red:** W3 finds A and B at the same offset, W4 finds one render group, the Minimal case reports the fragment read of T against the first use of U.
- **Green:** all pass and the heap size of the four graph scenarios does not change.
- **Stop if:** a fused group of an engine dump of the parent revision splits.
### Step 3 — Emit the frame barrier
- **Do:** point 1. The oracle orders two frames only where `firstOnQueue` reports a position, with the barrier that the executor puts there. With a rule of its own it ordered the frames whatever the function answered, and no case between frames could fail (commit 992abddd). It counts a barrier of a render encoder only where that encoder opens. `rf.40.first_on_queue` checks the positions themselves.
- **Red:** `rf.40.first_on_queue`, on a graph whose second queue starts after position 0, with the function returning false.
- **Green:** `rf.05.exhaustive` and `rf.05.witnesses` report no violation. `rf.05.oracle_controls`: 943 compiled, 0 violating, 174 without encoder barriers, 633 without queue barriers. The old barriers are still there, so this step only adds order.
- **Stop if:** a violation remains, or a control differs from 174 or 633: explain the difference before writing a new number.
### Step 4 — Remove the rules the frame barrier replaces
- **Do:** point 2. Correct the comments that describe the old rule: `barrier_plan.h` (header text and `buildBarrierPlan`), `ImportPerFrame` and `BarrierPolicy` in `render_graph.h`, `denoise_passes.cpp`. Run the 3-pass enumeration also with Minimal and `Coloring`. Update the nine expectations below.
- **Red:** with the block deleted and the oracle without its frame barrier, `rf.05.exhaustive` fails.
- **Green:** no violation under both policies and the whole suite passes.
- **Stop if:** a test case outside the nine changes result.

| Test case | New expectation |
|---|---|
| aliased first use gets an aliasing barrier with the union of stages | position 2 waits for Dispatch only; nothing at position 0 |
| non-aliased transient first use still gets a queue barrier | deleted: the aliased first use case also checks that nothing waits at position 0 |
| aliasing inside a compute encoder adds an encoder-scope barrier first | only the encoder barrier remains; rename the case |
| a persistent import written every frame waits for the previous frame | deleted: the readback of the engine frame is a persistent import with one barrier |
| render graph: full compile of the engine frame | after Fragment, resources {0} |
| F16 20b L2 (`test_blend_clip.cpp`, "previous frame's copy before this frame's read") | the queue barrier for the previous copy is gone |
| barriers minimal: compute to raster alias … | no barrier at position 0; one narrowed barrier, not two |
| barriers minimal: persistent import … | deleted |
| barriers minimal: memory shared with another queue … | deleted |

## Verification
- Regression: the ticket 05 oracle with zero violations, its witnesses, both negative controls with their new numbers. `rf.05.exhaustive` contains the graphs of W1 (one texture, 4 passes), W2 and W7 (swapped pair, 3 passes). `rf.05.witnesses` holds W3 to W6 and other graphs that the enumeration does not contain. Run `../proofs/L04-hazard-enumeration.cpp` once for the second queue, with the frame barrier added to its model.
- "random graphs, stages are a subset of conservative" keeps its check that at least one barrier is narrowed.
- Formal: complete enumeration of the small domains. Assumptions: SDK meaning of the barrier (Step 1) and real work in every declared stage.
- CPU: full suite, `metal_syntax_check`. Device, coordinator only: RF40-1 to RF40-4, plus `--debug-graph-transients`.

## Done when
1. `ctest --test-dir build/linux` and `cmake --build build/linux --target metal_syntax_check` exit 0 (writer).
2. The violation counts of ticket 05 are zero and its controls read 174 and 633. RF40-1, RF40-2 and RF40-3 pass; RF40-4 is recorded against the noise band. If a preset regresses beyond it, the result goes to the owner before the merge.
3. New base recorded: sha of the parent, list of the changed captures (graph dumps and the `barriers` counter; no image). In each dump only barrier lines differ, and outside ReSTIR the label of `DI surfaces` (`[imported]` instead of `[imported, per-frame]`).
4. `CLAUDE.md`, architecture rules: the sentence that a written import "is treated as persistent and its first access waits for the previous frame" is replaced by the frame barrier rule (coordinator, at merge).

## Rollback
One commit per step. Revert Step 4 alone to restore the old barriers beside the new one; revert Step 3 only after Step 4. Restore the counts of ticket 05 and the `CLAUDE.md` sentence with them.

## Out of scope
- Stage validation at declaration: ticket 41. Graph key: ticket 70. The refused plans of `shaders/graph-plans.json`: L04-06, no ticket while the optimiser stays off by default. Dropping barriers already covered by an earlier one (21 of 53 and 23 of 55 in the two dumps): only after a measured gain.

## Cold-read answer key
- Files touched: the 14 files of `owns`.
- First red test: `rf.05.witnesses` with W3 expected clean, because A and B share offset 0 inside one encoder.
- Command that proves the ticket is written: `phosphor_tests -tc="rf.05.*,rf.40.*"` without violations.
- Stops: a wrong repetition in Step 1, a split engine group, a violation, a control that is not explained, a changed test outside the nine cases.
