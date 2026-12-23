```json plan-ticket
{
 "id": "05",
 "title": "Render graph: an independent hazard oracle as a CPU test, with today's violations recorded",
 "epic": "R0",
 "kind": "harness",
 "roadmap": [],
 "blocked_by": [],
 "needs": [],
 "decisions": [],
 "lane": "render graph proofs",
 "owns": [
  "tests/graph_hazard_oracle.h",
  "tests/test_graph_hazards.cpp",
  "tests/CMakeLists.txt"
 ],
 "shares": [
  "tests/CMakeLists.txt"
 ],
 "anchors": [
  {
   "file": "src/rendergraph/barrier_plan.cpp",
   "find": "if (!written) continue; // read-only in the graph",
   "why": "the previous side of a swapped pair leaves the planner here (witness W2)"
  },
  {
   "file": "src/rendergraph/barrier_plan.cpp",
   "find": "Persistent imports: previous frame's accesses",
   "why": "the block that covers only the first access (witness W1)"
  },
  {
   "file": "src/rendergraph/render_graph.cpp",
   "find": "if (options.sizer) c.aliasing = planAliasing(",
   "why": "lifetimes per position, not per render group (witness W3)"
  },
  {
   "file": "src/rendergraph/tbdr_passes.cpp",
   "find": "bool canJoin(const GroupState& g",
   "why": "fusion rule that misses shader write after shader write (witness W4)"
  },
  {
   "file": "src/platform/metal/transient_heap.cpp",
   "find": "if (heap_ && heap_->size() >= bytes) return true;",
   "why": "the heap survives a graph change (witness W5)"
  },
  {
   "file": "tests/CMakeLists.txt",
   "find": "test_render_graph.cpp",
   "why": "the new test file is listed next to it"
  }
 ],
 "tests": [
  {
   "id": "rf.05.oracle_controls",
   "level": "L1",
   "mutant": "make the oracle treat every pair of nodes as ordered: it reports 0 instead of 20, 1273 and 320"
  },
  {
   "id": "rf.05.witnesses",
   "level": "L1",
   "mutant": "drop the \"same render group and different resource\" rule of the oracle: W3 reports no hazard and the test fails"
  },
  {
   "id": "rf.05.exhaustive",
   "level": "L1",
   "mutant": "in barrier_plan.cpp, in the persistent-import block, replace \"after |= stagesOf(\" with \"after = stagesOf(\": the counts become 660 / 5434 instead of 364 / 4850 (run for this ticket)"
  }
 ],
 "gates": [],
 "state": "draft"
}
```

## Classification
- L13-01 and L04-01 (persistent imports, swapped pairs, graph change), L04-02 (two transients share bytes in one render encoder), L04-03 (two shader writes fused in one render encoder): all S2, priority P1, proven on the model with the real C++.
- Nature: tests only. Ticket 40 is the bugfix. No engine file changes. Two graphs of the engine have the shape of L13-01 (W6, W7); a barrier for another resource covers them today, so no failure is claimed.

## Objective
The CPU test suite decides, independently of the planner, whether every conflicting pair of accesses is ordered over consecutive frames, and records the exact violations that exist today.

## Evidence
- `src/rendergraph/barrier_plan.cpp:276-308` (snapshot 81d38a9ce6b9): for a persistent import only the stages of the first access wait (lines 302-303). The read-only side of a swapped pair is skipped (line 300).
- `src/rendergraph/render_graph.cpp:610`: `planAliasing` receives lifetimes per position, while attachment load and store cover the whole fused group.
- `src/rendergraph/tbdr_passes.cpp:159-160`: `canJoin` compares writes with `readNonAttachment`, not with `writtenNonAttachment`.
- `src/platform/metal/transient_heap.cpp:26`: the heap is reused after a recompilation; the new barriers name only the stages of the new graph.
- Existing proofs: `../proofs/L13-graph-exhaustive.cpp` (every graph of a small domain) and `../proofs/L04-hazard-enumeration.cpp` (random graphs with buffers and fusion).
- Engine graph 1, `--debug-meshlets` with two-phase culling (`src/platform/metal/mesh_renderer.cpp:539-545,571,640`): "Meshlet check history" reads the Hi-Z history at Blit, phase A reads it at Object, "Hi-Z final" writes it at Dispatch. The barrier between frames names Blit only. The Dispatch to Object|Mesh barrier of the frame lists (line 570) covers the Object read.
- Engine graph 2, DDGI (`src/platform/metal/gi_passes.cpp:134-136`): "DDGI radiance trace" reads the previous atlases before the pass that writes the current ones, so their barrier comes too late. The barrier of the persistent buffer "DDGI states" covers the read.
- The seven witnesses below were run for this ticket on the real sources: each one reports its hazard today and none after `../proofs/L04-frame-barrier.patch`. W6 and W7 report none today when the covering resource is added.

| Id | Graph (64x64 RGBA8Unorm; passes in declaration order; every pass has a side effect) | Hazard reported today |
|---|---|---|
| W1 | persistent texture H: compute reads H at Dispatch; raster reads H at Vertex; compute writes H | write of frame n to the Vertex read of frame n+1 |
| W2 | imports previous and next exchange memory every frame: raster reads previous at Vertex; compute writes next | write of next to the read of previous, and the reverse order read to write |
| W3 | raster clears A in slot 0; raster samples A at Fragment and clears K in slot 0; raster clears B in slot 1; compute reads B and K | passes 2 and 3 fuse, A and B both get bytes [0, 16384) |
| W4 | per-frame buffer S: raster clears c0 in slot 0 and writes S at Fragment; raster clears c1 in slot 1 and writes S at Fragment | both passes fuse, the two writes of S are unordered |
| W5 | frame 0 runs graph X (compute writes T, compute reads T); frames 1 and 2 run graph Y (raster clears U, raster samples U at Fragment); same heap | Dispatch accesses of T to the Fragment accesses of U |
| W6 | persistent texture H: blit pass reads H at Blit; raster reads H at Object; compute writes H | write of frame n to the Object read of frame n+1 |
| W7 | previous and next exchange memory every frame: compute reads previous and writes per-frame buffer R; a second compute pass reads R and previous and writes next | write of next to the read of previous in the first pass |

## Contracts
- The planner, its policies and every barrier it emits stay as they are.
- The oracle reads only the public result of `compile()`: `order`, `barriers`, `encoderOfPosition`, `groupOfPosition`, `aliasing.placements`, plus the passes and resources of the graph. It calls no function of `barrier_plan.h`.
- Barrier meaning (SDK text of `barrierAfterQueueStages`): a queue barrier encoded in encoder e orders the after-stages of every earlier encoder of the queue, in this and earlier frames, before the before-stages of e from that position on and of every later encoder. An encoder barrier orders earlier passes of the same encoder before later ones.
- Waiting at Vertex, Object or Mesh also holds the Fragment work of the same pass; waiting at Object also holds Mesh. Attachments of one render group on the same resource are ordered by tile memory. Every other access of the group is not.
- Two accesses conflict when at least one writes and they touch the same memory: same resource, the two sides of a swapped pair in alternating frames, or overlapping placements. A `ImportPerFrame` resource has different memory in each frame. A transient without a placement has no memory to share.

## Solution
`tests/graph_hazard_oracle.h` holds one function: `std::vector<Hazard> findHazards(std::span<const FrameGraph> frames, std::span<const SwappedPair> swaps)`, where `FrameGraph` is a pair of pointers (graph, compiled). Nodes are (frame, position, stage), with stages Vertex, Object, Mesh and Fragment in raster passes, Dispatch and Blit in the others. Barriers give edges; the transitive closure gives the order; every conflicting pair without a path is a `Hazard` (first access, second access, same frame or not, same group or not, aliased or not). Passing one graph three times is the normal case; passing two different graphs is W5.

`tests/test_graph_hazards.cpp` holds the witnesses, the enumeration and the expected counts next to each check. Those counts are the "violation table" that ticket 40 sets to zero.

Rejected: importing the two proof files as they are. They print text, duplicate each other and cannot fail. Rejected: random graphs in the default run; the small domain is complete and needs no seed. Rejected: the two wide domains in the suite; they take 33 s and stay in `../proofs/L13-graph-exhaustive.cpp`.

## Removable
Nothing in this ticket. After ticket 40, the characterised counts and the comments that explain them.

## Callers, dependencies, risks
- Consumer: ticket 40 (graph-frame-barrier). Ticket 50 removes the Minimal policy; this test uses only the engine policy (Conservative, Greedy), so the order of 40 and 50 does not matter here.
- Risk: the oracle repeats an error of the planner. The two negative controls and the hand-written witnesses reduce it.

## Metrics
Violating graphs / compiled graphs, three frames, engine policy:

| Domain | Today | Time, Debug build, one core |
|---|---|---|
| 3 passes, 1 texture | 20 / 1672 | 0.05 s |
| 4 passes, 1 texture | 364 / 15008 | 0.45 s |
| 3 passes, swapped pair | 4850 / 12167 | 0.46 s |

Target: the same counts, exactly. Times measured without sanitizers.

Since ticket 40 the first two domains leave out the per-frame import, whose graphs repeat the persistent ones: 943 and 8447 compiled graphs, 0 violating.

## Steps
### Step 1 — Oracle and its controls
- **Do:** write `findHazards` and `rf.05.oracle_controls`: enumerate 3 passes and 1 texture, then again after erasing every queue barrier, then after erasing every encoder barrier from the compiled result. Enumeration domain: each pass is compute or raster; the texture is transient, persistent or per-frame; each pass does nothing, reads at one stage, writes, or reads and writes; a raster write is a colour attachment, and a raster pass without one clears a private dummy.
- **Red:** with `findHazards` returning an empty list the test builds and reports 0 instead of 20, 1273 and 320.
- **Green:** 20 of 1672 unmodified, 1273 without queue barriers, 320 without encoder barriers.
- **Stop if:** the compiled count is not 1672: the enumeration differs from the described domain.

### Step 2 — Witnesses
- **Do:** build W1 to W7 and check that the listed hazard is present, by pass name and resource name.
- **Red:** before the group and placement rules exist in the oracle, W3 and W4 report no hazard.
- **Green:** seven hazards found. None in three more graphs: raster clears A, compute reads A; W6 with a per-frame buffer written first at Dispatch and read by the raster pass at Object|Mesh; W7 with a persistent buffer read by the first pass and rewritten between the two.
- **Stop if:** in W3 the second and third pass are not in the same render group.

### Step 3 — Exhaustive counts
- **Do:** add the other two domains and their counts. A failure prints the first graph in one line.
- **Red:** with expected counts of zero the test fails with 364 and 4850.
- **Green:** the counts of the table above.
- **Stop if:** a count differs while the planner is unchanged: report the graph, do not edit the counts.

## Verification
- Regression: the two controls prove that the oracle can fail; the witnesses are the counterexamples of ticket 40.
- Formal: complete enumeration of the stated domains. Assumption: the SDK meaning of queue barriers above. If a barrier held only for its own encoder, 4 passes and 1 texture would give 588 violations today.
- Known gap of the enumeration: raster passes write from slot 0, so two passes that write different textures never fuse. W3 and W4 cover fusion by hand; W6 covers Blit and Object by hand.
- CPU: Debug, and the sanitizer preset once. Device: none. `./phosphor quality review --base <parent>` reports no new diagnostic.

## Done when
1. `cmake --build build/linux --target phosphor_tests` exits 0 without new warnings.
2. `build/linux/tests/phosphor_tests -tc="rf.05.*"` passes (path of the build in use).
3. `git diff --stat` shows no file under `src/`.

## Rollback
Revert the commit. If ticket 40 is already merged, it loses its regression test: revert it first or keep this ticket.

## Out of scope
- The fix: ticket 40. The Minimal policy and the optimiser: ticket 50. Missing or impossible stages: ticket 41.
- Blit, Object, Mesh and Tile in the enumeration, and the second queue: not planned. `../proofs/L04-hazard-enumeration.cpp` is the evidence for the second queue.

## Cold-read answer key
- Files touched: the oracle header, the test file, one line of `tests/CMakeLists.txt`.
- First red test: `rf.05.oracle_controls` reports 0 because the stub finds nothing.
- Command that proves the ticket is written: the filtered `phosphor_tests` run.
- Stops: a compiled count or a violation count that differs with an unchanged planner.
