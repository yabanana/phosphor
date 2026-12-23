# 40a — Plan barriers knowing the frame barrier, with a cost model that stays bounded

Step 4 of [40](40-graph-frame-barrier.md), after its steps 2 and 3. Contracts, tests and device gates are those of ticket 40.

## Why the first attempt stopped
With fewer waits more units overlap. `simulate` in `src/rendergraph/optimizer/cost_model.cpp` adds one sharing penalty per concurrent unit with no limit, so a unit that runs beside others can end later than if it had waited for them. `tests/test_graph_plan.cpp` states the opposite: "one queue: overlap only removes time".

## Decision (coordinator)
Fix the model first. The penalty of a unit is at most the time from its start to the latest end among the concurrent units.
Proof to keep in the commit message: let M be the latest end among the earlier units of the queue. start <= M, so end = start + ms + penalty <= M + ms. By induction the last end is at most the sum of the unit times.
Counterexample to the simpler bound `min(penalty, ms)`: a unit of 1 ms beside units that end 0.1 ms after its start may still end after M + ms.

## Steps
1. Red: a generated property test (random unit times, bounds and waits, one queue) finds a frame longer than the sum. Then the bound, then green. One commit.
2. Apply the saved patch `/private/tmp/claude-501/s/459788489989/scratchpad/w6C-ticket40-step4.patch` after reading it, and finish step 4 of ticket 40. Correct the comments that become false: `src/renderer/particle_light_rules.h`, `src/renderer/transparency_pass_rules.h`, `src/platform/metal/particle_passes.cpp` and the sentence on persistent imports in `CLAUDE.md`.
3. If a prediction changes in `docs/` or in a committed plan, say which. Do not regenerate plans: adoption needs a measurement.

## Open at merge (coordinator)
`CLAUDE.md`, architecture rules, still says that a written import "is treated as persistent and its first access waits for the previous frame". Replace the two sentences on imports with:

> The first encoder of each queue waits for all earlier work of that queue (`firstOnQueue`): nothing between frames depends on import flags. `ImportPerFrame` only keeps the size of a per-frame texture out of the plan key and labels the dump.

RF40-2 and RF40-3 have not been run. No CPU test fails when `encodeBarriers` loses the frame barrier: record the RF40-3 control (that block removed) before closing the ticket.

## Follow-up
`ImportPerFrame` decides nothing on a buffer or an acceleration structure, yet 73 buffer imports and one acceleration structure in `src` pass it and tests assert it. Remove it there and keep it on the two textures whose size follows the window ("Drawable", "Reconstructed HDR"). Those files are outside this ticket; the raw flags enter the plan key (`optimizer/plan.cpp`), so stored plans change their key.

## Mutants
Each one changes one place of the final sources and fails the cases named here.

| Change | Fails |
|---|---|
| `planAliasing` keeps the lifetime of the pass, not of its render group | `rf.05.witnesses` "two transients used inside one render group" |
| a barrier stays at its pass instead of moving to where the render encoder opens | `rf.05.witnesses` "the first use of a transient waits where its render encoder opens", `rf.40.minimal_group`, "consumers inside a group are hoisted" |
| first uses planned in the order of the resources | "barriers minimal: first uses are planned in the order of the frame" |
| two accesses of one render group count as ordered | `rf.40.minimal_group` |
| a first use also waits in a queue barrier for its own compute encoder | "aliasing inside a compute encoder needs no queue barrier" |
| a second writer waits only for the writes of the first | `rf.05.witnesses` "a pass between two writers of a buffer" |
| a pass that reads and writes a resource waits only at the stages of its reads | `rf.05.witnesses` "a pass between two writers of a buffer" |
| a first use waits only for the occupants at its own offset | `rf.05.witnesses` "two buffers reuse the two halves of a larger one" |
| Minimal takes a barrier as evidence without looking at its before-stages, or at its after-stages | "barriers minimal: a wait at another stage of the pass is no evidence of order" |
| a queue wait at the pass instead of the start of its render group, or a signal at the pass instead of the end | "barriers: a render group waits before its first pass and signals after its last" |
| `canJoin` ignores a pass that reads, or writes, what a member writes, or compares the last member only | `rf.05.witnesses` "a pass that uses a buffer written in a render group" |
| `canJoin` lets a shader write join an attachment of the group | `rf.05.witnesses` "a shader write does not join a group" |
| a barrier inside a render encoder is refused only after Fragment and Tile | "a barrier inside a render encoder is an error" |
| Tile is not replaced on the producer side, or on the consumer side | "tile stages are promoted" |
| `firstOnQueue` returns `position == 0` | `rf.40.first_on_queue` |
| `firstOnQueue` returns false | `rf.40.first_on_queue`, `rf.05.exhaustive`, `rf.05.oracle_controls`, `rf.05.witnesses` |

The first one passed every `rf.` case while the oracle credited barriers that no encoder receives.

## Owns
`src/rendergraph/optimizer/cost_model.{h,cpp}`, the files of ticket 40, the files named in step 2.

## Stop if
A test outside the nine of ticket 40 and the cost model tests changes its result. Four other cases change without a change in the plans of the engine: "default rules" and "custom rules" go with `BarrierRules`, a parameter that only ever had one value; the case on a barrier inside a render encoder uses a producer that the old rule let through; "unordered accesses of the same memory stay wide" becomes the case on evidence at another stage, which also fails when the before-stages are ignored.
