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

## Mutants
Each one changes one place of the final sources and fails the cases named here.

| Change | Fails |
|---|---|
| `planAliasing` keeps the lifetime of the pass, not of its render group | `rf.05.witnesses` W3 |
| a barrier stays at its pass instead of moving to where the render encoder opens | `rf.05.witnesses` "the first use of a transient waits where its render encoder opens", `rf.40.minimal_group`, "consumers inside a group are hoisted" |
| first uses planned in the order of the resources | "barriers minimal: first uses are planned in the order of the frame" |
| two accesses of one render group count as ordered | `rf.40.minimal_group` |
| a first use also waits in a queue barrier for its own compute encoder | "aliasing inside a compute encoder needs no queue barrier" |
| a second writer waits only for the writes of the first | `rf.05.witnesses` "a pass reads a buffer at a later stage than it writes it" |
| a barrier inside a render encoder is refused only after Fragment and Tile | "a barrier inside a render encoder is an error" |
| Tile is not replaced on the producer side, or on the consumer side | "tile stages are promoted" |
| `firstOnQueue` returns `position == 0` | `rf.40.first_on_queue` |
| `firstOnQueue` returns false | `rf.40.first_on_queue`, `rf.05.exhaustive`, `rf.05.oracle_controls`, `rf.05.witnesses` |

The first one passed every `rf.` case while the oracle credited barriers that no encoder receives.

## Owns
`src/rendergraph/optimizer/cost_model.{h,cpp}`, the files of ticket 40, the files named in step 2.

## Stop if
A test outside the nine of ticket 40 and the cost model tests changes its result. Three other cases change without a change in the plans of the engine: "default rules" and "custom rules" go with `BarrierRules`, a parameter that only ever had one value, and the case on a barrier inside a render encoder uses a producer that the old rule let through.
