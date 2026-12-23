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

## Owns
`src/rendergraph/optimizer/cost_model.{h,cpp}`, the files of ticket 40, the files named in step 2.

## Stop if
A test outside the nine of ticket 40 and the cost model tests changes its result.
