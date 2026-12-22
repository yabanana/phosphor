```json plan-ticket
{
 "id": "95",
 "title": "Lighting buffers: allocate what the mode and the used views need",
 "epic": "R6",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its tool and case list capture the parent revision, memory report included"} ],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "lighting",
 "owns": ["src/renderer/lighting_buffers.h","src/platform/metal/direct_lighting_passes.cpp","src/platform/metal/gi_passes.cpp","src/platform/metal/shadow_passes.cpp","tests/test_lighting_buffers.cpp","tests/CMakeLists.txt"],
 "shares": ["src/platform/metal/direct_lighting_passes.cpp","src/platform/metal/gi_passes.cpp","src/platform/metal/shadow_passes.cpp","tests/CMakeLists.txt"],
 "anchors": [
  {"file":"src/platform/metal/direct_lighting_passes.cpp","find":"if(pixels>pixelCapacity){for(u32 v=0;v<4;++v)history.invalidate(v,\"DI allocation growth\");pixelCapacity=pixels;","why":"all DI buffers, every mode, four views"},
  {"file":"src/platform/metal/direct_lighting_passes.cpp","find":"if(ris)g.addPass(\"DI history snapshot\",PassType::Blit,","why":"the copy that a swap replaces"},
  {"file":"src/platform/metal/gi_passes.cpp","find":"const u64 reservoirPixels=options.gi==GiMode::DDGI?1u:pixels;","why":"the existing single-element stand-in"},
  {"file":"src/platform/metal/gi_passes.cpp","find":"if(reuse)g.addPass(\"GI history snapshot\",PassType::Blit,","why":"the copy that a swap replaces"},
  {"file":"src/platform/metal/shadow_passes.cpp","find":"v.previous=lighting::buffer(c,capacity*sizeof(GPUShadowHistory),\"Solar visibility history read\");","why":"two histories for each of four views"}
 ],
 "tests": [
  {"id":"rf.95.plan_per_mode","level":"L1","mutant":"give the clustered mode the ReSTIR counts: 13 full reservoirs where 0 are expected"},
  {"id":"rf.95.unused_view_owns_nothing","level":"L1","mutant":"count MaxViews instead of the used views: 4 histories where 1 is expected"}
 ],
 "gates": [
  {"id":"RF95-1","level":"L2","metric":"pixels that differ from the parent revision, case list of ticket 07 plus every lighting mode, one and two views, with resizes","threshold":"0","control":"the swap omitted in one frame: must differ in ReSTIR"},
  {"id":"RF95-2","level":"L2","metric":"allocated bytes of the RayTracing category at 1920x1080 per mode","threshold":"the values of the Metrics table, rounded up to the allocation size","control":"the build before this ticket: the initial values"},
  {"id":"RF95-3","level":"L2","metric":"GPU allocations during measured frames","threshold":"0 (rule O7)","control":"a second view first used inside the measured frames: must be reported"}
 ],
 "state": "draft"
}
```

## Classification
L08-07 · S3 · P2 · optimisation of memory, behaviour-preserving for the image · certainty: deduced from the source (static count of the allocations).

## Objective
A lighting mode allocates only the buffers it reads, only for views that have been drawn.

## Evidence
- 3 frame slots (`src/platform/metal/metal_context.h:25`), 4 views (`src/renderer/history_registry.h:12`), all allocated at the first frame.
- DI: `reserve` (`src/platform/metal/direct_lighting_passes.cpp:184`) creates 3 reservoirs and 1 surface per slot and 1 of each per view, also in clustered and brute-force modes, which never read a reservoir (:401-407, :416).
- GI: `reserve` (`src/platform/metal/gi_passes.cpp:93`) creates 13 reservoirs in cache and ReSTIR modes; the cache mode has no temporal pass (:141-145). DDGI already uses one element.
- Sun: 8 histories and 3 surfaces (`src/platform/metal/shadow_passes.cpp:217-228`), also with shadows off.
- DI and GI copy the temporal result into the history at the end of the frame (:416 and :164). The sun swaps two pointers instead (`ShadowPasses::prepareFrame`).

## Contracts
- Kept: the history of a view survives frames in which another view is drawn; growth invalidates every history; a history is written only by a completed frame order.
- Kept: argument tables always bind a valid buffer. A mode that does not use one binds a single element, as DDGI does today.
- Kept: no allocation in measured frames for a view that was already drawn (rule O7); buffers come from `context.memory()`.
- Kept: `lighting_check_di` always binds `spatial` (:414), `bindCommon` always binds `fresh` and the view history (:318).
- Rely on: the solar history is the working model for a persistent buffer that is swapped (`shadow_passes.cpp:675-683,701`).

## Solution
A portable constexpr function `lightingBufferPlan(shadows, direct, gi)` returns how many full-size buffers of each kind exist per slot and per view. The three `reserve` functions read it; a count of 0 means one element. Views are allocated on first use. Temporal output goes directly into the view's "next" buffer and the two pointers swap, so the snapshot copies disappear.

Rejected for now: `fresh` and `spatial` as graph transients. It would save two more copies of each, but the independent checkers and the readbacks bind them outside the graph. It is a separate step after a measurement. Rejected: fewer frame slots: they protect data still read by the GPU.

## Removable
Two blit passes per frame in ReSTIR modes; 13 full reservoirs in DI modes without reuse; the buffers of up to 3 unused views.

## Callers, dependencies, risks
- A persistent import is ordered after the previous frame. The DI surface becomes such an import only if it is swapped too: it is, because the temporal pass reads last frame's surfaces. Check the added wait in the graph dump (ticket 40 owns that barrier rule).
- The swaps create new previous/next pairs before ticket 40. All their reads are at Dispatch, so the barrier on `next` should cover them, but this is deduced. Add the DI and GI pairs to the oracle of ticket 05 (`SwappedPair`): 0 hazards expected; reading `next` first at another stage must report one. If a hazard appears, 40 goes first.
- `directLighting` publishes `surfaceRef` to GI, reflections and captures: they must take the current buffer from `bind`.
- With a second view the first frame allocates: RF95-3 makes this visible.
- Ticket 63 comes after and shrinks the solar record; 95a edits the same file. Tickets 24 and 24a edit the reuse rules: any order, because the gate compares with the parent.

## Metrics
1920x1080, 2,073,600 pixels, one view in use, decimal GB, from the counts:

| Buffers | Initial | Target |
|---|---|---|
| DI ReSTIR, reservoirs of 64 B | 13 = 1.725 | 6 slot + 2 view = 1.062 |
| DI clustered or brute force, reservoirs | 13 = 1.725 | 0 (single elements) |
| DI surfaces of 96 B, ReSTIR | 7 = 1.393 | 2 view = 0.398 |
| DI surfaces, other modes | 7 = 1.393 | 3 slot = 0.597 |
| GI ReSTIR, reservoirs of 128 B | 13 = 3.451 | 6 slot + 2 view = 2.123 |
| GI cache mode | 13 = 3.451 | 3 slot = 0.796 |
| Solar history of 80 B, CSM or RT | 8 = 1.327 | 2 view = 0.332 |
| Solar history, shadows off | 8 = 1.327 | 0 |

## Steps
### Step 1 — Write the plan as data
- **Do:** create `lighting_buffers.h` with the counts of the table and its test; register the test.
- **Red:** with a stub that returns today's counts, `rf.95.plan_per_mode` reports 13 for the clustered mode.
- **Green:** all rows of the Metrics table match.
- **Stop if:** a pass reads a buffer that the plan marks as unused.

### Step 2 — Allocate by mode and by first use of a view
- **Do:** use the plan in the three `reserve` functions; allocate view buffers when `frame.view` is first prepared; invalidate that view.
- **Green:** the suite and `metal_syntax_check` pass.
- **Stop if:** shader validation reports a binding smaller than the shader declares.

### Step 3 — Swap instead of copying
- **Do:** give DI and GI `previous` and `next` per view as the sun has; remove the two snapshot passes; keep `history.read` and `history.write` in the pass that writes.
- **Green:** the graph dump has two passes fewer in ReSTIR.
- **Stop if:** RF95-1 differs, or a frame without a temporal pass swaps.

## Verification
- Counterexamples: switch between two views; resize during motion; first frame after a reset; a frame that skips lighting (`emptyLocalLighting`, :393-396) must not swap.
- Formal: two-buffer exchange. Invariant: at the start of a frame `previous` holds the last completed write of this view, or the registry says reset. Bounded enumeration with `HistoryRegistry` (2 views, skip, resize, 6 frames), as in `../proofs/L08-shadow-history.cpp`.
- Device (coordinator): RF95-1 to RF95-3 under API and shader validation.

## Done when
Writer (L0, L1), exit code 0 for each:
1. `cmake --build build && ctest --test-dir build --output-on-failure`
2. `cmake --build build --target metal_syntax_check`
3. `./phosphor quality review --base <parent commit> --formal`: no new finding in the owned files.

Coordinator (L2): RF95-1, RF95-2, RF95-3.

## Rollback
Step 3 reverts alone; step 2 reverts with a plan that returns the initial counts.

## Out of scope
- `fresh` and `spatial` as transients: follow-up of this ticket, after RF95-2.
- Shadow passes with shadows off: ticket 95a. Smaller solar record: ticket 63. Argument tables: not promoted (L09-09).

## Cold-read answer key
- Files touched: the six in `owns`.
- First red test: `rf.95.plan_per_mode`, because clustered mode reports 13 reservoirs.
- Proof that the ticket is written: `ctest --test-dir build --output-on-failure`.
- Stops: a reader of an unallocated buffer; a swap in a frame without a temporal pass.
