```json plan-ticket
{
 "id": "85a",
 "title": "Subsurface transport is one module with one tier value, outside VisibilityRenderer",
 "epic": "R4",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its compare command judges the four cases, which are captured on the parent revision"},
  {"id":"18","why":"it replaces the loose history members with a per-view container and changes the images; this move must start from the corrected behaviour"},
  {"id":"85","why":"it changes how the same prepareFrame receives its inputs; the module takes its frame values from that form"}
 ],
 "needs": ["owner","gpu-window"],
 "decisions": ["D01"],
 "lane": "geometry",
 "size_waiver": "one extraction: the new module, its only owner, the call sites, the build list and the three tests that pin the moved text must change together or the build breaks",
 "owns": ["src/renderer/subsurface_tier.h","src/platform/metal/subsurface_passes.h","src/platform/metal/subsurface_passes.cpp","src/platform/metal/visibility_renderer.h","src/platform/metal/visibility_renderer.cpp","src/app/engine.cpp","cmake/App.cmake","tests/test_subsurface_tier.cpp","tests/test_rt_blend.cpp","tests/test_union_owner_readiness.cpp","tests/test_visibility_feature_union.cpp","tests/CMakeLists.txt"],
 "shares": ["src/platform/metal/visibility_renderer.h","src/platform/metal/visibility_renderer.cpp","src/app/engine.cpp","cmake/App.cmake","tests/test_rt_blend.cpp","tests/test_union_owner_readiness.cpp","tests/test_visibility_feature_union.cpp","tests/CMakeLists.txt"],
 "anchors": [
  {"file":"src/platform/metal/visibility_renderer.cpp","find":"walk_ = subsurface_ && walkWanted_ && walkRt_ && walkRt_->active()","why":"the tier decision, split over two booleans"},
  {"file":"src/platform/metal/visibility_renderer.cpp","find":"const bool walkPossible = sss && walkWanted_","why":"the load-time copy of the same decision"},
  {"file":"src/platform/metal/visibility_renderer.cpp","find":"\"Subsurface RT walk\", PassType::Compute,","why":"start of the block that moves out of addResolve"},
  {"file":"src/platform/metal/visibility_renderer.cpp","find":"\"Subsurface diffusion\", PassType::Compute,","why":"the other tier of the same block"},
  {"file":"src/platform/metal/visibility_renderer.h","find":"[[nodiscard]] u32 sssOutput() const {","why":"the third encoding of the tier"},
  {"file":"src/app/engine.cpp","find":"if (visibility_) visibility_->prepareSubsurfaceWalk(frame.slot);","why":"one of the engine calls that concern only this module"}
 ],
 "tests": [
  {"id":"rf.85a.tier-table","level":"L1","mutant":"drop the term \"accumulation kernel final\": the walk is chosen while its accumulation pass has no pipeline"},
  {"id":"rf.85a.load-covers-frame","level":"L1","mutant":"make the load-time answer ignore the walk: a frame can choose Walk although the prewarm requested only Diffusion"}
 ],
 "gates": [
  {"id":"RF85a-1","level":"L2","metric":"pixels different from the parent revision, for no subsurface, diffusion, walk with accumulation and walk without it","threshold":"0","control":"pass the walk term where the gain is expected: the walk image must differ"},
  {"id":"RF85a-2","level":"L2","metric":"graph dump differences from the parent revision for the same four cases","threshold":"0","control":"the dump of the diffusion case compared with the walk case must differ"},
  {"id":"RF85a-3","level":"L2","metric":"set of pipeline descriptors requested in the four cases, and GPU allocations in measured frames","threshold":"same set as the parent revision, 0 allocations","control":"skip the request of subsurface_accumulate: the set comparison must fail"}
 ],
 "state": "draft"
}
```

## Classification
- L06-09 (extraction announced by ticket 85) · severity S3 · priority P2 · certainty: demonstrated from the source.
- Nature: behaviour-preserving refactoring in every step.
- D01 applies: R4 waits until the F17 tickets that own the same files are integrated.

## Objective
`VisibilityRenderer` resolves materials. One module owns subsurface transport: which tier runs, its parameters, its history and its passes.

## Evidence
- `visibility_renderer.h:242-269` holds 47 members, all of them subsurface state, among the 140 fields of the class. Ticket 18 folds nine of them into one container. Ten public methods concern subsurface (`:76-101`); ticket 18 removes one.
- The code is spread over five places of `visibility_renderer.cpp`: tier (`:257-268`), parameters and history (`:407-450`), setup and binding (`:452-473`), clear pass (`:607-628`), transport passes (`:711-857`), about 250 lines.
- Metrics of the snapshot: `prepareFrame` 260 lines, cyclomatic complexity 107, cognitive 139; `addResolve` cognitive 92.
- The tier is encoded four times: the booleans `subsurface_` and `walk_`, `sssOutput()` (`.h:268`), `subsurfaceKey()` (`.h:101`) and the slot offset 0, 50, 100 (`.cpp:269`). The combination "walk without subsurface" is representable and never valid. The load path repeats the conditions (`.cpp:938-939`).
- The resolve and the overflow fallback write the irradiance target (`.cpp:648-651,695`): that is the only coupling with the resolve.

## Contracts
- Same pass names, order, accesses and formats; same pipeline descriptors; same images.
- The walk falls back to the diffusion while a kernel is not final or the acceleration structures are inactive.
- The intersection function table is bound after `AccelerationStructures::prepareFrame` (`engine.cpp:2020`).
- Decisions of ticket 18 (one history per view, material test) are used as they are.
- `subsurfaceGain()` stays invalid when the walk does not run.

## Solution
- `src/renderer/subsurface_tier.h`, portable: `enum class SubsurfaceTier : u32 { Off, Diffusion, Walk }`, a `SubsurfaceFacts` struct, `subsurfaceTier(facts)` for the frame and `subsurfaceTierPossible(facts)` for the load. The numeric value is the `SSS_OUTPUT` constant and the graph key; the slot offset is 50 times it.
- `SubsurfacePasses` (`src/platform/metal/subsurface_passes.*`) owns pipelines, parameters, argument tables 5 to 7, history and the walk consumer. Interface: `configureWalk`, `setLights`, `prepare(frame values)`, `bindTable(slot)`, `clear(graph)` returning the irradiance target, `addTransport(graph, {colour, irradiance, normal, depth, motion})` returning the new colour, `gain()`, `tier()`, `bindFrame(executor)`.
- `VisibilityRenderer` owns the object, keeps `fallbackSss_` and the irradiance reference that its two writers version, and exposes `subsurface()`. The engine calls the module directly.

Rejected: an owner in `Engine`. The tier selects the resolve specialisation, so the resolve would need it handed back every frame.
Rejected: forwarding methods on `VisibilityRenderer`: nine wrappers would replace nine methods.
Rejected: a common base class for screen-space and ray-traced transport: two cases, one `if`.

## Removable
Two booleans and two derived encodings become one value; nine methods leave the interface of `VisibilityRenderer`; the second copy of the walk conditions goes.

## Callers, dependencies, risks
- Engine: `engine.cpp:398,399,970,973,1966,1992,2020,2053,2088,2167,2733`. `setTransparencyEffective` stays on `VisibilityRenderer`, which also uses it for the union check; the module receives the value in `prepare`.
- `unionPipelinesReady` passes `sssWalkGlass_` by reference (`.cpp:976`): the module offers that handle. Ticket 61 rewrites the same list: rebase on it if it landed.
- Tests that read the source as text: `tests/test_rt_blend.cpp:832-874` (one call of `transmittedShadowCasters`, now in the new file), `tests/test_union_owner_readiness.cpp:398,411`, `tests/test_visibility_feature_union.cpp:1275-1276`. Point them at the new place, do not delete the checks.
- Risk: the walk and the accumulation capture `this` in encode callbacks. The module must live as long as `VisibilityRenderer`: hold it by value or by unique pointer, never recreate it per frame.
- Tables are mutated after encoding: keep one table per pass (`.h:240`).

## Metrics
- Initial, before ticket 18: 47 subsurface members and 10 methods in `VisibilityRenderer`. Target: 1 member for the module, the irradiance reference and `fallbackSss_`.
- `prepareFrame` and `addResolve`: record with `./phosphor quality diff --base` on the owned files. The sum over old and new files must not grow except for the class declaration. No speed claim.

## Steps
### Step 1 — Portable tier
**Do:** add the header and its test, then use it in `prepareFrame`, the prewarm, `sssOutput` and `subsurfaceKey`, still inside `VisibilityRenderer`.
**Red:** with a stub that ignores the accumulation kernel, `rf.85a.tier-table` reports Walk where Diffusion is expected.
**Green:** the table covers all combinations of the facts; `rf.85a.load-covers-frame` finds no frame tier above the load answer.
**Stop if:** the prewarm and the frame disagree today for some reachable combination: that is a bug, report it first.

### Step 2 — Move the passes
**Do:** create the module, move the five blocks without editing their bodies, move tables 5 to 7, add the file to `cmake/App.cmake`.
**Green:** `metal_syntax_check` and the CPU suite pass, with the text tests pointing at the new file.
**Stop if:** a moved body needs a private member of `VisibilityRenderer` that is not in the interface above.

### Step 3 — Engine calls the module
**Do:** replace the calls listed above and delete the nine methods.
**Green:** `rg "setSubsurface|subsurfaceKey" src/platform/metal/visibility_renderer.h` finds nothing.
**Stop if:** a call order changes relative to `AccelerationStructures::prepareFrame`.

## Verification
- CPU: `cmake --build build --target phosphor_tests && ctest --test-dir build -R "^phosphor_tests$" --output-on-failure`; `cmake --build build/linux --target metal_syntax_check`.
- Formal: the tier is a finite boolean function; the test enumerates every input, which is a proof for the rule, not for the facts the host supplies.
- Device, later, by the coordinator: RF85a-1 to RF85a-3 with API validation, plus `tools/f15_walk_clip_check.py --run`.

## Done when
- `cmake --build build --target phosphor_tests && ctest --test-dir build -R "^phosphor_tests$" --output-on-failure` passes and RF85a-1, RF85a-2 and RF85a-3 are recorded with their controls.

## Rollback
One commit per step; revert in reverse order. No file format or option changes.

## Out of scope
- Shaders, sample counts and history rules: ticket 18.
- `countCommands` as a side counter and the remaining length of `prepareFrame`.

## Cold-read answer key
- Files touched: the twelve in `owns`.
- First red test: `rf.85a.tier-table`.
- Command that proves it: the `ctest` line, then RF85a-1 and RF85a-2 on the device.
- Stops: a disagreement between prewarm and frame; a moved body that needs another private member; a changed call order.
