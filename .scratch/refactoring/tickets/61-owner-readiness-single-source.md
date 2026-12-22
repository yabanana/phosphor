```json plan-ticket
{
 "id": "61",
 "title": "One list of union pipelines for serving, prewarm and readiness",
 "epic": "R3",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its tool captures the parent revision and compares two folders"},
  {"id":"17","why":"readiness treats a failed pipeline as ready, so failed jobs must reach the Failed state first"},
  {"id":"34","why":"it adds its case to tests/test_union_owner_readiness.cpp first and fixes the all-lobes mask that the lists use"}
 ],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "pipelines",
 "owns": ["src/renderer/union_owner_readiness.h","src/platform/metal/visibility_renderer.cpp","src/platform/metal/reflection_passes.cpp","src/platform/metal/denoise_passes.cpp","src/platform/metal/direct_lighting_passes.cpp","src/platform/metal/shadow_passes.cpp","tests/test_union_owner_readiness.cpp"],
 "shares": ["src/renderer/union_owner_readiness.h","src/platform/metal/visibility_renderer.cpp","src/platform/metal/reflection_passes.cpp","src/platform/metal/denoise_passes.cpp","src/platform/metal/direct_lighting_passes.cpp","src/platform/metal/shadow_passes.cpp","tests/test_union_owner_readiness.cpp"],
 "anchors": [
  {"file":"src/renderer/union_owner_readiness.h","find":"constexpr std::array<Form, 3> forms{{{0u, 0u}, {50u, 1u}, {100u, 2u}}};","why":"second copy of the visibility slots"},
  {"file":"src/platform/metal/visibility_renderer.cpp","find":"const u32 so = walk_ ? 100u : (subsurface_ ? 50u : 0u);","why":"first copy of the same rule"},
  {"file":"src/platform/metal/denoise_passes.cpp","find":"constexpr std::array<std::pair<u32,const char*>,5> lobes{","why":"prewarm copy of the denoiser list"},
  {"file":"src/platform/metal/direct_lighting_passes.cpp","find":"static const char* diNames[]={\"restir_di_candidates_lobe\",\"restir_di_temporal_lobe\",\"restir_di_spatial_lobe\"};","why":"serve copy of the DI list"},
  {"file":"src/platform/metal/reflection_passes.cpp","find":"const auto composeLobe=features.serve(p,213,compose,mask,","why":"serve copy of the reflection list"}
 ],
 "tests": [
  {"id":"rf.61.serve_and_readiness_agree","level":"L1","mutant":"readiness skips the last entry of a list: a union is declared ready while serve() returns the base for that slot"}
 ],
 "gates": [
  {"id":"RF61-1","level":"L2","metric":"fallback uses and pipeline requests in the report of the union-change runs already used for F16.46","threshold":"equal to the parent revision","control":"the existing --debug-pipeline-delay-scope union rig: held frames greater than 0"},
  {"id":"RF61-2","level":"L3","metric":"differing pixels against the parent revision: case list of ticket 07 plus the runs of RF61-1, captured by this ticket on both","threshold":"0","control":"one flipped byte in a copied folder: compare must exit 1"}
 ],
 "state": "draft"
}
```

## Classification
- Finding: L05-05 · S3 · P2 · behaviour-preserving in every step · certainty: duplication read in the source; no current divergence found.

## Objective
Each owner of union pipelines has one list of (slot, function, mask), and serving, prewarm and readiness read it.

## Evidence
`src/renderer/union_owner_readiness.h` repeats what the owners write where they serve:

| owner | readiness | serve or prewarm |
|---|---|---|
| Visibility: slots 100-103, 110, 111, 112, plus 0, 50 or 100 for the subsurface form | lines 160-210 | `visibility_renderer.cpp:269-321` |
| Reflection: 210, 211, 212, 213 | lines 90-105 | `reflection_passes.cpp:260-263` |
| Denoise: 214-218 | lines 70-80 | `denoise_passes.cpp:123` (prewarm) and `:129-130` (serve) |
| Direct lighting: 200-206 | lines 114-157 | `direct_lighting_passes.cpp:75-93, 175, 227-246` |
| Shadow: slot 1 and the glass sun kernel | lines 220-248 | `shadow_passes.cpp:409, 471` |

- Counterexample of the design: add a kernel to one serve list and forget the readiness list. The gate reports ready, `FeaturePipelines::serve` has no final pipeline and returns the union-0 base (`src/renderer/feature_pipelines.h:86`). No compiler or test error follows.
- `tests/test_union_owner_readiness.cpp:393` compares source text without spaces. It protects the call of the shared body, not the equality of the two lists.
- Comparison of all five pairs at this revision: the lists agree.

## Contracts
- The keys requested for every (owner, configuration, union) stay the same, also their number. The order inside one owner may change only if no request count changes.
- No frame serves the union-0 base when the union changes through the gate.
- Readiness evaluates every entry, without stopping at the first one not ready: all requests start in the same frame.
- Rules that stay in their owner: the overflow skip twin test, the DECALS exactness errors, the all-or-nothing rule of the ReSTIR kernels, the choice of the walk pipeline.
- Slot numbers are local to one `FeaturePipelines` object. Visibility slots 200-212 do not collide with DI slots.

## Solution
Constant data and small pure functions at the top of `union_owner_readiness.h`, a portable header that all five owners already include. No new file:
- one row type: slot, function name, ray tracing or not;
- constant lists for the denoiser and for DI (by estimator and ray tracing), a function for the reflection transport by mode, the composite entry;
- for visibility, the form offset, the class, resolve, tile and fallback slots, and one function that derives the four masks from the inputs and a union;
- the shadow temporal entry and the glass sun function name.

Owners loop over the list to serve; readiness loops over the same list to ask. The waiting rules and the owner inputs stay as they are.

Rejected: an enum of slots only. Function names, masks and conditions would still be written twice. Rejected: one generic owner class with callbacks for all five. Their rules differ, and the class would need one flag per difference.

## Removable
- One of two copies of the slot numbers and kernel names; the third copy in the denoiser prewarm.
- Lines: not quantified; the target is fewer total lines in the seven source files, counted with `git diff --stat`.

## Callers, dependencies, risks
- Callers of readiness: the engine's union gate, through each owner's `unionPipelinesReady`.
- Other tests compare source text of these files, for example `tests/test_visibility_feature_union.cpp:1147-1148, 1276` and `tests/test_overflow_skip.cpp:1183-1206`. They are outside `owns`: keep those expressions literally. If one cannot stay, stop and ask for the file.
- The harvest slots 500 and 600 of visibility are not union readiness; do not move them.
- Order on the contested files: 17, then 34, then this ticket. If D10 takes option C, 60b goes before this ticket, because it removes the overflow terms from the same header and owners. In the pass files, follow the integration table of the plan.

## Metrics
- Places that write a denoiser lobe slot: 3 today, 1 after. For each other owner: 2 today, 1 after.
- Requested key sets: equal.

## Steps
### Step 1 — Write down the requested sets
- **Do:** in a scratch program outside the repository, run the present readiness body of each owner with the existing fake cache over the unions none, one lobe, all lobes, each marker, and every configuration flag; print the sorted canonical strings per case. Keep the text as evidence for steps 2 and 3. It is not a test to maintain.
- **Red:** drop slot 213 from a copy of the reflection list: every reflection case loses a line.
- **Green:** two runs print the same text.
- **Stop if:** a result depends on call order or on addresses.

### Step 2 — Denoiser, reflection and direct lighting lists
- **Do:** add these lists; use them in readiness, serve and prewarm. Add `rf.61.serve_and_readiness_agree`: iterate the list through the real `FeaturePipelines::serve` with one entry not final; the result is the base exactly when readiness is false.
- **Red:** a readiness loop that skips the last entry: the new test sees ready while the base is served.
- **Green:** the test passes and the text of step 1 is identical.
- **Stop if:** a text assertion outside `owns` fails.

### Step 3 — Visibility and shadow
- **Do:** move the form offset, slots and mask derivation; keep the DECALS errors and the walk choice in the renderer.
- **Red:** return the plain mask for the fallback: the DECALS cases of the text change.
- **Green:** unit tests and `metal_syntax_check` pass; the text of step 1 is identical.
- **Stop if:** `prepareFrame` needs a mask that readiness cannot derive from its inputs.

## Verification
- Regression: `tests/test_union_owner_readiness.cpp`, `tests/test_visibility_feature_union.cpp`, `tests/test_overflow_skip.cpp`.
- Formal: invariant L05-I9, "declared ready implies served pipelines are final". It holds by construction for listed entries; the assumption is that an owner serves no union pipeline outside its list. Check it by review of each `serve` call.
- Device (coordinator): RF61-1 and RF61-2.

## Done when
1. `cmake --build build && ctest --test-dir build --output-on-failure` exits 0 (writer).
2. `cmake --build build/linux --target metal_syntax_check` exits 0 (writer).
3. `grep -rnE "denoise_atrous_tile1_lobe|reflection_composite_lobe|restir_di_spatial_lobe" src` finds each name in one C++ file.
4. RF61-1 and RF61-2 recorded (coordinator).

## Rollback
Revert step 3, then step 2.

## Out of scope
- Functions recognised by name (L05-08): not promoted, no observable result changes.
- The publish-delay hook (L05-09): kept as it is. Source-text tests: tickets 02 and 88.

## Cold-read answer key
- Files touched: the seven files of `owns`, none new.
- First red test: `rf.61.serve_and_readiness_agree` fails under its mutant because readiness answers true too early.
- Command that proves the ticket is written: the unit tests and the search of point 3.
- Stops: order-dependent record; text assertion outside `owns`; a mask that cannot be derived.
