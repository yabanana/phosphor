```json plan-ticket
{
 "roadmap": [],
 "id": "73a",
 "title": "One place chooses and requests the lit transparency pipeline pair",
 "epic": "R4",
 "kind": "integration",
 "blocked_by": [
  {"id":"02","why":"seven test files compare the text of the merged functions; it supplies the support that replaces them"}
 ],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "transparency",
 "owns": ["src/renderer/transparency_pass_rules.h","src/platform/metal/transparency_passes_lit.cpp","src/platform/metal/transparency_passes.cpp","src/platform/metal/transparency_passes.h","tests/test_transparency_lit.cpp","tests/test_transparency_lit_vc.cpp","tests/test_transparency_lit_csm.cpp","tests/test_transparency_lit_rt.cpp","tests/test_blend_gate.cpp","tests/test_visibility_feature_union.cpp","tests/test_partial_render.cpp"],
 "shares": ["src/renderer/transparency_pass_rules.h","tests/test_transparency_lit.cpp","tests/test_transparency_lit_vc.cpp","tests/test_transparency_lit_csm.cpp","tests/test_transparency_lit_rt.cpp","tests/test_partial_render.cpp","tests/test_visibility_feature_union.cpp","tests/test_blend_gate.cpp","src/platform/metal/transparency_passes.h","src/platform/metal/transparency_passes.cpp","src/platform/metal/transparency_passes_lit.cpp"],
 "size_waiver": "Four source files; the other seven are tests that compare the text of the three functions this ticket merges.",
 "anchors": [
  {"file":"src/platform/metal/transparency_passes_lit.cpp","find":"pair.mesh    = pipelines_.request(transparencyLitCsmMeshDesc(litMask_, listBits_), loading);","why":"first copy of the three-way choice"},
  {"file":"src/platform/metal/transparency_passes_lit.cpp","find":"pair.mesh    = pipelines_.request(transparencyLitCsmMeshDesc(mask, listBits));","why":"second copy of the three-way choice"},
  {"file":"src/platform/metal/transparency_passes.cpp","find":"listBits_ = drawn;","why":"the prewarm changes the drawn state and restores it"},
  {"file":"src/renderer/transparency_pass_rules.h","find":"inline pipe::PipelineDesc transparencyLitCsmIndexedDesc(","why":"the portable descriptors the new function selects from"}
 ],
 "tests": [
  {"id":"rf.73a.pair_descriptors_by_sun_source","level":"L1","mutant":"return the unshadowed indexed descriptor for the CSM source"},
  {"id":"rf.73a.sun_source_from_run","level":"L1","mutant":"prefer CSM when ray tracing is on"}
 ],
 "gates": [
  {"id":"RF73a-1","level":"L3","metric":"pixels that differ from the parent revision with no sun shadow, CSM and RT, mesh draw and --debug-transparency-indexed","threshold":"0 px","control":"--debug-transparency-corrupt visibility must differ under CSM and RT"},
  {"id":"RF73a-2","level":"L3","metric":"number of pipeline requests and of loading waits at scene load and at the first run-time activation","threshold":"equal to the parent revision in every scenario of RF73a-1","control":"--pipeline-sync must change the recorded waits"}
 ],
 "state": "draft"
}
```

## Classification
- Findings: L10-08. Severity S3, priority P2. Nature: behaviour-preserving. Certainty: verified by reading every caller.

## Objective
The descriptor pair of a (sun source, feature mask, list bits) triple is decided and requested by one function.

## Evidence
- `requestLit` (`transparency_passes_lit.cpp:33`, choice at `:51-60`) and `prewarmLit` (`:176`, choice at `:189-198`) contain the same three-way choice between CSM, RT and unshadowed descriptors, and the same search in `lit_`.
- `prewarmLitLoading` (`transparency_passes.cpp:87`) reaches the first copy by overwriting `listBits_`, calling `requestLit(true)`, restoring the value and calling it again.
- Counterexample to safety: change one copy only. The gate then opens on a pair that the frame does not draw. Today only text comparisons in three test files would notice.

## Contracts
- A pair is requested once per (mask, bits) and stays cached for the run.
- A loading request waits for both pipelines of its pair before returning; a run-time request never waits.
- The pair is final-only: no fallback object is ever drawn. `servedLitPipelines` keeps its rule.
- After `prewarmLitLoading` the drawn mask, bits and burst pipeline are those of before, and both the prewarmed and the drawn RT pair have their ray tables, as today.
- The sun source is constant for a run, and RT excludes CSM.
- Nothing is requested before the first `requestLit` or for list bits 0.

## Solution
Chosen:
- a portable function in `transparency_pass_rules.h` that returns the mesh and indexed descriptors for a sun source (none, CSM, RT), a mask and list bits;
- one private function `requestPair(mask, bits, loading)` that finds or requests the pair, and waits if loading. `requestLit`, `prewarmLit` and `prewarmLitLoading` use it.

Rejected:
- A class for pipeline selection: one caller, no state of its own.
- A table of function pointers: three rows, harder to read than a switch.

## Removable
One copy of the three-way choice (10 lines), one copy of the search, and the write-and-restore of `listBits_`. Lines in total: not quantified.

## Callers, dependencies, risks
- The callers in `engine_f16_oit.cpp` do not change. Ticket 73 moves that file; ticket 83 follows this one.
- The text comparisons that name these functions are in `test_transparency_lit.cpp`, its `_vc`, `_csm` and `_rt` variants, `test_blend_gate.cpp`, `test_visibility_feature_union.cpp` and `test_partial_render.cpp`. Replace a comparison only when a test of the new function kills the same mutant; keep the ones about lane order.
- Risk: `createSunRayTables` works on the drawn pair, so the prewarmed RT pair gets its tables only because the bits are swapped. Give it the pair as an argument.

## Metrics
Copies of the choice: 2, to 1. Functions that change the drawn bits: 2 (`setListBits`, `prewarmLitLoading`), to 1. Pipeline requests: unchanged.

## Steps
### Step 1 — Characterise the descriptors
- **Do:** test the pair for the three sun sources, with and without vertex colour, for the plain and routed list bits, against the six existing descriptor functions.
- **Red:** `rf.73a.pair_descriptors_by_sun_source` does not compile: the function does not exist.
- **Green:** after adding the portable function both tests pass and kill their mutants.
- **Stop if:** a descriptor depends on something other than source, mask and bits.

### Step 2 — One request path
- **Do:** add `requestPair`; use it in `requestLit` and `prewarmLit`. Keep the burst pipeline handling where it is.
- **Green:** all transparency tests pass after replacing only the comparisons that name the removed text.
- **Stop if:** the order of requests, waits and table creation changes.

### Step 3 — Prewarm without touching the drawn state
- **Do:** let `prewarmLitLoading` request and wait for its pair, its burst pipeline and its ray tables directly.
- **Green:** `listBits_` is written only by `setListBits`; RF73a-2 shows equal counts.
- **Stop if:** the first activation of a routed material waits for a pipeline that the base had ready.

## Verification
- CPU: the two tests, the existing descriptor cases R1, V2 and L1, and the pipeline script test.
- Device (coordinator): API validation; gates RF73a-1 and RF73a-2 on one BLEND scene and one routed glass scene.

## Done when
`ctest --test-dir build --output-on-failure` is green, a search finds each CSM and RT descriptor call in one place outside the tests, and both gates pass.

## Rollback
Revert the commits in reverse order. No option, layout or archive entry changes.

## Out of scope
- The second indirect command buffer behind `--debug-transparency-indexed` (L10-07), the ignored parameters of `transparent_list.cpp` and the unread `lightLimit` (L10-12): no change, for the reasons in `../review/L10.md`.
- Follow-up of this ticket: the repeated `setProfileShaders` calls of `addTransparencyPasses`.
- Engine side of the activation: ticket 73. Fragment bodies: ticket 83. Test-only state: not promoted (L10-09).

## Cold-read answer key
- Files touched: four sources and the seven tests that compare their text.
- First red test: `rf.73a.pair_descriptors_by_sun_source`.
- Command that proves it: `ctest --test-dir build --output-on-failure`.
- Stops: a request, a wait or a table creation changes order or number.
