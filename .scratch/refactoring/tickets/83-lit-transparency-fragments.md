```json plan-ticket
{
 "roadmap": [],
 "id": "83",
 "title": "One body for the six lit transparency fragments",
 "epic": "R4",
 "kind": "kernel",
 "blocked_by": [
  {"id":"02","why":"it supplies the support that replaces source-text comparisons, and the D22 rule"},
  {"id":"73a","why":"the pipeline choice is in one place before the entry points change"}
 ],
 "needs": ["owner","gpu-window"],
 "decisions": ["D22"],
 "lane": "transparency",
 "owns": ["shaders/transparency_shading.h","shaders/transparency_lit_body.inc","shaders/transparency_lit.metal","shaders/transparency_lit_vc.metal","shaders/transparency_lit_csm.metal","shaders/transparency_lit_rt.metal","shaders/transparency_burst.metal","shaders/transparency_draw.metal","tests/test_transparency_lit.cpp","tests/test_transparency_lit_vc.cpp","tests/test_transparency_lit_csm.cpp","tests/test_transparency_lit_rt.cpp","tests/test_transparency_fog.cpp","tests/test_transparency_gi.cpp","tests/test_raster_transport.cpp","tests/test_partial_render.cpp","tests/test_transparency_draw.cpp"],
 "shares": ["tests/test_transparency_lit.cpp","tests/test_transparency_lit_vc.cpp","tests/test_transparency_lit_csm.cpp","tests/test_transparency_lit_rt.cpp","tests/test_partial_render.cpp","tests/test_transparency_draw.cpp","shaders/transparency_lit_body.inc","shaders/transparency_lit_vc.metal","shaders/transparency_draw.metal","shaders/transparency_burst.metal","tests/test_transparency_fog.cpp","tests/test_transparency_gi.cpp","tests/test_raster_transport.cpp"],
 "size_waiver": "Six copies of one body live in four shader modules, and their tests compare the text; moving one copy at a time is done by steps, not by tickets.",
 "anchors": [
  {"file":"shaders/transparency_lit.metal","find":"fragment OitOut transparency_lit_fs(","why":"the first of the six copies"},
  {"file":"shaders/transparency_lit_rt.metal","find":"fragment OitOut transparency_lit_rt_fs(","why":"copy with the sun ray and its extra bindings"},
  {"file":"shaders/transparency_lit_csm.metal","find":"fragment OitOut transparency_lit_csm_fs(","why":"copy with the cascade lookup"},
  {"file":"shaders/transparency_shading.h","find":"#define TRANSPARENCY_FRAGMENT_ARGS(StageIn)","why":"the shared signature the body relies on"}
 ],
 "tests": [
  {"id":"rf.83.each_module_compiles","level":"L2","mutant":"use the ray tracing resources in the body without the RT switch"}
 ],
 "gates": [
  {"id":"RF83-1","level":"L3","metric":"pixels that differ from the parent revision for the six fragments with fog on; a routed glass for the three entry points without vertex colour; GI on except for the CSM pair","threshold":"0 px (D22, option B)","control":"--debug-transparency-corrupt must differ: gi-normal for the unshadowed pair, visibility for the CSM pair, each of the two for the RT pair"},
  {"id":"RF83-2","level":"L3","metric":"GPU time of the Transparency pass per sun source, parent and tip interleaved","threshold":"open:the A/A spread of the same window","control":"--debug-gpu-cost must move the measured time beyond that spread"}
 ],
 "state": "draft"
}
```

## Classification
- Findings: L10-03, L10-10, and the unused fragment of L10-12. Severity S3, priority P2. Nature: behaviour-preserving. Certainty: verified by comparing the six bodies.

## Objective
The lit transparency fragment exists once; six thin entry points add only the sun visibility and the vertex colour.

## Evidence
- Six bodies of 60 to 69 code lines: `transparency_lit.metal:22`, `transparency_lit_vc.metal:142`, `transparency_lit_csm.metal:31` and `:127`, `transparency_lit_rt.metal:43` and `:141`.
- They differ in the extra RT arguments, the two derivatives and the visibility block, the visibility argument of the shading call, the vertex colour assignment and its coverage argument. Everything else is copied text.
- `TransparencyVertexOutVC` is declared three times (`_vc:32`, `_csm:115`, `_rt:129`).
- The conversion of the four imageblock rows is written nine times in the shaders; eight of them are in the files of this ticket.
- `transparency_unlit_fs` (`transparency_draw.metal:215-269`) appears in no pipeline descriptor: only tests name it.
- The copies are kept equal by text comparisons, so a fix must be written six times and the tests edited with it.

## Contracts
- Same image in every variant. Per D22 (option B, still the owner's to confirm) identical images are the acceptance; the compiled-code comparison is only a diagnosis.
- Entry point names, argument slots and stage interfaces do not change, so descriptors and `shaders/pipelines.mtl4-json` stay valid.
- Derivatives are taken in uniform control flow, before any discard, in the current order.
- The modules without RT declare no acceleration structure and no intersection table.
- The proof of the row insertion (`../proofs/L10-oit-insert.py`) keeps applying: the insertion function is not touched.

## Solution
Chosen: `transparency_lit_body.inc`, included once per entry point with two switches (sun source, vertex colour), like the existing `forward_surface.inc`; plus `oitLoadRows` and `oitStoreRows` next to the output struct and one declaration of the vertex-colour interface.

Rejected:
- One fragment with function constants for the sun source: the RT bindings would appear in every pipeline and the archive would change.
- A shared function with all resources as parameters: more than twenty arguments, and the RT ones have no value in the other modules.

## Removable
Five copies of the body, two declarations of the interface, seven copies of the row conversion, one unused fragment of 55 lines. Estimate: about 300 shader lines; count them at the end.

## Callers, dependencies, risks
- Callers: the six descriptor functions of `transparency_pass_rules.h`; they do not change.
- A text test is removed only after a named mutant of the shader is caught by another test or gate. Record the pair in the commit.
- Risk: the compiler may order operations differently after the merge. If an image differs, compare the compiled code of that variant to find the cause before accepting anything.
- `tests/test_oit_rows.cpp` emulates the unused fragment on the CPU. Keep the test: the same conversion lives in the burst fragment; only its comment changes, in the ticket that owns the file.
- Risk: a missing preprocessor reset between two inclusions selects the wrong variant. The body undefines its switches at the end.

## Metrics
Copies of the body: 6, to 1. Declarations of the interface: 3, to 1. Copies of the row conversion in these files: 8, to 1. Lines: count before and after, tests included.

## Steps
### Step 1 — Row helpers and the unused fragment
- **Do:** add the two row helpers and use them in the six lit fragments and in the burst fragment; delete `transparency_unlit_fs` and the test parts that only compare its text.
- **Green:** the module compile tests pass; the images are identical.
- **Stop if:** a descriptor, a script or the archive names the unused fragment.

### Step 2 — Body for the unshadowed pair
- **Do:** move the body of `transparency_lit_fs` to the include file and use it for the plain and the vertex-colour entry points.
- **Green:** both modules compile with warnings as errors; RF83-1 gives 0 px for the two.
- **Stop if:** an image differs and the compiled code does not explain it.

### Step 3 — CSM and RT
- **Do:** add the visibility switch; keep each visibility function in its own module; convert the four remaining entry points.
- **Red:** `rf.83.each_module_compiles` fails when the body uses the RT resources without the switch.
- **Green:** all modules compile; RF83-1 gives 0 px for the six.
- **Stop if:** a module without RT needs an RT declaration.

### Step 4 — Retire the text comparisons
- **Do:** for each comparison between copies, name the mutant it caught and the test or gate that catches it now; then remove it.
- **Green:** every removed comparison has its pair; the remaining tests pass.
- **Stop if:** a mutant is caught by nothing: keep that comparison.

## Verification
- CPU: `rf.83.each_module_compiles` is the existing set of ctests `f16_*_msl_transparency_*`, no new test; then the pipeline script test. A renamed entry point fails RF83-1 at pipeline creation.
- Device (coordinator): API and shader validation separately, RF83-1 for the six variants, the archive check, RF83-2.
- Sun source in RF83-1 and RF83-2: `--rt on --shadows off` and `--rt on --shadows rt` for the first two pairs. The CSM pair needs `--rt off --shadows csm --lighting legacy --gi off` with fog on (`FOG_CSM_EXTRA` in `tools/f16_keys/17.py`; `CSM_EXTRA` in `15b.py` turns the fog off), because with `--rt on` the value `csm` selects the RT fragments; check that the pipeline is `Transparency lit csm`.
- Controls of RF83-1: the options refuse `visibility` with `--shadows off` and `gi-normal` with `--gi off` (`src/options/launch_options_f16.cpp`), so the unshadowed pair has only `gi-normal` and the CSM pair only `visibility`.
- Not covered by RF83-1: the raster-transport path of the `_vc` entry points, since the COLOR_0 scenes of `tools/f16_vc_assets.py` have no transmissive material.

## Done when
`ctest --test-dir build --output-on-failure` is green, the body exists once, the archive check has no new miss and both gates pass.

## Rollback
One commit per step; a variant can go back to its own body without touching the others.

## Out of scope
- The row conversion in `particles_raster.metal`: ticket 86.
- The mesh and vertex stages with vertex colour, stay as they are; the admission test in the vertex stages stays too (L10-07, `../review/L10.md`).
- The shading function itself: ticket 82.

## Cold-read answer key
- Files touched: the new include, the shared header, six shaders and the tests that compare their text.
- First red test: `rf.83.each_module_compiles` with its mutant, in step 3.
- Command that proves it: `ctest --test-dir build --output-on-failure`, then the six image comparisons.
- Stops: an unexplained image difference, or a mutant that nothing else catches.
