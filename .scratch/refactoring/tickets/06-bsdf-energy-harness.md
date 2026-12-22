```json plan-ticket
{
 "id": "06",
 "title": "CPU harness: the shader BSDF compiled unmodified, with an energy table",
 "epic": "R0",
 "kind": "harness",
 "state": "draft",
 "lane": "materials and BSDF",
 "roadmap": [],
 "needs": [],
 "blocked_by": [],
 "decisions": [],
 "owns": ["tests/support/msl/metal_stdlib","tests/test_bsdf_energy.cpp","tests/CMakeLists.txt","shaders/materials/light_lobes.h","shaders/materials/di_lobe.h","shaders/material_shading.h","shaders/restir_common.h"],
 "shares": ["tests/support/msl/metal_stdlib","tests/test_bsdf_energy.cpp","tests/CMakeLists.txt","shaders/materials/light_lobes.h","shaders/materials/di_lobe.h","shaders/material_shading.h","shaders/restir_common.h"],
 "anchors": [
  {"file":"shaders/material_shading.h","find":"static float3 evaluateLight(float3 N, float3 V, float3 L, float3 radiance, float3 albedo, float metallic,","why":"first line of the light-function block that moves"},
  {"file":"shaders/material_shading.h","find":"static float distanceAttenuation(float dist, float range) {","why":"first line after the block"},
  {"file":"shaders/restir_common.h","find":"inline float3 diIncident(DISample s)","why":"first line of the DI evaluation block"},
  {"file":"shaders/restir_common.h","find":"inline float3 diBRDF(GPUDISurface surface, DISample s)","why":"last line of the DI evaluation block"},
  {"file":"tests/CMakeLists.txt","find":"add_executable(phosphor_tests","why":"the source list that receives the test"}
 ],
 "tests": [
  {"id":"rf.06.energy-table","level":"L1","mutant":"In evaluateLightSpec drop the diffuseScale factor: the t=1 rows must fail by value"},
  {"id":"rf.06.di-equals-resolve","level":"L1","mutant":"In diBRDFLobe replace 1.0f - lobe.transFactor by 1.0f: the front values must differ from the resolve"} ],
 "gates": [
  {"id":"RF06-1","level":"L0","metric":"compiled AIR text of the listed modules against the parent revision, metadata lines removed","threshold":"identical for every module","control":"changing one constant in light_lobes.h changes the text of material_passes"},
  {"id":"RF06-2","level":"L1","metric":"energy table rows against the recorded values","threshold":"absolute difference <= 0.001 (300x300 and 400x400 midpoint grids agree to 4 decimals)","control":"the mutant of rf.06.energy-table"}
 ]
}
```

## Classification
- Findings L07-02, L07-03, L07-05 · S2 · priority P1 (prerequisite of 28, 28a and 82).
- Nature: behaviour-preserving (header move) plus a new test. No shader behaviour changes.
- Certainty: the move and the harness were both tried during the review (see Evidence).

## Objective
Compile the real lobe functions of the resolve and of ReSTIR DI on the CPU, and pin their reflected plus transmitted energy in a unit test.

## Evidence
- Re-open the source; line numbers are those of the reviewed revision.
- `shaders/material_shading.h:134-445` (`evaluateLight` … `coatLobeLight`) uses only `materials/bsdf.h` and shared headers. `shaders/restir_common.h`: `struct DISample`, `diVec` and the block `diIncident` … `diBRDF` (with `struct DILobe` and `diBRDFLobe`) use no texture.
- Today no test evaluates these functions: existing tests scan the shader text, and the Python references are independent models. The three findings survived for that reason.
- Proof files: `../proofs/L07-metal-shim.h` (scalar `metal_stdlib`), `../proofs/L07-base.h`, `../proofs/L07-energy.cpp`, runner `../proofs/L07-run.sh`.
- Trial of the move on a scratch copy: AIR text identical for `restir_di_lobe`, `restir_di`, `light_cluster_lobe`, `material_passes`, `material_passes_exact`, `transparency_lit`, `visibility_resolve`.
- Values to pin (roughness 0.5, N·V 0.7, base and colour 1, metallic 0, ior 1.5; t = transmission, w = thin weight; front + back over the sphere). Rows marked D are present defects, pinned as they are; ticket 28 replaces them.

| t | w | current total | rule total |
|---|---|---|---|
| 0 | 0 | 0.9981 | 0.9981 |
| 0 | 0.5 | 0.9447 | 0.9447 |
| 0 | 1 | 0.8914 | 0.8914 |
| 0.5 | 0 | 0.9414 | 0.9414 |
| 0.5 | 0.5 | 0.9414 | 0.9148 (D) |
| 0.5 | 1 | 0.4623 | 0.8881 (D) |
| 1 | 0 | 0.8848 | 0.8848 |
| 1 | 0.5 | 1.3640 | 0.8848 (D) |
| 1 | 1 | 0.8848 | 0.8848 |

- DI, w 1, t 0, ior 2.4: `diBRDFLobe` returns front 0.1539 + back 0.8516 = 1.0055 (above 1); the resolve's `thinLayerLight` returns 0.1539 + 0.7367 = 0.8906 (D).

## Contracts
- The shader and the test include the same file; the test holds no copy of a lobe formula.
- `light_lobes.h` stays inside the exact-maths region of `material_shading.h` (it is included at the position of the old block).
- `di_lobe.h` needs `DI_FN` and, with `PHOSPHOR_DI_LOBE`, `kMaterialFeatures` from its includer; it does not define them.
- The shim is test-only and is on the include path of this one test source.

## Solution
1. Move the light block to `shaders/materials/light_lobes.h` and include it in place.
2. Move `DISample`, `diVec` and the DI evaluation block to `shaders/materials/di_lobe.h`, included where `struct DISample` was.
3. Add the shim and `tests/test_bsdf_energy.cpp`, which includes `materials/bsdf.h`, `renderer/ms_table.h` and the two headers.

Rejected: extracting line ranges at build time (breaks on every edit of the file); a C++ port of the lobes (a second source of truth, the defect class this ticket is meant to catch).

## Removable
Nothing in this ticket. It makes later removals checkable: five copies of the sun-disk quadrature (ticket 82).

## Callers, dependencies, risks
- Includers of `material_shading.h`: the material, exact, decal and lit transparency modules. Includers of `restir_common.h`: DI, denoise, light cluster, GI, reflections, particle lighting.
- Text tests read `material_shading.h` (`tests/test_decal_probe.cpp`, `test_raster_transport.cpp`, `test_raster_transport_liquid.cpp`, `test_blend_clip.cpp`, `test_decal_sites.cpp`, `test_decal_normal.cpp`): none reads the moved block. `tools/archive_check.sh` edits the `hemisphere` constant, which stays.
- The shader header glob in `cmake/App.cmake` is recursive, so the new headers are rebuild dependencies without an edit.
- Limits: scalar float on the CPU, no function constants, no texture. `shadeSurface` itself is not compiled.

## Metrics
- Lobe functions with a CPU value test: 0 before; all functions of the two moved blocks reachable after.
- Moved lines: 313 (light block), 219 (DI block). Net engine lines: only the include and `#pragma once` lines.

## Steps
### Step 1 — Shim and test registration
**Do:** Copy the proof shim to `tests/support/msl/metal_stdlib`. Add `test_bsdf_energy.cpp` to `phosphor_tests` with source-level include directories (`tests/support/msl`, `shaders`) and `-ffp-contract=off`. Include doctest and **all** standard headers first, among them `<functional>`, `<thread>` and `<mutex>`, then the shim: it defines `constant`, `device` and `thread` as empty macros, and libc++ declares a class named `thread` (this broke the proof build with the Xcode compiler). First case: `bsdfSpecularParams(1.5, 1, 1)` gives f0 0.04.
**Red:** Write the f0 check with 0.05 first and see it fail by value, then correct it.
**Green:** The case passes; the other test sources compile unchanged.
**Stop if:** another source of `phosphor_tests` picks up the shim, or a project header reads a standard header that was not included first.

### Step 2 — Move the light block
**Do:** Save the AIR text of the listed modules, move the block, compile again, compare.
**Red:** The energy-table case includes `materials/light_lobes.h`; before the move it cannot be built, so add the file with the first function only and see the t=1 row fail by value.
**Green:** Table rows within 0.001; AIR text identical.
**Stop if:** any module differs: do not explain it away, restore the block.

### Step 3 — Move the DI block
**Do:** Same procedure for `di_lobe.h`. In the test define `PHOSPHOR_DI_LOBE`, `DI_FN(name)` as `name##_lobe` and a static `kMaterialFeatures = ~0u`.
**Red:** The DI rows start with the resolve values; the t 0.5 / w 1 / ior 2.4 row fails and is then pinned as defect D.
**Green:** `rf.06.di-equals-resolve` passes for default ior and specular with t 0; defect rows are pinned with a comment naming ticket 28.
**Stop if:** the block needs a texture or sampler to compile.

## Verification
- L0: for each module compile `xcrun metal -std=metal4.0 -fpreserve-invariance -S -emit-llvm` with the flags of `cmake/App.cmake` (the exact module has its own), drop `source_filename`, `; ModuleID` and `!` lines, compare. Compilation only, no GPU process.
- L1: `phosphor_tests` filtered on "RF 06".

## Done when
- Both test ids green, their mutants red, both gates recorded, no other test changed.

## Rollback
Revert the commit: the blocks return to their files. No data or format depends on it.

## Out of scope
- Correcting the D rows (28). One quadrature and one composition (82). Reciprocity: checked once in the review (`../proofs/L07-reciprocity.cpp`), no finding asks for a permanent test. Replacing the text tests (02, 88).

## Cold-read answer key
- Why pin wrong values? So that ticket 28 changes a visible expectation and nothing else moves unnoticed.
- Where must `light_lobes.h` be included? At the old position, inside the exact-maths region.
- What proves the move is neutral? Identical AIR text for the listed modules.
