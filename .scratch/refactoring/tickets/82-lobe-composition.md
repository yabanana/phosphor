```json plan-ticket
{
 "id": "82",
 "title": "One sun-disk quadrature, one layer composition and one lobe decode",
 "epic": "R4",
 "kind": "kernel",
 "state": "draft",
 "lane": "materials and BSDF",
 "roadmap": [],
 "needs": ["gpu-window","quiet-window"],
 "blocked_by": [
  {"id":"28","why":"the values must be right before the copies become one"},
  {"id":"28a","why":"its equality gate proves the shared decode for layers"},
  {"id":"06","why":"the CPU table is the characterisation test"},
  {"id":"07","why":"the tool that captures the parent revision and compares two folders"}
 ],
 "decisions": ["D01"],
 "owns": ["shaders/materials/light_lobes.h","shaders/materials/di_lobe.h","shaders/material_shading.h","shaders/reflection_common.h","shaders/reflections.metal","shaders/reflection_composite.metal","tests/test_bsdf_energy.cpp"],
 "shares": ["shaders/materials/light_lobes.h","shaders/materials/di_lobe.h","shaders/material_shading.h","shaders/reflection_common.h","shaders/reflections.metal","shaders/reflection_composite.metal","tests/test_bsdf_energy.cpp"],
 "anchors": [
  {"file":"shaders/material_shading.h","find":"static float3 sunDiskSpecular(float3 N, float3 V, float3 L, float3 albedo, float metallic, float roughness,","why":"first quadrature copy"},
  {"file":"shaders/material_shading.h","find":"static float sunDiskCoat(float3 V, float3 L, float angularRadius, CoatParams coat) {","why":"copy with another axis"},
  {"file":"shaders/material_shading.h","find":"static float coatLobeLight(float3 V, float3 L, CoatParams coat) {","why":"the same expression as the end of evaluateLightCoat"},
  {"file":"shaders/material_shading.h","find":"const bool thinLayered = specExt || sheenOn || anisoActive || bsdfIridActive(irid);","why":"one of the dispatches by lobe combination"},
  {"file":"shaders/reflection_composite.metal","find":"if(lobe.sheen){envDiffuse*=lobe.sheenScale;","why":"the composition written again for the environment"}
 ],
 "tests": [
  {"id":"rf.82.quadrature","level":"L1","mutant":"Use 64 samples instead of 128 in the shared quadrature: the narrow-lobe rows differ"},
  {"id":"rf.82.composition","level":"L1","mutant":"Apply the coat before the sheen in the shared function: the coat plus sheen rows differ"}
 ],
 "gates": [
  {"id":"RF82-1","level":"L3","metric":"differing pixels against the parent revision, after each step: the case list of ticket 07 plus every scenario name of the material, transmission, terrain and transparency fixtures","threshold":"0; a step that does not reach it is not taken","control":"the mutants above"},
  {"id":"RF82-2","level":"L2","metric":"GPU time of the resolve, DI and composite passes against the parent revision, alternated runs","threshold":"open:not worse than the run-to-run spread measured in the same session","control":"a build with the sample count doubled is slower"}
 ],
 "size_waiver": "reflection_composite.metal and reflections.metal must take the shared composition in the same change as the resolve and DI, otherwise a sixth copy appears."
}
```

## Classification
- L07-09 · S3 · priority P2 · behaviour-preserving · certainty: duplication proved from the source; the cost effect is unknown.
- Stopped until the F17 changes to the shared files are integrated (decision D01).

## Objective
Each rule of the layered BSDF is written once and called by the resolve, DI, the transport and the composite.

## Evidence
- The golden-angle sun quadrature exists five times: `shaders/material_shading.h:156`, `:201`, `:277`, `:329`, `:359`. The copies differ in the axis (reflection about N, about Nc, or -V), in alpha and in the integrand.
- The coat lobe is written in `evaluateLightCoat` (`:315-326`) and again in `coatLobeLight` (`:438`).
- The order "base, sheen, coat" is written in the light loop of `shadeSurface` (one branch per combination, `:1113-1171`), in `diBRDFLobe` (`restir_common.h:275`), in `reflectionLobeWeight` and `reflectionCoatWeight` (`reflection_common.h:48`, `:74`), and in the composite (`reflection_composite.metal:137-170`).
- The three findings of ticket 28 are places where one of these copies missed a rule.
- The texture decode of the lobes exists twice: `layerFeaturesOf` (`:540-600`) and `shadeSurface` (`:873-932`, `:981-1010`).
- `shadeSurface`: lines 736-1433, 19 parameters, cyclomatic complexity 281.

## Contracts
- Values: the CPU table and the per-direction comparison DI = resolve stay as ticket 28 leaves them.
- Features compile out: a scene without a lobe pays nothing for it. Function-constant tests stay at the call site or inside the shared function, never replaced by run-time flags.
- Base kernels never reference `MATERIAL_FEATURES` (the archive cannot lower an unresolved constant).
- The base path (no extension) keeps its own expressions: earlier work measured pixel changes when a branch was added to it.
- The DI sheen and the resolve sheen use the min form per light; the transport and the environment use the view form. This is a declared difference, not a copy to merge.

## Solution
1. `sunDiskIntegrate<Lobe>(axis, L, angularRadius, alpha, lobe)` with small functor structs. Five callers.
2. One coat lobe: `evaluateLightCoat` calls `coatLobeLight`.
3. `layerLight(value, sheen, coat, ...)` in `light_lobes.h`, used by the light loop and by `diBRDFLobe`; `reflectionAboveBase` of ticket 28 for the view-only consumers, composite included.
4. The light loop becomes: base value by lobe kind, then `layerLight`.
5. `layerFeaturesOf` decodes also the single material.
Each point is a separate commit. Stop after any of them if the next one does not pay.
Rejected: a table of lobes evaluated by a loop (run-time dispatch in the hottest shader); generating the combinations (keeps the copies, hides them); splitting `shadeSurface` into files without removing a rule (moves lines, removes nothing).

## Removable
- Four quadrature bodies, one coat body, the per-combination branches of the light loop, one decode. The number of lines is measured after each step, not promised here.

## Callers, dependencies, risks
- All material modules, the exact module (`-fmetal-math-mode=safe`), decals and lit transparency include these headers.
- Association of products can change in the fast-math modules. The AIR text will differ; it is a diagnosis, not a gate (D22). The image gate decides, and it has no tolerance: a step that changes one pixel is dropped and recorded.
- Text tests on `material_shading.h`: ticket 88 replaces those that block this change; until then keep the pinned blocks.
- Tickets 56 (dead code) and 59 come first where they touch the same functions. 78, 80, 83 and 84 share files: agree the order with the coordinator.

## Metrics
- Quadrature bodies 5 → 1; coat lobe bodies 2 → 1; decodes 2 → 1.
- `shadeSurface` complexity 281 and 19 parameters: record the new values with `./phosphor quality`. No target is set.

## Steps
### Step 1 — Quadrature
**Do:** Point 1.
**Red:** Characterisation first: record the five functions on the CPU for alpha below and above 0.05 and angular radius 0.00465; the mutant with 64 samples must fail.
**Green:** Equal values on the CPU, RF82-1.
**Stop if:** the compiler does not inline the functor and the resolve time grows.

### Step 2 — Coat lobe and layer order
**Do:** Points 2 to 4.
**Red:** Characterisation rows for all pairs and for all lobes at once, front and back light; the mutant with swapped order fails.
**Green:** Rows equal within 1e-6, RF82-1.
**Stop if:** a consumer needs a flag to select its own variant of the rule: that rule is not shared, leave it out.

### Step 3 — Decode
**Do:** Point 5.
**Red:** The equality scenes of ticket 28a are the characterisation: a mutant that drops the coat normal scale must fail them.
**Green:** Stack and twin equal, single materials unchanged.
**Stop if:** scenes without layers get slower beyond the spread.

## Verification
- L1: "RF 82", "RF 28", "RF 06". L0: compile all modules, archive manifest unchanged in names.
- L3 and L2 (coordinator): the two gates, on a quiet machine for the time.

## Done when
- Each finished step has its gates recorded; steps not taken are listed with the reason.

## Rollback
One commit per point; each reverts alone.

## Out of scope
- New lobes and scatter (29). Material records (78). Transparency fragments (83). The denoiser's shared maths (84).

## Cold-read answer key
- Why after 28? Merging wrong copies would fix the wrong rule in place.
- Which difference must survive? The min form of the sheen per light against the view form.
- When is a step abandoned? When it needs a mode flag, or when the pass time grows beyond the spread.
