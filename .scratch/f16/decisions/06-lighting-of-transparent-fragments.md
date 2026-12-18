# 06: Lighting of transparent fragments

Type: prototype (F16-S5) + research
Status: resolved (owner items in `00-owner-batch.md`); timings provisional
until the quiet-machine run recorded in `docs/opt-log.md`
Blocked by: none

## Question

The F13 lighting stack is compute on one guide surface per pixel. What lights a
blended surface, a raster-transmissive surface and a particle, with which
visibility, and at what cost?

## Facts

- `shadeSurface` takes the analytic light list, a sun visibility term, an
  optional GI irradiance, the declared environment and flags for who owns the
  ambient terms (`shaders/material_shading.h:713-720`); its light loop is
  `for (uint i = 0; i < frame.lightCount; ++i)` (`:1021`). It already runs in
  fragment functions (the indexed-overflow fragments,
  `shaders/forward_surface.inc:147,186,217`).
- Sponza D2 uses `--shadows rt --lighting restir --gi ddgi`: no CSM cascade
  exists in that configuration (`research/f15-d2-scripts/f15_d2_rotation.sh`);
  the DDGI atlas exists in every GI mode other than off
  (`src/platform/metal/gi_passes.cpp:128-135`).
- F16-S5 (commit f986b68a, `bench/results/f16-spike/f16-s5-fragment-lookups.json`),
  Metal 4, M5 Max, 1920×1080, one full-screen layer:
  - a shadow ray in a fragment function works: the render pipeline links the
    engine's `rt_alpha_lite` through
    `RenderPipelineDescriptor::setFragmentStaticLinkingDescriptor`, the
    intersection function table is created from the render pipeline state for
    `RenderStageFragment`, the TLAS and the table are bound through the
    argument table; fragment and compute results are bit-identical (0 of
    8 294 400 values differ) and 0 of 518 400 sampled rays disagree with the
    exact CPU BVH; cost 0.20–0.24 ms per layer on the procedural scene,
    0.50–0.51 ms on Sponza;
  - `giIrradiance` is callable unchanged from a fragment function: bit-identical
    to compute, 0.31–0.32 ms per layer;
  - the froxel fog prefix with the four-column blend: bit-identical, about
    0.06 ms per layer;
  - all three together: 0.55 ms (procedural) to 0.79 ms (Sponza) per
    full-screen layer; every negative control failed as required; 0 validation
    messages.
  - Overdraw without a side effect is removed by hidden surface removal: a
    per-layer cost is only measurable when every fragment has a side effect
    (the blending array is one).

## Answer

**Blended and raster-transmissive surfaces** are shaded by `shadeSurface` in
the fragment function of the Transparency pass with this declared light set:

| term | source | declared limit |
|---|---|---|
| sun | analytic light × visibility: one lite shadow ray per fragment when RT is active; the CSM cascade lookup (hard comparison, no transmittance map) when the shadow mode is CSM without RT; 1 with shadows off | unfiltered single ray (no penumbra filter); lite rays see glass as opaque and ignore blended casters (decision 10) |
| analytic local lights | the `lights[]` loop, unshadowed; every directional light, plus at most `transparentLightLimit` = 8 local lights nearest to the camera, selected by a new CPU step (`extractLights` keeps ECS order and has no camera, `src/renderer/scene_extract.cpp:40-76`) | no shadows from local lights, no emissive-triangle lights, no ReSTIR |
| diffuse indirect | `giIrradiance` at the fragment with the geometric normal and the current atlas (as the opaque path, `src/platform/metal/gi_passes.cpp:144`) when GI is on; the declared environment otherwise | DDGI probe resolution; unfiltered |
| specular indirect | the resolve-owned ambient specular of `shadeSurface` (declared environment) | no RT reflections, no SSR, no reflection probes on transparent fragments |
| emission | material emission | not a light source |
| fog | decision 05 | |

**Linking.** `PipelineDesc::linkedFunctions`, the intersection function
table and the trace reads are compute-only today
(`src/platform/metal/pipeline_cache.cpp:182-230`,
`src/platform/metal/gpu_memory.cpp:234-246`,
`src/platform/metal/acceleration_structures.cpp:1045-1054`); F16-S5 proved
linking in a vertex + fragment pipeline without an imageblock. The sun-ray
ticket extends them to the Transparency pipelines with a 1-day timebox;
fallback fixed in advance: blended instances of RT scenes are drawn by the
indexed vertex + fragment pipeline inside the Transparency pass.

**Module.** Transparent fragments run the fast resolve module (the exact
module covers only the two resolve kernels,
`src/pipeline/forward_variants.cpp:86-89`); `runsShadeSurface` lists the new
fragments so `SPECULAR_MS` is defined (`src/platform/metal/pipeline_cache.cpp:422-425`).

**Particles** are lit once per particle in the simulation kernels (compute)
with the isotropic model approved by the owner (E5): sun irradiance × lite
shadow-ray visibility / 4π + the mean of six axis DDGI irradiances / π (the
froxel-fog precedent, `shaders/fog.metal:31-40`), or the declared environment
without GI, stored in a 16-byte lit record; the mesh stage only reads it. No graphics-stage lookup is
needed for particles.

**Equality with the opaque path** is the reference (decision 12, LIT-1..3): a
blended surface with alpha 1 equals the same surface as OPAQUE in the
configuration where the opaque path evaluates the same terms.

**Cost model for budgets** (decision 13): per full-screen layer of lit
transparent coverage at 1080p about 0.6–0.8 ms for the three lookups plus the
BSDF; real scenes cover a fraction of the screen.

## Comments

- Reflection probes on transparent fragments (the same lookup the probe-only
  reflection path uses) are a candidate improvement, not baseline.
- The intersection function table of a render pipeline is separate from the
  compute ones: the Transparency module owns it and refills it when the RT
  scene rebuilds its tables.
