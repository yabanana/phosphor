# F16 implementation tickets — index and dependency graph

One file per ticket (`NN-name.md`, model in `TEMPLATE.md`). "Blocked by" lists
only real dependencies, each with its reason in the ticket. Owner-conditional
tickets are marked (owner): they exist only if the decision batch keeps them.

## Foundations and method

| # | title | roadmap | blocked by |
|---|---|---|---|
| 01 | Sponza D2 band tool, quiet gate and F16 baselines | method | — |
| 02 | Frozen GPU layouts, flags and function-constant budget | F16.1–4 | — |
| 03 | Options, report schema 13 and support-table entries | F16.1–4 | — |
| 04 | Transparency validation bench and `f16_check` runner (red) | F16.1 | 03, 06 |
| 05 | Independent blending-array reference | F16.1 | 04 |

## F16.1 — on-tile OIT

| # | title | blocked by |
|---|---|---|
| 06 | Blend mode end to end (description, loader, GPU flag, scene count) | 02 |
| 07 | Explicit imageblocks in the graph, executor and pipeline cache, with the capacity predicate | 02 |
| 08 | Transparent candidate list (blended instances leave the opaque list) | 06 |
| 09 | Transparency pass core: rows, resolve, composite, unlit blended surfaces (OIT-1, OIT-2) | 05, 07, 08 |
| 10 | Blending-array overflow: merge, mark, counter, report (OIT-3, OIT-4, OIT-5) | 09 |
| 11 | Back-to-front instance ordering of transparent candidates (timebox) | 08, 10 |
| 12 | Partial render in the Transparency pass | 09 |
| 13 | Indexed overflow fallback for blended instances | 09 |
| 14 | Lit blended surfaces: `shadeSurface` in the fragment stage (LIT-1) | 09 |
| 15 | Sun visibility on transparent fragments (LIT-2) | 14 |
| 16 | DDGI irradiance on transparent fragments (LIT-3) | 14 |
| 17 | Fog on transparent fragments (FOG-1, FOG-2) | 09 |
| 18 | Ray, shadow and light-list rules of blended instances | 06 |
| 19 | Cull classes, mirrored instances and double-sided blended surfaces | 09 |
| 20 | Reconstruction contract: reactive mask, clips, F8.7 suite | 14 |
| 21 | MetalFX denoised overlay route (owner, timebox) | 20 |
| 22 | Runtime activation and absence (hitch, graph key, zero cost) | 09 |

## F16.2 — glass and liquids

| # | title | blocked by |
|---|---|---|
| 23 | Opaque colour pyramid pass | 02 |
| 24 | Transmission routing and the raster-transport draw path | 06, 09 |
| 25 | Raster-transport reference (pyramid twin and declared model) | 04, 23 |
| 26 | Raster transport, thin-walled (RAS-1, RAS-2) | 14, 24, 25 |
| 27 | Raster transport, volume: exit point, absorption, foreground test, off-screen fallback (RAS-1, RAS-3, RAS-5) | 26 |
| 28 | Liquids: scene-depth thickness (RAS-4) | 27 |
| 29 | Dispersion on the raster transport (owner) | 27 |

## F16.3 — particles

| # | title | blocked by |
|---|---|---|
| 30 | Emitter component, emitter table and CPU particle re-simulator (PAR-2) | 02 |
| 31 | Particle pool kernels: update, stable compaction, spawn, drops; readback check (PAR-1) | 30 |
| 32 | Particle depth ordering | 31 |
| 33 | Particle raster with mesh shaders into the Transparency pass (PAR-4) | 09, 32 |
| 34 | Depth collision (PAR-3) | 31 |
| 35 | Particle lighting, fog and soft particles (PAR-5) | 33 |

## F16.4 — decals

| # | title | blocked by |
|---|---|---|
| 36 | Decal component, decal table and portable projection maths | 02 |
| 37 | Decal tile mask pass | 36 |
| 38 | Decal application at the three shading sites: colour, roughness, metallic, occlusion (DEC-1, DEC-2, DEC-3, DEC-6) | 37 |
| 39 | Textured decals with analytic gradients (DEC-5) | 38 |
| 40 | Decal normals by surface gradients, and emission (DEC-4) | 38 |
| 41 | Decals attached to instances and overlap order | 38 |
| 42 | Decal temporal probe (early, timebox) | 38 |

## Corpus, inherited defects, cost, closure

| # | title | blocked by |
|---|---|---|
| 43 | Khronos corpus with transparency and the transport matrix | 14, 26 |
| 44 | Inherited defects D01–D03 (owner) | 18 |
| 45 | Costs: budgets per feature, D2 band, archive, memory | 11–22, 26–29, 31–35, 38–42 |
| 46 | Phase closure: residue audit, final battery, handoff | all |

## Critical path

02 → 06 → 04 → 05 → 09 → 14 → 26 → 27 → 28 → 45 → 46 (eleven tickets).
Parallel lanes once 02 lands: {06, 07, 23, 30, 36, 03, 01}; once 09 lands:
{10, 12, 13, 14, 17, 19, 22, 24}; particles 30 → 31 → {32, 34} → 33 → 35 and
decals 36 → 37 → 38 → {39, 40, 41, 42} run beside the OIT lane until they meet
the Transparency pass (33) or stay independent of it (decals).
