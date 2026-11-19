# F16 implementation tickets — index and dependency graph

One file per ticket (`NN-name.md`, model in `TEMPLATE.md`). "Blocked by" lists
only real dependencies, each with its reason in the ticket. Owner-conditional
tickets are marked (owner): they exist only if the decision batch keeps them.

## Foundations and method

| # | title | roadmap | blocked by |
|---|---|---|---|
| 01 | Sponza D2 band tool, quiet gate and F16 baselines (01a tools, 01b baselines) | method | — |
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
| 14 | Lit blended surfaces: `shadeSurface` in the fragment stage (LIT-1) (14a, 14b) | 09 |
| 15 | Sun visibility on transparent fragments (LIT-2) (15a ray, timeboxed with a fixed fallback; 15b CSM) | 14 |
| 16 | DDGI irradiance on transparent fragments (LIT-3) | 14 |
| 17 | Fog on transparent fragments (FOG-1, FOG-2) | 09 |
| 18 | Ray, shadow and light-list rules of blended instances (SHD-1..3) (18a RT, light list, proxy, CPU check; 18b CSM) | 06, 04 |
| 19 | One transparent draw stream: culling off, back faces discarded, mirrored instances, double-sided | 09 |
| 20 | Reconstruction contract: reactive mask, clips, F8.7 suite (20a, 20b) | 14 |
| 21 | ~~MetalFX denoised overlay route~~ — OUT of F16 (owner B3, 2026-11-19); the declared exclusion is implemented by 03 and 20 | — |
| 22 | Runtime activation and absence (hitch, graph key, zero cost) | 09 |

## F16.2 — glass and liquids

| # | title | blocked by |
|---|---|---|
| 23 | Opaque colour pyramid pass | 02 |
| 23b | Opaque depth copy pass (single owner; consumers 27b, 28, 34, 35) | 02 |
| 24 | Transmission routing and the raster-transport draw path | 06, 09 |
| 25 | Raster-transport reference (pyramid twin and declared model) | 04, 23 |
| 25b | Raster-transport rigs and runner keys (RAS-1..3, RAS-5), reference noise check | 04, 24, 25 |
| 26 | Raster transport, thin-walled (RAS-1, RAS-2) | 14, 24, 25 |
| 27 | Raster transport, volume: exit point with instance scale, absorption (RAS-1, RAS-3) | 26 |
| 27b | Raster transport: foreground test and off-screen fallback (RAS-5) | 27, 23b |
| 28 | Liquids: scene-depth thickness (RAS-4) | 27, 23b |
| 29 | Dispersion on the raster transport (owner C3: in) | 27, 27b |

## F16.3 — particles

| # | title | blocked by |
|---|---|---|
| 30 | Emitter component, emitter table and CPU particle re-simulator (PAR-2) | 02 |
| 31 | Particle pool kernels: update, stable compaction, spawn, drops; readback check (PAR-1) (31a kernels, 31b readback check) | 30, 03, 04 |
| 32 | Particle depth ordering | 31 |
| 33 | Particle raster with mesh shaders into the Transparency pass (PAR-4) | 09, 32 |
| 34 | Depth collision (PAR-3) | 31, 23b |
| 35 | Particle lighting, fog and soft particles (PAR-5) (35a lighting, 35b fog and soft fade) | 33, 17, 23b |

## F16.4 — decals

| # | title | blocked by |
|---|---|---|
| 36 | Decal component, decal table and portable projection maths | 02 |
| 37 | Decal tile mask pass | 36, 03 |
| 38a | Guide capture signals (`--capture-linear-signal guide-*`) | 03 |
| 38b | Decal application in the resolve and guides kernels (DEC-1, DEC-2, DEC-3) | 37, 38a, 04 |
| 38c | Decal application in the indexed-overflow fragments and DI receivers (DEC-6) | 38b |
| 39 | Textured decals with analytic gradients (DEC-5) | 38b |
| 40 | Decal normals by surface gradients, and emission (DEC-4) | 38b, 39 |
| 41 | Decals attached to instances (Decal rows pass) and overlap order | 38b, 37 |
| 42 | Decal temporal probe (early, timebox, fallback fixed by K2) | 38b, 04 |

## Corpus, inherited defects, cost, closure

| # | title | blocked by |
|---|---|---|
| 43 | Khronos corpus with transparency (four BLEND models) and the transport matrix | 14, 26, 27 |
| 44 | Inherited defects D01–D03, D07 (owner J2: in) (44a D01, 44b D02/D03/D07) | 18 |
| 45 | Costs: budgets per feature, D2 band, archive, memory | 11–22, 26–29, 31–35, 38–42 |
| 46 | Phase closure: residue audit, final battery, handoff | all |

## Critical path

02 → 06 → 04 → 05 → 09 → 14 → 26 → 27 → 27b → 28 → 45 → 46 (twelve tickets).
Parallel lanes once 02 lands: {01, 03, 06, 07, 23, 23b, 30, 36}; once 09
lands: {10, 12, 13, 14, 17, 19, 22, 24}; particles 30 → 31 → {32, 34} → 33 →
35; decals 36 → 37 → 38a/38b → {38c, 39, 40, 41, 42}.
