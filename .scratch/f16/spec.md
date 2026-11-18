# F16 — On-tile transparency, particles, decals (spec)

Status: draft for refinement (owner decisions pending are listed in
`decisions/00-owner-batch.md`; the values marked **[D01]**, **[D03]**,
**[D13]** are filled from the spike record)
Roadmap: F16.1–F16.4 (`docs/ROADMAP.md:716-722`); F16.5 stays a candidate.
Base: `origin/main` 06750122. Decisions `decisions/01..13`; research
`research/`; audit `audit.md`; glossary `GLOSSARY.md`; ADR-0001…0007.

## Problem Statement

Phosphor renders every surface as opaque. Content with glTF `alphaMode BLEND`
loads with a warning and is drawn as a solid surface; a scene cannot contain a
window drawn by rasterisation, a sheet of water, smoke, sparks or a decal.
Glass exists only through the ray-traced transport of F15, which needs
`--rt on` to show what is behind it and costs milliseconds on glass-heavy
views. Nothing in the frame can composite several partially transparent
surfaces in the right order, and nothing can modify the material of a surface
after it was authored.

## Solution

Phosphor gains a Transparency pass that composites blended surfaces,
transmissive surfaces on a raster transport and particles in tile memory,
order independently up to a fixed number of rows per pixel and with a counted,
declared approximation beyond it. Transmissive materials keep one description
and one BSDF and choose between the ray-traced transport of F15 and a raster
transport that refracts the opaque image. A GPU particle system simulates
emitters reproducibly and draws them into the same pass. Decals modify the
material of opaque surfaces before lighting, so every light path sees them.
Scenes that use none of this render exactly as before and pay nothing.

## User Stories

1. As a content author, I want a glTF material with `alphaMode BLEND` to be
   composited by its alpha, so that labels, panes and foliage cards look as
   authored.
2. As a content author, I want overlapping blended surfaces to composite in
   depth order whatever order I exported them in, so that I do not sort meshes.
3. As a content author, I want interpenetrating blended surfaces to be correct
   per pixel, so that crossing panes do not pop.
4. As a content author, I want vertex-colour alpha and base-colour alpha to
   both act as coverage, so that existing assets keep their look.
5. As a content author, I want an unlit blended material to show its colour
   exactly, so that UI-like cards in the world are predictable.
6. As a content author, I want blended surfaces to be lit by the sun, the
   analytic lights and the indirect light of the scene, so that they belong to
   it.
7. As a content author, I want fog to affect a blended surface by its own
   distance, so that a far pane fades like the wall next to it.
8. As a content author, I want glass to refract the opaque scene without ray
   tracing, so that glass looks like glass with `--rt off`.
9. As a content author, I want rough glass to blur what is behind it, so that
   frosted panes work.
10. As a content author, I want tinted, thick glass to absorb by its thickness,
    so that coloured bottles look right.
11. As a content author, I want a water surface to absorb by the real depth of
    the water under each pixel, so that shallows are clear and depths are dark.
12. As a content author, I want the same glass material to work with both
    transports, so that I author it once.
13. As a content author, I want to place emitters in a scene with rate,
    lifetime, velocity, size and colour over life, so that I can build smoke,
    sparks and dust.
14. As a content author, I want particles to be lit by the scene and shadowed
    by the sun, so that smoke in a dark room is dark.
15. As a content author, I want particles to bounce on what the camera sees, so
    that sparks land on the floor.
16. As a content author, I want additive and alpha-blended particles, so that
    fire and smoke both work.
17. As a content author, I want to place decals as boxes with base colour,
    normal, roughness, metallic and emission, so that I can add stains, signs
    and damage without new geometry.
18. As a content author, I want decals to follow a moving object they are
    attached to, so that a painted number stays on its car.
19. As a content author, I want overlapping decals to apply in an order I set,
    so that the result is stable.
20. As a content author, I want a decal's normal detail to bend the lighting of
    the surface correctly on curved and tilted receivers.
21. As a content author, I want the support report to say, per material, which
    transport renders its transmission and which approximations apply.
22. As an application developer, I want the image of a scene to be identical
    run to run with the same seed, including particles, so that tests can
    compare images.
23. As an application developer, I want to pause the simulation and get the
    same frame again, so that capture tools work.
24. As an application developer, I want a full particle pool to be reported,
    never silent, so that I can size it.
25. As an application developer, I want to switch a feature on at runtime
    without a hitch longer than the existing bench-switch bound.
26. As an application developer, I want scenes without blended materials,
    emitters or decals to cost exactly what they cost before.
27. As an application developer, I want the report JSON to expose transparent
    coverage, blending-array overflow pixels, particle counts and decal counts.
28. As an application developer, I want a command-line switch for each new
    feature and for the transmission transport.
29. As the owner, I want every gate to have a frozen threshold, a reference
    that models the declared approximations and a negative control that fails.
30. As the owner, I want the Sponza D2 frame time inside the regression band
    after every ticket.
31. As the owner, I want the F13/F14 corpus, `visual_check` and `f15_check` to
    keep their images and states.
32. As the owner, I want every approximation and exclusion declared in the
    support table and in the handoff, never discovered.
33. As a renderer developer, I want one frozen set of GPU layouts before the
    parallel tickets start, so that tickets do not collide in `gpu_types.h`.
34. As a renderer developer, I want an a-priori check that refuses a blending
    array that does not fit tile memory, because the GPU fails silently.
35. As a renderer developer, I want the Transparency pass to exist in the graph
    only while something uses it, so that no empty encoder breaks the timings.
36. As a renderer developer, I want one decal function shared by every site
    that shades a surface, so that the guides and the image never disagree.
37. As a renderer developer, I want the forced indexed-overflow path to give
    the same image as the meshlet path with transparents and decals.
38. As a renderer developer, I want the forced-Apple9 path exercised for every
    feature with `--pipeline-sync`.
39. As a verifier, I want an independent CPU reference for the blending array,
    the raster transport, the particle pool and the decal projection.
40. As a verifier, I want temporal clips for a moving camera over blended
    surfaces, a moving light over particles and a moving decal.

## Implementation Decisions

### Scope

- F16.1: blend mode end to end; the Transparency pass; the blending array in
  an explicit imageblock with raster order groups; counted overflow; lighting
  and fog of transparent fragments; the ray, shadow and light-list rules of
  blended surfaces; the reconstruction contract.
- F16.2: the opaque colour pyramid; the raster transport (thin-walled and
  volume); liquids; the routing between transports.
- F16.3: emitters; the particle pool and its simulation; depth ordering;
  mesh-shader raster into the Transparency pass; depth collision; lighting.
- F16.4: decals: table, tile mask, application inside the shared shading
  function at every site, normal blending, attachment to instances.
- Out of the product default path: the legacy indexed forward path keeps
  blended materials opaque (declared).

### Composition order (contract)

1. Opaque and alpha-tested geometry into the visibility buffer; lighting,
   material resolve (with decals), reflection composite: unchanged passes.
2. Sky and aerial perspective, clouds, froxel fog at the opaque depth:
   unchanged.
3. Opaque colour pyramid (only while a surface uses the raster transport).
4. Particle simulation kernels (only while the scene has an emitter); they read
   the final opaque depth of the frame.
5. Transparency pass: blended surfaces and raster-transport surfaces in
   scene-store slot order per cull class, then particles in pool order; each
   fragment carries the fog of its own distance; resolve over the opaque image.
6. Reconstruction (native spatial, MetalFX temporal, MetalFX temporal
   denoised), then post.

The fog of the opaque image is not re-applied after the transparents: a
transparent fragment of opacity `a`, shaded radiance `C`, at view depth `d`
contributes `a·(C·T(0,d) + I(0,d))` premultiplied and `1 − a` as
transmittance (decision 05).

### The Transparency pass

- A raster pass with its own tile size, never fused with another pass
  (standalone). Colour target: a new HDR texture at the size of the scene
  depth, viewport and scissor on the active region; depth attachment: the
  scene depth, loaded, compare greater-or-equal (reverse-Z), no depth write, no
  store. An initial full-region step copies the incoming HDR into the colour
  target and clears the blending array; a final step resolves the array over
  the colour. The pass therefore always records work.
- The pass, its pipelines and its buffers exist only while the scene has a
  blended material, a raster-transport material or an emitter (decision 11).
- Blended and raster-transport meshes are excluded from the visibility passes
  and from Hi-Z by a third material pass of the meshlet object stage (code
  behind the reserved constant `TRANSPARENCY`); in the Transparency pass their
  candidates are tested once against the final Hi-Z of the frame.
- Indexed overflow: the opaque overflow fallback skips blended instances; the
  Transparency pass draws them indexed in that frame. The forced-overflow image
  equals the meshlet image (gate).
- Cull classes follow F5 (back, back mirrored, none); blended surfaces of
  double-sided materials draw both faces in one fragment stream.

### Blending array (imageblock contract)

- Multi-layer alpha blending: K rows per pixel sorted front to back; a row is
  premultiplied colour (signed, half float RGB), transmittance (half float) and
  depth (float32, reverse-Z, 0 = empty); a per-pixel fragment counter (uint).
  **[D01]** K = 4, block size 52 bytes, tile 16×16, as a single explicit
  imageblock struct declared once in a header shared by C++ and MSL, with
  `static_assert(sizeof == 52)` and one raster order group for all members.
- Insertion: ordered insertion by depth (a fragment with a depth equal to a
  stored row goes in front of it); on overflow the two farthest rows merge:
  colour `A_i + A_{i+1}·T_i`, transmittance `T_i·T_{i+1}`, depth of the nearer
  row (R57). The counter is incremented for every fragment.
- Resolve: `opaque · ΠT + Σ A_j · Π_{i<j} T_i`; a pixel whose counter exceeds K
  increments the frame's blending-array overflow counter (a device buffer
  written by the resolve) and is reported.
- Capacity: a portable predicate `imageblockFits(tile, explicit bytes,
  attachments)` reproduces the measured limits (decision 01); the graph refuses
  to compile a pass and the pipeline cache refuses a request that fails it
  (hard error with the sizes in the message); the executor sets
  `imageblockSampleLength` from the pipeline. The validation layer is not the
  mechanism.
- Ordering guarantee: the GPU runs overlapping fragments of the pass in
  submission order (raster order group); the engine's submission order is
  fixed (above). With at most K fragments per pixel the image is independent of
  the submission order; beyond K it is deterministic for a given scene and
  seed.
- Partial render: **[D03]** (filled from F16-S4: either "contents survive, no
  bound", or the bound on transparent triangles per pass with its counted
  fallback).

### Lighting of transparent fragments (decision 06)

`shadeSurface` in the fragment stage with: the analytic light list (at most
`transparentLightLimit` local lights, unshadowed), sun visibility by one lite
shadow ray per fragment when RT is active (CSM lookup when CSM is the shadow
mode without RT, 1 with shadows off), DDGI irradiance at the fragment when GI
is on or the declared environment, the resolve-owned ambient specular. No
ReSTIR, RT reflections, probes, emissive-triangle lights or denoiser.
Transparent fragments use the pipeline's feature-union specialisation and the
resolve module rule of F15 (exact module for scenes with material features).

### Transmission routing and the raster transport (decision 07)

`--transmission rt | probes | raster | auto`; `auto` = `rt` with RT active,
`probes` otherwise (the F15 behaviour: owner item). A blended transmissive
material and a liquid always use the raster transport. The raster transport is
the declared model of decision 07 (one refraction at entry, exit point from
the thickness hint or from the scene depth for liquids, pyramid sample with a
roughness level of detail, `c^(x/d)` absorption, foreground test, declared
fallback off screen). Its fragment contributes the reflection and the signed
refraction term to one row with a scalar transmittance.

The opaque colour pyramid: RGBA16F, level 0 at render resolution, a declared
separable downsampling filter per level, built by compute from the fogged
opaque image; a transient of the graph.

### Reconstruction (decision 04)

Transparents are composed before the upscale in every mode and write neither
depth nor motion. Native spatial: nothing else. MetalFX temporal (unlit path):
the resolve raises the reactive mask to `max(existing, min(1 − ΠT,
reactiveLimit))`. MetalFX temporal denoised: owner item (overlay route with a
timebox and the fallback "composite with reactive 1; raster transport
unavailable").

### Particles (decision 08)

- `ParticleEmitterComponent` → per-frame emitter table (CPU extraction, frame
  upload ring) with the spawn count of the step.
- Pool: fixed capacity **[owner, recommended 65 536]**, two ping-pong state
  buffers of 48-byte particles (position, age, velocity, lifetime, birth index,
  emitter index and generation, size, flags) and one buffer of 16-byte lit
  records. Emitter slots carry a generation; a particle whose emitter
  generation no longer matches dies at the next update.
- Step, in this order, all kernels with bounded loops: update (integrate, age,
  collide, mark dead) → stable compaction → spawn (append in emitter order,
  clamp to capacity, count drops per emitter) → depth ordering (stable counting
  sort into view-depth slices, back to front; owner item) → lighting.
- Random numbers: a counter-based hash of (emitter seed, birth index,
  channel). Fixed timestep in benchmark mode. Pause is a zero timestep.
- The integrator lives in a header shared by C++ and MSL compiled with
  contraction off; `--debug-particles N` reads the pool back every N frames and
  compares it with the CPU re-simulation (count, order, drops, state), exit 1
  on failure; `--debug-particles-corrupt order|seed|drop` must each fail.
- Raster: one indirect mesh draw on a 2D grid, a mesh threadgroup per 32
  particles, argument buffer ordered at Object|Mesh, camera-facing quads with
  an analytic soft disc, optional soft-particle fade against the final Hi-Z
  level 0 (a texture, never the depth attachment), per-particle fog in the mesh
  stage, blending-array insertion (alpha) or a row with transmittance 1
  (additive).
- Collision: current-frame opaque depth and the geometric-normal guide,
  thickness window, restitution; none off screen.
- Declared exclusions: no shadows from particles, not in the TLAS, not light
  sources, no local-light DI, no decals on particles, no motion vectors.

### Decals (decision 09)

- `DecalComponent` → per-frame table of 128-byte `GPUDecal` records sorted by
  (sort order, entity id), at most **[owner, recommended 64]**.
- Decal tile mask: a compute pass writes one 64-bit mask per 16×16 screen tile
  from the conservative projection of each box; present only with decals.
- Application: `applyDecals` inside `shadeSurface` after material sampling and
  before the BSDF, behind the reserved constant `DECALS`; it runs at the three
  lit-path sites (resolve, guides kernel, indexed-overflow fragments), reads
  the tile mask at the pixel, iterates set bits in ascending order, tests the
  world position against the box, uses analytic UV gradients from the pixel's
  ray differential and the geometric plane, blends colour / roughness /
  metallic / occlusion linearly per enabled channel and normals as accumulated
  surface gradients, adds emission in the resolve.
- A decal attached to an instance follows its transform and applies only to
  pixels of that instance slot.
- Declared exclusions: not on blended surfaces, raster-transport surfaces or
  particles; not at secondary RT hits; not in the legacy forward path.

### Rays, shadows, light list (decision 10)

A blended instance is non-opaque; transmitted shadow rays accumulate
`ln(1 − alpha)` and continue; every other ray type rejects the hit; CSM depth
maps exclude blended casters and the transmittance map attenuates by coverage
while it is active; blended emissive meshes leave the light list. Particles
are not in the TLAS. Neither RT payload changes size.

### GPU layouts, constants, options (frozen by the first contract tickets)

- `src/renderer/gpu_types.h`: `MATERIAL_FLAG_BLEND` (bit 4),
  `MATERIAL_FLAG_SCENE_THICKNESS` (bit 5); `GPUParticle` (48 B),
  `GPUParticleLit` (16 B), `GPUEmitter`, `GPUDecal` (128 B),
  `GPUTransparencyParams`, each with a size `static_assert`; no change to
  `GPUMaterial` size (80 B), `GPUDISurface` (96 B), `RtPayload` (128 B),
  `RtPayloadLite` (16 B, gains its missing `static_assert`).
- `src/renderer/oit_layout.h` (new, shared C++/MSL): the blending-array struct,
  K, the tile size, `imageblockFits`.
- Function constants (reserved, undefined = 0 = absent): `TRANSPARENCY` = 28
  (bit 0 blended surfaces, bit 1 raster transport), `DECALS` = 29. Index 30
  stays free. `MAX_FUNCTION_CONSTANTS` 8 → 12; exceeding it is a hard error.
- Material description version 1 → 2: `alphaMode` (opaque | mask | blend) in
  the base block; thickness source (hint | scene depth) in the volume block;
  version-1 files load unchanged.
- Options: `--transparency on|off` (off = blended materials rendered opaque as
  in F15), `--transmission rt|probes|raster|auto`, `--particles on|off`,
  `--particle-capacity N`, `--particle-sort on|off`, `--decals on|off`,
  `--oit-debug rows|overflow`, the debug checks above. Defaults: owner item.
- Report schema 12 → 13: objects `transparency` (pass present, covered pixels,
  overflow pixels, rows, tile size, deferred draws), `particles` (alive,
  spawned, dropped, capacity), `decals` (count, tiles touched).
- Support table: one entry per declared approximation and exclusion of this
  spec.

### Pipelines and archive

New pipelines are requested only through `PipelineCache`; the archive grows by
targeted updates harvested from the F16 fixtures; every ticket that adds a
pipeline lists its descriptors and runs `archive_check` and `hitch_check`.
Budget: **[D13]**.

### Graph passes and barriers

| pass | type | reads (stage) | writes | present when |
|---|---|---|---|---|
| Opaque colour pyramid | compute | incoming HDR (Dispatch) | pyramid mips | raster transport in the scene |
| Particle update / compaction / spawn / order / lighting | compute | emitter table, final Hi-Z, normal guide, DDGI atlas, TLAS (Dispatch) | pool, lit records, draw arguments, counters | an emitter in the scene |
| Decal tile mask | compute | decal table (Dispatch) | tile masks | a decal in the scene |
| Transparency | raster, standalone, tile size [D01] | incoming HDR, pyramid, fog buffers, DDGI atlas, light list (Fragment); TLAS and intersection table (Fragment); candidate lists, final Hi-Z, pool, draw arguments (Object, Mesh) | transparent HDR (colour), overflow counter, reactive mask (when the mode needs it) | blended or raster-transport material or emitter |

Rules that apply: mesh indirect arguments and object-stage reads of compute
data are ordered at Object|Mesh; a consumer at Fragment of a queue barrier is
legal; no fragment or tile producer barrier inside the encoder; the decal tile
mask is consumed by compute kernels (Dispatch) and by the overflow fragments
(Fragment).

## Testing Decisions

- A good test compares an image or a read-back buffer with an independent
  reference written from this specification; it never asserts on shader
  internals.
- Seams: the launch options and scene description (highest seam: a named
  scenario of the validation bench), the linear capture and the report JSON,
  the pool readback. Prior art: `tools/f15_check.py` with
  `src/testbench/material_validation.cpp` scenarios, `--debug-gpu-scene`,
  `tools/f15_*_overflow_check.sh`, `tools/f15_clip_check.py`.
- A new validation bench class holds named frozen rigs for transparency,
  particles and decals; `tools/f16_check.py` (plan / run / evaluate, GPU lock,
  `--pipeline-sync`, thresholds table copied from decision 12, a negative
  control per gated key) is created before the features and starts red.
- References: `tools/f16_reference.py` (blending array, fog closed form, decal
  projection), a raster-transport reference, a particle re-simulator
  (portable C++ with doctests and a Python twin for images); Mitsuba 3.9.1 and
  the F15 RT transport for the thin-walled physical gate.
- Every ticket fills the F16 path matrix: meshlet | indexed overflow | forced
  Apple9 | `--rt on/off` | reconstruction mode and reactive mask | fog,
  atmosphere, clouds | mirrored instances | runtime activation | partial
  render | async-compute and graph-transients | scenes without the feature
  (pass absent, 0 px, 0 ms).
- Regression after every ticket: ctest, `metal_syntax_check`,
  `tools/visual_check.sh` (also with `--debug-async-compute` and
  `--debug-graph-transients`), `archive_check`, `hitch_check`, `variant_check`
  when pipelines change, `tools/f15_check.py` and the F13/F14 corpus subsets
  named by the ticket, the Sponza D2 band when shading code that Sponza runs
  changes.

## Identity criterion

- Scenes without blended materials, raster transport, emitters and decals:
  0 px on `visual_check`, the F13/F14 corpus and `f15_check` states unchanged,
  Sponza D2 inside the band, pipeline descriptors byte-identical.
- With `--transparency off` every existing image is 0 px, including the two
  corpus models with blended materials.
- New baselines, decided by the owner: ClearCoatTest and DiffuseTransmissionTest
  with transparency on.
- Within F16: the identities of decision 12 (OIT-2, DEC-1, DEC-3, PAR-1), each
  stated within one resolve module.

## Budgets

**[D13]** (decision 13: Sponza D2 band, per-feature budgets on named fixtures
in ms and MiB, archive growth; proposed from the spike record, fixed by the
owner).

## Declared approximations (support table)

1. Blending array: exact up to K fragments per pixel; beyond K the merge is
   weakly order dependent; overflow pixels are counted.
2. Transparent lighting: the reduced light set of decision 06; single
   unfiltered shadow ray; lite rays see glass as opaque.
3. No aerial perspective on transparent fragments; no transparents inside or
   above the cloud layer.
4. Raster transport: the model of decision 07 (one refraction, thickness
   hint, no transparents in the refraction, scalar transmittance for what is
   behind).
5. Liquids: one scene-depth lookup; exact for a plane-parallel layer.
6. Particles: collision only against what the camera sees; no shadows, not in
   reflections or GI.
7. Decals: opaque receivers only; absent at secondary hits.
8. Blended surfaces: invisible to reflection, GI, AO and fog rays; coverage
   shadows only through transmitted shadow rays and the transmittance map.
9. Legacy forward path: blended materials opaque, no decals, no particles.

## Out of Scope

- F16.5 (simulated volumetric smoke and fire) unless promoted.
- Moment-based OIT (OPT-7.6), fully on-tile OIT and decals (OPT-7.9): unselected
  candidates of the OPT catalogue.
- The F15 follow-ups (`combo-all-lobes-env`, chess subsurface bound,
  `aniso-narrow-sun`, archive build time, spot falloff on secondary paths),
  the rough-glass history and virtual-image reprojection unless the owner puts
  them in.
- F14.5 weather. Track Studio (ADR-0001). F17 and later.
- Physical Apple9 / T0 certification (`EXTERNAL_VALIDATION_PENDING`).

## Further Notes

- Package order: D2 band tool and baselines → frozen layouts and options →
  validation bench, runner and references (red) → blend mode and imageblock
  plumbing → Transparency pass core against the reference → overflow, partial
  render, indexed overflow, lighting, fog, rays → raster transport and liquids
  → particles → decals → corpus, costs, closure. The early temporal probe runs
  as soon as the decal function exists.
- One GPU process at a time under the shared lock; timing only on a quiet
  machine through the versioned band tool; battery pacing; targeted archive
  updates; commits per verified change with task IDs; ticket status lines
  updated in the same commit.
