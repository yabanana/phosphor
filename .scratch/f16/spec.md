# F16 — On-tile transparency, particles, decals (spec)

Status: refined after the owner decisions of 2026-11-19
(`decisions/00-owner-batch.md`, all as recommended) and the writers' findings
(`reviews/writer-findings.md`); subject to the refinement rounds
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
3. Opaque depth copy (only while a consumer needs it) and opaque colour
   pyramid (only while a surface uses the raster transport).
4. Particle simulation kernels (only while the scene has an emitter); they read
   the opaque depth copy of the frame.
5. Transparency pass: blended surfaces and raster-transport surfaces back to
   front by instance in one draw stream, then particles back to front through
   their draw-order index list; each fragment carries the fog of its own
   distance; then the Transparency composite over the opaque image.
6. Reconstruction (native spatial, MetalFX temporal), then post. MetalFX
   temporal denoised is outside F16 (owner B3): with `--lighting-denoise
   metalfx` transparents composite with reactive 1 and the raster transport is
   refused (declared).

The fog of the opaque image is not re-applied after the transparents: a
transparent fragment of opacity `a`, shaded radiance `C`, at view depth `d`
contributes `a·(C·T(0,d) + I(0,d))` premultiplied and `1 − a` as
transmittance; an additive fragment contributes `a·C·T(0,d)` (decision 05).

### The Transparency pass

- A raster pass with its own tile size, never fused with another pass
  (standalone). Colour target: "Transparent accumulation", RGBA16F, at the size
  of the scene depth, cleared to (0, 0, 0, 1), viewport and scissor on the
  active region; depth attachment: the scene depth, loaded, compare
  greater-or-equal (reverse-Z), no depth write, stored (post and MetalFX read it
  later). An initial tile
  kernel clears the blending array; a final step resolves it into the colour
  target as (premultiplied transparent colour, total transmittance). The pass
  therefore always records work.
- "Transparency composite", a compute pass, writes the next HDR version at the
  incoming HDR's size and format: `max(incoming · T_total + transparent colour,
  0)`. Where nothing transparent covers a pixel, `T_total` is exactly 1 and the
  colour exactly 0, so the pixel is bit-identical to the incoming HDR. The
  composite also raises the reactive mask in the mode that needs it.
  Rationale (F16-S1/S2/S3): the pass's sample length is the explicit rows plus
  every colour attachment rounded up to 8 bytes; with the Float32 HDR as
  attachment, 48 bytes of rows reach the 64-byte limit; an RGBA16F
  accumulation target leaves 8 bytes and removes the copy of the HDR into the
  pass.
- The pass, the composite, their pipelines and buffers exist only while the
  scene has a blended material, a raster-transport material or an emitter
  (decision 11), and every optional F16 pass enters the graph only when all
  its pipelines are final (no pass binds a non-final pipeline; the feature is
  inactive for that frame and counted). A run-time edit that makes a material
  BLEND sets the blend flag only once the transparency pipelines and the
  `TRANSPARENCY` candidate kernels are final; until then the material stays
  opaque and the frames are counted (round-2 directive R7).
- Blended and raster-transport instances are excluded where the opaque
  meshlet candidate list is built, inside the existing "Meshlet candidates"
  pass (code behind the reserved constant `TRANSPARENCY`), and get their own
  candidate list there, with one joint overflow gate read by "Draw build"
  (either list overflows → the frame takes the indexed path); the list is put
  back to front by instance inside the same pass (decision 02, ticket 11).
  Mesh-shader raster order is gated before it is relied on (meshlet == forced
  overflow, 0 ULP, on a sorted rig); if it fails, transparent draws take the
  indexed path every frame. The Transparency pass object stage
  tests each transparent meshlet once against the final Hi-Z (conservative:
  in an overflow frame the Hi-Z holds no meshlet depth and culls nothing).
  Presence counts referenced blended materials (instances), not library
  entries. The opaque visibility object and mesh stages do not change.
- One transparent draw stream with culling off: back faces of single-sided
  materials are discarded in the fragment (the mirrored-instance rule of F5
  decides which face is the back face); three per-class draws would force a
  class-major submission order and break the back-to-front contract beyond
  4 fragments per pixel.
- Transparent draws use only final pipelines: while a pipeline compiles its
  draws are skipped and counted (`transparency.deferred_draws`); the base
  fallback of `FeaturePipelines` would draw a wrong image (e.g. a specular lobe
  on an unlit material).
- Stages: the Transparency pass has its own mesh stage `transparency_mesh`
  (twin of `meshlet_mesh` that also outputs the instance volume scale) and its
  own indexed vertex stage `transparency_vs` with the same output struct, so
  every transparent fragment function has one input layout; it encodes its
  indexed draws itself with its own argument table (the lit overflow path's
  `SceneRenderer::encodeOverlay` table cannot carry the transparency
  bindings).
- Indexed overflow: when either candidate list overflows, the three opaque
  overflow passes (visibility fallback, shadow receiver prepass, DI receivers)
  skip blended instances (vertex stage) and the Transparency pass draws them
  indexed in that frame. The forced-overflow image equals the
  meshlet image (gate).
- Transparent geometry per pass is capped at 4 M triangles (blended and
  raster-transport triangles drawn plus two per drawn particle); the excess is
  not drawn and is counted (`transparency.capped_triangles`) (decision 03).

### Opaque depth copy

"Opaque depth copy": a compute pass that copies the scene depth after the
indexed overflow fallback into an R32F texture at the depth's size. Consumers:
the raster transport's foreground test and liquid thickness, soft particles,
particle collision. Present only while a consumer is present. The Hi-Z is not
a substitute (half resolution, farthest of 2×2, built before the overflow
geometry writes depth).

### Blending array (imageblock contract)

- Multi-layer alpha blending (R57): K = 4 rows per pixel sorted front to back;
  a row is premultiplied colour and transmittance (`half4`, signed colour) and
  depth (`float`, reverse-Z, 0 = empty). The struct is declared once in
  `src/renderer/oit_layout.h` (shared C++/MSL) as eight named members
  `half4 c0..c3; float z0..z3;` (48 bytes, `static_assert`), each with
  `[[raster_order_group(0)]]` (a group on a nested struct does not order draws,
  F16-S1). Tile 32×16. Sample length = 48 + 8 (RGBA16F accumulation) = 56 of
  64 bytes; 32 × 16 × 56 = 28 672 of 32 768. Rejected by measurement:
  half-float depth (order dependent within K), 2 rows (errors from the third
  fragment), `rgb9e5` colour (unsigned, coarser).
- Insertion: ordered insertion by depth (a fragment with a depth equal to a
  stored row goes in front of it); on overflow the two farthest rows merge:
  colour `A_i + A_{i+1}·T_i`, transmittance `T_i·T_{i+1}`, depth of the nearer
  row. A merge sets the overflow mark of the pixel (the sign bit of the last
  row's depth: depths are positive, so no extra byte is needed).
- Resolve: colour `Σ A_j · Π_{i<j} T_i`, transmittance `ΠT`; a marked pixel
  increments the frame's blending-array overflow counter (a device buffer) and
  is reported.
- A discarded fragment leaves the rows unchanged; fragments behind the opaque
  depth are rejected by the depth test before they reach the rows (measured).
- Capacity: `imageblockFits(tileW, tileH, explicitBytes, colourBytes[])`:
  `sample = explicit + roundUp8(Σ colour bytes)`, fits iff `sample <= 64` and
  `tileW · tileH · sample <= 32768` (0 mismatches in 315 measured cases,
  decision 01). The graph refuses to compile a pass and the pipeline cache
  refuses a request that fails it (hard error with the sizes in the message);
  the graph declares the pass's explicit length (pass descriptors are built at
  graph compile, pipelines appear asynchronously) and the executor sets
  `imageblockSampleLength` from it; the pipeline cache refuses a pipeline whose
  reported sample length differs from the declaration. The
  validation layer is not the mechanism: above the limit the GPU draws nothing
  and reports nothing.
- Ordering guarantee: the GPU runs overlapping fragments of the pass in
  submission order (raster order group; the attribute is mandatory and its
  absence does not compile); the engine's submission order is fixed (decision
  02). With at most 4 fragments per pixel the image is independent of the
  submission order (bit-identical); beyond 4 it is deterministic for a given
  scene, camera and seed, and weakly order dependent.
- Partial render: no loss of contents observed up to 40 M triangles × 16
  varyings; the flush could not be provoked (decision 03). The 4 M cap and a
  fixture at the cap bound the risk.

### Lighting of transparent fragments (decision 06)

`shadeSurface` in the fragment stage with: every directional light and at most
8 local lights nearest to the camera (unshadowed; selected by a new CPU step),
sun visibility by one lite shadow ray per fragment when RT is active (CSM
lookup when CSM is the shadow mode without RT, 1 with shadows off), DDGI
irradiance at the fragment with the geometric normal and the current atlas
when GI is on, or the declared environment, the resolve-owned ambient specular.
No ReSTIR, RT reflections, probes, emissive-triangle lights or denoiser.
Transparent fragments run the fast resolve module (the exact module covers only
the two resolve kernels) and are listed by `runsShadeSurface`.
`PipelineDesc::linkedFunctions`, intersection function tables and trace reads
are extended from compute to the Transparency pipelines (timebox 1 day);
fallback fixed in advance: blended instances of RT scenes are drawn by the
indexed vertex + fragment pipeline (the combination F16-S5 proved).
Texture sampling in the fragment uses raster derivatives (the resolve uses
analytic ones): untextured fixtures are gated, textured ones reported.

### Transmission routing and the raster transport (decision 07)

`--transmission rt | probes | raster | auto`; `auto` = `rt` with RT active,
`probes` otherwise (the F15 behaviour, owner C1); `probes` with `--rt on` is
refused. A blended transmissive material and a liquid always use the raster
transport. The routing reaches the GPU as bit 2 of `TRANSPARENCY`
(`TRANSPARENCY_ROUTE_TRANSMISSIVE`). The raster transport is the declared
model of decision 07 (one refraction at entry, exit point from the thickness
hint × instance scale or from the opaque depth copy for liquids, pyramid
sample with the level of detail `log2(width) · r' · clamp(2·ior − 2, 0, 1)`,
`r' = (roughness − 0.04)/0.96`, `c^(x/d)` absorption, foreground test with a
1e-3 view-depth margin, environment fallback over a 0.05 edge band).
`shadeSurface` returns `transmittedWeight` and omits its own
environment-along-refraction term behind bit 3 of the constant
(`TRANSPARENCY_FRAGMENT`, set only on Transparency-pass pipelines; opaque
overflow pipelines carry bits 0–2 only). The fragment
contributes the reflection and the signed refraction term to one row with a
scalar transmittance. Glass on the raster transport stays an opaque hit for
AO, GI, fog and reflection rays (F15 exclusion (a), owner D4). Dispersion
(owner C3): three pyramid taps with per-channel ior, raster transport only.

The opaque colour pyramid: RGBA16F, level 0 at render resolution, separable
{1, 3, 3, 1}/8 downsampling per level with in-pass dispatch barriers (the Hi-Z
precedent), built by compute from the fogged opaque image.

### Reconstruction (decision 04)

Transparents are composed before the upscale in every mode and write neither
depth nor motion. Native spatial: nothing else. MetalFX temporal (unlit visibility path only: the launcher refuses the
temporal upscaler with any lighting option): the composite raises the reactive
mask to `max(existing, min(1 − ΠT, 0.9))`; additive particles do not raise it
(declared); lit blended surfaces and raster glass are never under MetalFX
temporal.
MetalFX temporal denoised: excluded (above).

### Particles (decision 08)

- `ParticleEmitterComponent` → emitter table with stable slots and
  generations, uploaded per frame through the frame upload ring, with the spawn
  count of the step.
- Pool: 65 536 by default (option up to 1 048 576), two ping-pong state buffers
  of 48-byte particles kept in slot order, one buffer of 16-byte lit records,
  a separate draw-order index list. A particle whose emitter generation no
  longer matches dies at the next update.
- Step, in this order, all kernels with bounded loops: update (integrate, age,
  collide, mark dead) → stable compaction → spawn (append in emitter order,
  clamp to capacity, count drops per emitter) → depth ordering (stable counting
  sort into view-depth slices, back to front, into the draw-order list) →
  lighting.
- Random numbers: a counter-based hash of (emitter seed, birth index,
  channel). Fixed timestep in benchmark mode. Pause is a zero timestep. The
  integrator and emitter sampling live in a shared C++/MSL header restricted to
  `+ − ×`, comparisons, integer operations and the precise square root;
  shapes are rejection sampled, the spread cone uses a CPU-computed
  `sinSpread`.
- `--debug-particles N` reads the pool back every N frames and compares it
  with the CPU re-simulation (count, order, drops for every emitter; state for
  non-colliding emitters), exit 1 on failure;
  `--debug-particles-corrupt order|seed|drop` must each fail;
  `--debug-particles-dump DIR` exports the pool for the image references.
- Raster: one indirect mesh draw on a 2D grid, a mesh threadgroup per 32
  particles, argument buffer ordered at Object|Mesh, camera-facing quads with
  an analytic soft disc, optional soft fade against the opaque depth copy,
  per-particle fog in the mesh stage, blending-array insertion (alpha) or a
  row with transmittance 1 (additive).
- Lighting (owner E5): isotropic, sun irradiance × lite shadow-ray visibility
  / 4π + the mean of six axis DDGI irradiances / π, or the declared
  environment.
- Collision: against the opaque depth copy, normal from the geometric-normal
  guide (or three depth taps when the shadow module is absent), thickness
  window, restitution; none off screen.
- Declared exclusions: no shadows from particles, not in the TLAS, not light
  sources, no local-light DI, no decals on particles, no motion vectors.

### Decals (decision 09)

- `DecalComponent` → per-frame table of 128-byte `GPUDecal` records sorted by
  (sort order, entity id), at most 64 (owner F1); decals beyond 64 and free
  decals under a hierarchy or motion component are rejected and counted.
- Binding: a `GPUDecalFrame` block (decal and mask addresses, counts, tile
  grid, ray-differential basis, mip scale) whose GPU address is appended to
  `FrameConstants` (192 → 200 bytes, flagged); `SurfaceInput` gains the pixel,
  the instance slot and the geometric normal, read only behind `kDecals`.
- "Decal rows" (compute, after "Scene transforms"): rows of attached decals
  take the current instance matrix on the GPU. "Decal tile mask" (compute):
  one 64-bit mask per 16×16 screen tile from the conservative projection of
  each box. Both present only with decals.
- Application: two hook points inside `shadeSurface`, both behind the reserved
  constant `DECALS`: (1) base parameters (colour, roughness, metallic,
  occlusion) after material sampling and the layer block, before the feature
  blocks; (2) the normal step after the tangent-frame and coat-normal block,
  and the emission term before the final colour. They run at the lit-path
  entry points `visibility_resolve` and `visibility_lit_resolve` (and their
  exact-module copies), the guides kernel, the overflow fragments and DI
  receivers with their `_vc` twins (tile and adaptive resolve kernels: decals
  inactive, N3); reads the tile mask at the pixel,
  iterates set bits in ascending order, tests the world position against the
  box, uses analytic UV gradients from the pixel's ray differential and the
  geometric plane, blends colour / roughness / metallic / occlusion linearly
  per enabled channel and normals as accumulated surface gradients, adds
  emission to the colour at the resolve and the overflow fragments (never to
  the guide's DI-integrated emission). With `--tile-resolve` or
  `--adaptive-shading` decals are not applied and the report says why
  (`decals.inactive_reason`); no launch refusal.
- A decal attached to an instance applies only to pixels of that instance slot.
- Declared exclusions: not on blended surfaces, raster-transport surfaces or
  particles; not at secondary RT hits; not in the legacy forward path; DDGI is
  not bent by decal normals; with material binning on, decal class pipelines
  compile on demand (not archived).

### Rays, shadows, light list (decision 10)

A blended instance is non-opaque; transmitted shadow rays accumulate
`ln(1 − alpha)` and continue; every other ray type rejects the hit; the sun
kernel with the full payload is served while blended casters exist; CSM depth
maps exclude blended casters and the transmittance map attenuates by coverage
while it is active; blended emissive meshes leave the light list. Particles
are not in the TLAS. Neither RT payload changes size.

### GPU layouts, constants, options (frozen by ticket 02 and ticket 03)

- `src/renderer/gpu_types.h`: `MATERIAL_FLAG_BLEND` (bit 4),
  `MATERIAL_FLAG_SCENE_THICKNESS` (bit 5); `GPUParticle` (48 B),
  `GPUParticleLit` (16 B), `GPUEmitter` (208 B), `GPUParticleParams` (256 B,
  with the inverse view-projection),
  `GPUDecal` (128 B), `GPUDecalFrame` (80 B), `GPUTransparencyParams` (144 B),
  `GPUOpaquePyramidParams` (32 B), each with a size `static_assert`;
  `FrameConstants` 192 → 200 B; no change to `GPUMaterial` (80 B),
  `GPUDISurface` (96 B), `RtPayload` (128 B), `RtPayloadLite` (16 B, gains its
  missing `static_assert`); `GPUMaterialExt1::pad[0]` holds the dispersion.
- `src/renderer/oit_layout.h` (new, shared C++/MSL): the blending-array struct,
  K, the tile size, `imageblockFits`.
- Function constants (reserved, undefined = 0 = absent): `TRANSPARENCY` = 28
  (bit 0 blended surfaces, bit 1 raster transport, bit 2 route transmissive,
  bit 3 Transparency-pass fragment),
  `DECALS` = 29. Index 30 stays free. `MAX_FUNCTION_CONSTANTS` 8 → 12;
  exceeding it is a hard error.
- Material description version 1 → 2: `alphaMode` (opaque | mask | blend) in
  the base block; thickness source (hint | scene depth) and dispersion in the
  volume block; version-1 files load unchanged.
- Options (defaults approved by the owner): `--transparency on|off` (on),
  `--transmission rt|probes|raster|auto` (auto), `--particles on|off` (on),
  `--particle-capacity N` (65 536), `--particle-sort on|off` (on),
  `--decals on|off` (on), `--oit-debug rows|overflow`, `--debug-oit-order`,
  `--export-fog DIR`, the debug checks above. On the legacy forward path the
  report states that transparency is inactive and why.
- Report schema 12 → 13: objects `transparency`, `particles`, `decals`,
  `memory.categories` (ticket 03 lists the fields).
- Support table: one entry per declared approximation and exclusion of this
  spec.

### Pipelines and archive

New pipelines are requested only through `PipelineCache`; the archive grows by
targeted updates harvested from the F16 fixtures; every ticket that adds a
pipeline lists its descriptors and runs `archive_check` and `hitch_check`.
Budget (owner H3): at most +8 % descriptors (2663 → 2876) and the last CI
slice offset below 3.8 GB.

### Graph passes and barriers

| pass | type | reads (stage) | writes | present when |
|---|---|---|---|---|
| Decal rows | compute | decal table, instances (Dispatch) | decal rows | an attached decal |
| Decal tile mask | compute | decal rows (Dispatch) | tile masks | a decal |
| Opaque depth copy | compute | scene depth after the overflow fallback (Dispatch) | R32F depth copy | a consumer (raster transport, liquid, soft or colliding emitter) |
| Opaque colour pyramid | compute | incoming HDR (Dispatch) | pyramid mips | raster transport in the scene |
| Particle update / compaction / spawn / order / lighting | compute | emitter table, depth copy, normal guide, DDGI atlas, TLAS (Dispatch) | pool, draw-order list, lit records, draw arguments, counters | an emitter |
| Meshlet candidates (existing, extended) | compute | visible instance list, instances, materials (Dispatch) | opaque and transparent candidate lists, ranges, draw arguments, joint overflow gate, transparent triangle count | always (the transparent part only behind `TRANSPARENCY`) |
| Transparency | raster, standalone, tile 32×16 | pyramid, depth copy, fog buffers, DDGI atlas, light list, TLAS and intersection table (Fragment); sorted transparent list, final Hi-Z, pool, draw-order list, draw arguments (Object, Mesh) | transparent accumulation (colour), overflow counter | blended or raster-transport material or emitter |
| Transparency composite | compute | incoming HDR, transparent accumulation (Dispatch) | next HDR version, reactive mask (when the mode needs it) | same as Transparency |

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
- With `--transparency off` every existing image is 0 px, including the four
  corpus models with blended materials.
- New baselines decided by the owner (G1, 2026-11-19): ClearCoatTest,
  DiffuseTransmissionTest, IridescenceDielectricSpheres and
  IridescenceMetallicSpheres with transparency on.
- Images changed by the inherited-defect fixes accepted under owner J2
  (2026-11-19), each listed with its fixture: TransmissionTest RT-off CSM
  shadow (44a, D01), lit indexed-overflow captures with an environment (44c,
  D07).
- Within F16: the identities of decision 12 (OIT-2, DEC-1, DEC-3, DEC-8,
  DEC-9, PAR-1, PR-1, SHD-3), each stated within one resolve module.

## Budgets

Frozen by the owner on 2026-11-19 (decision 13): Sponza D2 band (5-replica
paired rotation, median of the per-replica GPU p95 deltas <= 0.10 ms against
main 06750122, absolute <= 16.67 ms, quiet gate), per-feature budgets on named
fixtures in ms and MiB, archive growth, no growth of `GPUMaterial`,
`GPUDISurface` and the RT payloads.

## Declared approximations (support table)

1. Blending array: exact up to K fragments per pixel; beyond K the merge is
   weakly order dependent; overflow pixels are counted.
2. Transparent lighting: the reduced light set of decision 06; single
   unfiltered shadow ray; lite rays see glass as opaque.
3. No aerial perspective on transparent fragments; no transparents inside or
   above the cloud layer; MetalFX temporal denoised: transparents with reactive
   1, raster transport refused.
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
10. Partial render with an explicit imageblock: no loss observed, flush not
    reproducible; transparent geometry capped at 4 M triangles per pass.
11. Particle lighting isotropic (no normal); decal normals do not bend DDGI.

## Out of Scope

- F16.5 (simulated volumetric smoke and fire) unless promoted.
- Moment-based OIT (OPT-7.6), fully on-tile OIT and decals (OPT-7.9): unselected
  candidates of the OPT catalogue.
- MetalFX temporal denoised with transparents (owner B3); capsule collision;
  angle-faded decals; authoring file formats for emitters and decals.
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
