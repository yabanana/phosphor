# F16 — grilling (self-answered)

Base `origin/main` 06750122. Each entry: question, recommended answer, evidence
(`file:line` verified on 2026-11-18, or a research note in `research/`).
**Owner** marks a choice that belongs to the owner and goes into the decision
batch (`decisions/00-owner-batch.md`). "Spike" marks an answer fixed by a
measured prototype (`bench/f16_spike`, record in `docs/opt-log.md`).

## A. Where transparency lives in the frame

**Q1. Which render path does F16 target?**
The lit visibility path (`--render-path visibility --post`), which is the
product path and the Sponza D2 configuration. With no flags the app runs the
indexed forward path that writes the drawable directly (no HDR, no post):
blended materials stay opaque there and the loader warning becomes "blended
materials need the visibility path". Evidence: `src/core/launch_options.h:370`,
`:519`, `:528`; `src/app/engine.cpp:2451-2480`; D2 command in
`research/f15-d2-scripts/f15_d2_rotation.sh`. **Owner**: confirm that the legacy
forward path keeps rendering BLEND opaque (declared), instead of a second
transparency implementation there.

**Q2. Is there a render encoder that holds the final pre-upscale HDR colour?**
No. After "Material resolve" every pass that writes the HDR colour is compute
(reflection composite, sky, clouds, fog); the only raster pass with the HDR
colour as an attachment is the early "Visibility overflow fallback". F16 adds a
new raster pass ("Transparency") after the fog composite: it cannot fuse with
anything, so its tile size affects no other pass. Evidence:
`src/platform/metal/visibility_renderer.cpp:615-620`,
`src/platform/metal/reflection_passes.cpp:477`,
`src/platform/metal/atmosphere_passes.cpp:374,403,424`; code map 2, fact a.

**Q3. What does the transparent pass bind, given that the HDR chain changes
allocation size?**
Depth "Depth" (D32F) is allocated at backing size; "F13 composed linear HDR" at
backing size; the atmosphere / cloud / fog outputs at render size. A render pass
has one size, so the pass creates its own colour target at the depth's size,
restricted to the active region by viewport and scissor; an initial step copies
the incoming HDR (texture read) into it and clears the imageblock; the result is
the next HDR version read by post. No attachment Load of a mismatched texture.
Evidence: `src/platform/metal/mesh_renderer.cpp:486`, `src/app/engine.cpp:1608-1609`,
`src/platform/metal/atmosphere_passes.cpp:374,403,424`,
`src/rendergraph/tbdr_passes.cpp:118`; code map 2, fact c.

**Q4. Composition order?**
opaque + alpha-test (visibility buffer, compute lighting) → reflection composite
→ sky and aerial perspective → clouds → froxel fog over opaque → (opaque colour
pyramid, only with raster refraction) → Transparency (blended surfaces, raster
glass, particles; each fragment applies the fog of its own distance) → upscale
→ post. The owner's nominal order "transparents → fog and atmosphere" is kept in
meaning, not as a full-screen pass: a full-screen fog after the transparents
would use the opaque depth and over-fog every transparent layer. For a layer of
opacity `a` at distance `d_t` over a fogged background, `(1-a)·bg_fogged +
a·(C·T(0,d_t) + I(0,d_t))` is exact, so the fog is applied once to the opaque
image and once per transparent fragment for the fragment's own radiance: no
double count. Evidence: `shaders/fog.metal:139-165` (prefix lookup at a view
depth, `fog_apply` at the opaque depth), `src/platform/metal/atmosphere_passes.cpp:375-376`.

**Q5. Can a fragment function read the froxel fog?**
The data is two device buffers (`GPUFogCell`, `GPUFogIntegrated`), the lookup
`fogPrefix` is file-static in `fog.metal` and bound only to fog kernels. F16
moves the lookup to a shared header and binds the buffers to the fragment stage
(consumer side of a queue barrier at Fragment is legal). Cost and equality with
the compute result: **Spike F16-S5**. Evidence: `shaders/fog.metal:139`,
`src/platform/metal/atmosphere_passes.cpp:410-413,426-431`,
`src/rendergraph/barrier_plan.cpp:65-75`.

**Q6. Aerial perspective and clouds on transparents?**
Aerial perspective is applied by `atmosphere_apply` only where opaque depth
exists; transparent fragments get the froxel fog only (range 0.1–500 m) and no
aerial perspective: declared approximation, bounded by a fixture with a
transparent pane at 400 m. Clouds are the far medium behind every surface: a
transparent in front composes over them correctly; a camera inside or above the
cloud layer with transparents is excluded (declared). Evidence:
`shaders/atmosphere.metal:44-67`, `src/renderer/fog_settings.h:7-8`.
**Owner**: accept "no aerial perspective on transparents" as a declared
approximation.

## B. On-tile OIT (F16.1)

**Q7. Which technique?**
Multi-layer alpha blending (R57) in an explicit imageblock: K sorted layers per
pixel, insertion by depth in the fragment function, merge of the two farthest
layers on overflow, resolve over the opaque colour. Moment-based OIT (R58) needs
two geometry passes over the transparents and float moments; weighted blended
OIT is the measured fallback. Layer count, layer format and tile size: **Spike
F16-S1/S2/S3**, decision `decisions/01`. Evidence: `research/oit-algorithms.md`,
`docs/ROADMAP.md:802` (OPT-7.6 keeps "moments for particles" as an unselected
candidate). **Owner**: technique and fallback.

**Q8. How much tile memory is there?**
Measured (B-15, tile kernel, one RGBA8 attachment): 24 B/pixel explicit at 32×32
tiles, 56 B/pixel at 32×16 and 16×16; other tile sizes are refused. The feature
tables document 32 KB of explicit allocation and 64 B per sample; explicit and
implicit (attachment) storage are separate by default. With the real attachments
and fragment functions: **Spike F16-S1**. Evidence:
`bench/results/m5max-macos27.2.json:33008,34887,36766`,
`research/apple-tile-memory.md` sections 2.5, 3.1, 3.2.

**Q9. How is a capacity violation detected?**
Above the limit the pipeline is created and the pass ends without error, but the
tile kernel does not run; only the validation layer reports it. Nothing in
`src/` sets `imageblockSampleLength` today. F16 adds a portable predicate
(tile size, explicit bytes, attachments) checked when the pipeline is requested
and when the pass descriptor is built, a `static_assert` on the layer struct
size, and the executor sets `imageblockSampleLength` from the pipeline. A
request that fails the predicate is a hard error, never a silent skip. Evidence:
`bench/soc/b15_imageblock.cpp:140-150,214`,
`src/platform/metal/metal_graph_executor.cpp:403-406`; code map 2, fact e.

**Q10. What ordering does the GPU guarantee, and what does the engine
guarantee?**
MSL: members of an explicit imageblock used in a fragment function must carry
`raster_order_group`; overlapping fragments of different primitives run in
submission order. The engine already depends on this for the lobe guide, with a
fixture that fails 20/20 without the group under skewed fragment cost. With
K layers not exceeded MLAB is order independent; beyond K the merge depends on
arrival order, so the engine fixes the submission order: blended surfaces in
scene-store slot order per cull class, then particles in pool order (stable
compaction). The same scene and seed give the same image. Verification on the
device: **Spike F16-S2** (b, c). Evidence: `research/apple-tile-memory.md`
section 2.9, `shaders/forward_surface.inc:257-267`,
`.scratch/f15/issues/06-lobe-guide-producers.md` status line.

**Q11. What happens on a partial render?**
Apple does not document the fate of explicit imageblock contents when the
parameter buffer flushes mid-pass. The knee measured by B-12 is ~23.7 M
triangles with 16 float4 varyings. **Spike F16-S4** decides: if the contents
survive, nothing to do; if not, the pass is bounded (transparent triangle budget
below the knee, counted, with a declared fallback) — decision `decisions/03`.
Evidence: `bench/results/m5max-macos27.2.json:25128`,
`research/apple-tile-memory.md` section 4.

**Q12. Do transparent surfaces follow the two-phase culling?**
The F7 note says translucent rendering "follows both phases". Transparents are
drawn after every opaque depth is known, so one test against the current
frame's final Hi-Z is exact and conservative; the object stage gets a third
material pass (blend) over candidate list A with the phase-B occlusion test and
no history. Evidence: `docs/RENDERING_F7_F8.md:52`, `shaders/meshlet.metal:340-372`
(`materialPass`), `src/platform/metal/mesh_renderer.cpp:529-564`.

**Q13. What about the indexed overflow fallback?**
When meshlet candidates overflow, the F5 ICB draws every instance through the
overflow fragments. Blended instances must be skipped there (vertex stage
rejects them by material class) and drawn by an indexed variant inside the
Transparency pass; the forced-overflow capture must equal the meshlet path
(F13.1 precedent). Evidence: `shaders/meshlet.metal:133-167`,
`src/platform/metal/visibility_renderer.cpp:615-627`.

## C. Lighting of transparent fragments

**Q14. Who lights a transparent surface?**
The F13 lighting stack is compute on single-layer guides (one `GPUDISurface` per
pixel) and cannot shade several layers. Transparent fragments call the shared
`shadeSurface` in the fragment stage with: analytic lights (the `lights[]`
loop), a sun visibility term, the DDGI irradiance at the fragment (when GI is
on) or the declared environment, the resolve-owned ambient specular. No ReSTIR,
no RT reflections, no emissive-triangle lights, no denoiser. Evidence:
`shaders/material_shading.h:713-720,1021`, `src/renderer/gpu_types.h:1011-1023`.
**Owner**: accept this reduced light set as the declared model for blended
surfaces and raster glass.

**Q15. Where does the sun visibility of a transparent fragment come from?**
In the D2 configuration the sun is ray traced (`--shadows rt`): no CSM cascade
exists. Options: (a) one shadow ray per fragment in the fragment function
(16-byte payload, glass and blended casters as the lite rays see them);
(b) CSM lookup, only when CSM is the active shadow mode; (c) unshadowed.
Feasibility and cost of (a): **Spike F16-S5**, decision `decisions/06`.
Evidence: `research/f15-d2-scripts/f15_d2_rotation.sh` (D2 flags),
`src/platform/metal/shadow_passes.cpp:628`, `shaders/rt_common.h:54-62`.

**Q16. Can `giIrradiance` be called from a graphics stage?**
`reflection_probes.metal` already reaches `gi_common.h` from vertex / fragment
capture entry points, so the header compiles in a graphics translation unit;
calling `giIrradiance` there with the atlas bound to the fragment stage is
unverified: **Spike F16-S5**. The DDGI atlas exists in every GI mode other than
off. Evidence: `shaders/gi_common.h:51-79`,
`src/platform/metal/gi_passes.cpp:128-135` (trace, classify, atlases
unconditional), code map 3 ("Corrected" item).

**Q17. Roadmap F16.3 says "luce dalla radiance cache". Which data is that?**
The F12 radiance cache is a 16 384-entry hash of outgoing surface radiance,
updated only outside DDGI mode; it is not a field a particle can query. The
world-point lookup is the DDGI irradiance atlas. Particles are lit from it (and
from the declared environment when GI is off). Evidence:
`shaders/gi_cache_common.h:33-47`, `src/platform/metal/gi_passes.cpp:80,135`.
**Owner**: confirm this reading.

## D. Glass and liquids (F16.2)

**Q18. Does F16 add a second glass model?**
No. One material description (`TransmissionBlock`, `VolumeBlock`, ior in
`SpecularBlock`), one BSDF module, two transports: the F15 ray-traced transport
for surfaces of the visibility buffer, and a raster transport that samples an
opaque colour pyramid. The raster transport evaluates the same Fresnel, tint
rule and Beer–Lambert term and replaces only "where the transmitted radiance
comes from". Evidence: `src/renderer/material_description.h:147-159`,
`src/renderer/transmission_math.h:54,87`, ADR-0004.

**Q19. Which path serves which material?**
- OPAQUE / MASK without transmission: unchanged.
- Transmission, `--rt on`: F15 transport (unchanged, default).
- Transmission, `--rt off`: today probes or environment
  (`shaders/reflection_common.h:225-242`); with `--transmission raster` the
  surface leaves the visibility buffer and is drawn in the Transparency pass
  with pyramid refraction.
- `alphaMode BLEND`: Transparency pass, alpha as coverage (the glTF rule); when
  it also has transmission, the existing part refracts through the pyramid.
Evidence: `research/refraction-temporal-particles-decals.md` section A.1
("alpha-as-coverage"). **Owner**: default of `--transmission` (keep F15
behaviour by default and offer raster as an option, or flip `--rt off` to
raster with new baselines).

**Q20. Which raster refraction model?**
The model of the Khronos sample renderer, stated as a declared approximation:
one refraction at entry, exit point = position + refracted direction × thickness
hint × model scale, sample of the opaque pyramid at its projection, level of
detail from roughness and ior, `c^(x/d)` absorption over the hint, no second
interface, other transparents not visible in the refraction. Additions that the
reference models too: a foreground test (a sampled texel nearer than the surface
falls back to the unrefracted sample) and an off-screen fallback to the F15
declared environment. Evidence:
`research/refraction-temporal-particles-decals.md` sections A.2, C.4.

**Q21. Liquids?**
A liquid is an open surface with transmission + volume whose thickness is not a
hint but the scene behind it: thickness = distance from the surface to the
opaque depth along the refracted direction. glTF has no field for it; it is a
description-level option (`VolumeBlock` thickness source = hint | scene depth).
The shallow-water case left out of F15 becomes its fixture. **Owner**: accept a
Phosphor-only description field.

**Q22. Dispersion?**
`KHR_materials_dispersion` is ratified; the raster method is three pyramid taps
with per-channel ior. Not parsed today; tests assert that a required dispersion
refuses the asset. **Owner**: in (raster route only, declared for the RT route)
or out. Evidence: `src/scene/gltf_material_extensions.cpp:32-35`,
`tests/test_gltf_loader.cpp:534-546`, research section A.1.

**Q23. The F15 carries: rough-glass history and virtual-image reprojection?**
They belong to the RT transport and its denoiser. Smooth glass passes F13.6
since the endpoint-matched history; rough glass <= 0.3 is out of the gate by
owner decision. Raster refraction has no stochastic sample, so F16 does not need
them. **Owner**: keep them out of F16 (recommended) or add the sub-pixel history
as a timeboxed ticket. Evidence: `docs/F15_HANDOFF.md:34,94,233,300`.

## E. Temporal and upscaling

**Q24. Transparents before or after the upscale?**
Before, at render resolution, in the jittered image: there is no depth at
output resolution, and Apple's documented model is transparents inside the
input colour, optionally flagged in the reactive mask. With lighting on, the
MetalFX temporal scaler cannot run at all (Float32 HDR); the lit path
reconstructs with the native spatial filter (D2) or the MetalFX temporal
denoised scaler. Evidence: `src/platform/metal/post_processor.cpp:83-84,299-302`,
`src/core/launch_options.cpp:1360`,
`research/refraction-temporal-particles-decals.md` section B.4.

**Q25. What do the three reconstruction modes need?**
- native spatial (D2): nothing; transparents are deterministic, no history.
- MetalFX temporal (unlit visibility path only): reactive mask from the
  transparent opacity.
- MetalFX temporal denoised: the scaler has a `transparencyOverlayTexture`
  ("upscaled and not denoised"), today disabled; premultiplication and
  resolution are undocumented.
Evidence: `src/platform/metal/metalfx_denoise.cpp:193,567`, research section
B.2. **Owner**: scope of the MetalFX denoised mode in F16 (overlay route as a
timeboxed ticket with a declared fallback, or excluded).

**Q26. Which temporal risks remain in the D2 path?**
(1) A decal that moves or appears changes the albedo under lighting histories:
the gate is the F13.6 recovery bound (4 frames) on a decal clip. (2) Raster
refraction resamples the denoised opaque image: stable by construction, checked
by a clip. (3) Particles: no history. These are probed early (ticket in the
first third of the graph). Evidence: `tools/f13_f14_check.py:28-29`,
`shaders/denoise.metal:120-149`.

## F. Particles (F16.3)

**Q27. How do emitters reach the GPU?**
SceneStore syncs only Transform, MeshInstance, Material, Hierarchy and Motion;
lights are re-extracted and uploaded every frame through the frame upload ring.
Emitters follow the light pattern (a small per-frame table), not a new
delta-synced region. Evidence: `src/renderer/scene_store.cpp:116-120`,
`src/renderer/scene_extract.cpp:40-76`,
`src/platform/metal/scene_renderer.cpp:205,236-240`.

**Q28. Deterministic simulation?**
Fixed pool, ping-pong state buffers, stable compaction by prefix sum (alive
particles keep their order, spawns append in emitter order), counter-based
random numbers keyed by emitter seed and birth index, fixed timestep in
benchmark mode. Pause = zero timestep = identical state. A full pool drops
spawns and counts them per emitter; the count is in the report and a debug
readback check fails on a hidden overflow. **Owner**: bit-reproducible
(recommended) or statistical; pool size.

**Q29. Rendering?**
Mesh shaders emitting camera-facing quads from the compacted pool, a 2D mesh
grid, indirect arguments ordered at Object|Mesh, fragments inserted into the
MLAB imageblock. Dense overlap exceeds K layers: the error against a sorted
reference is measured (**Spike F16-S2**, case "dense"). **Owner**: per-emitter
depth ordering (off by default; a counting sort into depth slices as the
measured fallback). Evidence: `CLAUDE.md` (mesh grid and barrier rules).

**Q30. Lighting, shadows, collision?**
Lighting per particle in the simulation kernels (compute): DDGI irradiance at
the particle, sun visibility by one shadow ray (existing lite payload), stored
as the particle's lit colour. Particles cast no shadow, are not in the TLAS and
are not light sources (declared). Collision against the current opaque depth
with the geometric normal guide; off-screen particles do not collide (declared).
**Owner**: soft particles, DI on particles, shadows on particles.

## G. Decals (F16.4)

**Q31. Where is a decal applied so that every consumer sees it?**
Inside `shadeSurface`, after the material is sampled and before the BSDF: the
three lit-path sites (resolve, guides kernel, indexed-overflow fragments) all
call it, so DI, GI, reflections, the denoisers, the lobe guide and the MetalFX
guides receive the modified albedo, normal, roughness and metallic. Evidence:
`shaders/visibility_resolve.metal:183,507`, `shaders/forward_surface.inc:147,186,217`,
code map 2 fact g.

**Q32. Derivatives?**
Decal texture gradients are analytic at all three sites: the screen-space
derivative of the world position comes from the pixel's ray differential and
the geometric plane, never from raster derivatives (OPT-2.0 divergence) and
never from 2×2 quads (border artefact). Evidence:
`src/renderer/visibility_math.h:37-71`, `shaders/visibility_resolve.metal:169-171`.

**Q33. Culling and limits?**
A per-frame table sorted by an explicit order, a screen-tile bit mask built in
compute from the projected boxes, a bounded loop over set bits in the shader.
**Owner**: maximum decal count (recommended 64, one 64-bit mask per tile),
channels, decals on dynamic objects (attached to an instance, recommended in),
decals at secondary RT hits (recommended out, declared).

**Q34. Pipeline classes?**
A reserved function constant `DECALS` (undefined = 0 = no decal code) keeps the
descriptors of scenes without decals byte-identical; scenes with decals request
the specialised resolve, guides and overflow pipelines (targeted archive
update). Evidence: `shaders/variants.def:22-26`, ADR-0003.

## H. Ray tracing, shadows, GI

**Q35. What are blended surfaces, particles and decals to the rays?**
Recommended: a blended instance is non-opaque; transmitted shadow rays
accumulate its coverage `ln(1 - alpha)` and continue (reuse of the F15
transmittance path), every other ray type ignores it (invisible in reflections,
GI, AO, fog); CSM: excluded from the depth maps, attenuating through the
transmittance map when it is active. Particles: not in the TLAS. Decals: not at
secondary hits. Blended emissive meshes: not in the light list. Evidence:
`shaders/rt_scene.metal:69-76`, `shaders/rt_intersections.metal:130-163`,
`src/renderer/shadow_math.h:77-80`, `src/renderer/local_light_scene.cpp:13-35`.
**Owner**: inside / excluded per system.

## I. Contracts, cost, method

**Q36. How is "zero cost without F16 features" guaranteed?**
Every F16 pass is added only while the scene has the feature (blend count,
raster-transmission count, live emitters, decals), with a module version in the
graph key; shader code is behind reserved function constants whose undefined
value means "absent"; Sponza D2 and the F13/F14 corpus must be 0 px and inside
the D2 band. Evidence: `src/app/engine.h:293-316`,
`src/platform/metal/shadow_passes.cpp:281-287` (pattern), `shaders/variants.def:22-26`.

**Q37. Is there room for new function constants?**
Indices 3–20 and 28–30 are free, but a pipeline carries at most 8 constants and
forward pipelines already reach 8; a ninth is dropped silently in release
builds. F16 raises the limit and turns the overflow into a hard error first.
Evidence: `src/pipeline/pipeline_desc.h:38`, `src/pipeline/pipeline_desc.cpp:12-17`.

**Q38. Is there room in the GPU structs?**
`GPUMaterial` (80 B) has no padding; flag bits 4–7 and 17–31 are free: blend
mode is a flag bit. `GPUDISurface` has no free word: decals change its existing
fields, they do not add any. Payloads: `RtPayload` is pinned at 128 bytes (132
and 136 crash the compiler); F16 does not touch either payload. Evidence:
`src/renderer/gpu_types.h:60-75,107-124,1011-1023`, `shaders/rt_common.h:41-47`.

**Q39. Archive growth?**
2663 descriptors, 495.9 MB per architecture; the CI archive of 8 slices is
3.98 GB with the last slice at 3.48 GB against the 4 GiB fat limit. F16
pipelines are added by targeted updates and the plan fixes a budget; the first
ticket measures the baseline. **Owner**: accepted growth, and what to do at the
limit (fewer slices, split archives). Evidence: `docs/F15_HANDOFF.md:190`,
commit 06750122.

**Q40. Which references?**
- OIT: sorted compositing on the CPU of the same fragments (exact in double).
- Raster refraction and liquids: an independent implementation of the declared
  model on the engine's opaque capture (tight gate), plus the F15 RT transport
  and Mitsuba 3.9.1 on thin-walled smooth glass, where the model is exact.
- Particles: closed-form trajectories and a CPU re-simulation of the pool.
- Decals: analytic projection onto planes with procedural content.
Thresholds are frozen in the spec before any measurement, with an absolute
floor and a ROI, and can only tighten. **Owner**: thresholds and budgets
proposed from the spikes.

**Q41. External downloads?**
None needed: particle sprites, decal textures and fixtures are procedural. The
approved Khronos corpus (8f49239) has two models with BLEND materials
(ClearCoatTest, DiffuseTransmissionTest). **Owner**: whether to request more
Khronos models (AlphaBlendModeTest, TransmissionTest scenes are in the approved
set or not: listed in the batch with file, size, licence).

**Q42. Track Studio?**
Out (ADR-0001), unless the owner decides otherwise.
