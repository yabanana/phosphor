# Findings reported by the ticket writers (input of refinement round 1)

Each ticket writer read the code its tickets touch and reported where the spec
or a decision contradicts it. Findings are kept verbatim in substance, with the
planner's disposition; they are fixed in round 1 together with the adversarial
review.

## Particles (tickets 30–35)

| id | sev | finding | evidence | disposition |
|---|---|---|---|---|
| P-F2 | blocker | PAR-3 as worded ("analytic bounce ... position at fixed step counts", <= 1 % of the fall height) fails by construction against a continuous-time solution: semi-implicit Euler at dt = 1/60 is off by g·t·dt/2 (1.9 % of a 3.975 m fall at first impact) | `decisions/12:102`, `decisions/08:53`, `src/app/engine.cpp:627` | clarify decision 12 before any measurement: the reference is the declared scheme on the analytic plane (discrete); the continuous difference is published |
| P-F3 | blocker | "DDGI irradiance at its position" is undefined for a particle: `giIrradiance` needs a normal and returns 0 for a zero one; the only volume precedent is `fogGi` (six axis lookups) | `shaders/gi_common.h:51-53`, `shaders/fog.metal:31-40`, `src/renderer/fog_gi.h:7-17` | decision 08 declares an isotropic model (sun·V/(4π) + mean of six axis irradiances/π); owner item |
| P-F1 | major | "final Hi-Z level 0" is not the opaque depth: it is a 2×2 farthest reduction at a power-of-two half resolution, exists only with two-phase culling and is stale in an overflow frame; the Transparency row declares no fragment-stage depth source | `shaders/hiz.metal:5-7,36-50`, `src/platform/metal/hiz_builder.h:22-24`, `src/platform/metal/mesh_renderer.cpp:528,564-575` | spec: consumers read an "opaque depth copy" (R32F, compute copy of the scene depth, present only when a consumer needs it); new ticket owns it; the transparent candidates are culled against the scene depth through the same copy or not at all (see round 1) |
| P-F4 | major | missing dependencies: 31 needs 03 and 04; 35 needs 17 | `issues/00-index.md` | index corrected |
| P-F5 | major | the geometric-normal guide exists only when the shadow module exists (a lighting, atmosphere or fog option) | `src/platform/metal/shadow_passes.cpp:588`, `src/app/engine.cpp:363-364` | ticket 34 keeps its depth-tap normal fallback; spec says so |
| P-F6 | major | "contraction off" is not enough for 0 ULP: shaders build in fast-math; the existing shared header also disables reassociation, avoids division and documents non-equality at decision boundaries | `cmake/App.cmake:91-92,105`, `src/renderer/cull_math.h:35-42,51` | spec: the particle integrator is restricted to + − ×, comparisons, integer ops and precise sqrt; emitter shapes sampled without trigonometry on the GPU |
| P-F11 | major | PAR-4 has no ROI on small particles (1-pixel band + 90 % rule) | `decisions/12:103` | PAR-4 fixtures use large radii; the budget fixture is gated by the drawn count only (stated in decision 12) |
| P-F7 | minor | "capacity share" is undefined | `decisions/08:44` | removed |
| P-F8 | minor | no per-step parameter block; `GPUEmitter` lacks a spawn prefix and sin(spread) | spec, ticket 02 | ticket 02 freezes `GPUParticleParams` and the two words |
| P-F9 | minor | lights are rebuilt from the dense ECS array whose order changes on removal: emitters need persistent slots and generations | `src/scene/ecs.h:108-139`, `src/renderer/scene_extract.cpp:40-76` | spec and decision 08 corrected (emitter table with stable slots) |
| P-F10 | minor | "particles in pool order (back to front)" contradicts sorting the alive list: a permuted pool would make PAR-1 camera dependent | `spec.md`, `decisions/08:58` | the pool keeps slot order; depth ordering writes a separate draw-order index list |
| P-F12 | minor | an additive particle must contribute `a·C·T` without the in-scatter term | `decisions/05:27` | decision 05 states the additive case |
| P-F13 | minor | no option exports the read-back pool | spec, ticket 03 | `--debug-particles-dump DIR` added to ticket 03 |
| P-F14 | minor | the readback check cannot compare colliding emitters (the CPU has no depth) | spec | spec: state compare for non-colliding emitters; count, order and drops for all |
| P-F15 | minor | wrong citation `scene_renderer.cpp:205` (light upload is `:236-240`) | decision 08 | corrected |
| P-F16 | minor | the opaque depth copy (7.9 MiB at 1080p) has no budget | decision 13 | budget row added |

Writer's proposals: split 31 (kernels / readback check) and 35 (lighting /
fog + soft); PAR-6 / PAR-7 ids for fog and soft fade on particles or an
extension of PAR-4; a depth-tie band for PAR-4; sun visibility of particles
without RT; the scenario names to be frozen by ticket 04.

## Decals (tickets 36–42; ticket 38 split into 38a / 38b / 38c)

| id | sev | finding | evidence | disposition |
|---|---|---|---|---|
| D-B1 | blocker | DEC-1 ("decal = material, 0 px, every lighting mode") fails by construction wherever secondary hits are shaded (DDGI, RT reflections, probes): decision 10 excludes decals from secondary hits, so the decorated grey object and the red-material object differ in every bounce | `decisions/09`, `decisions/10`, `shaders/reflections.metal:102-136` | decision 12 clarified before measurement: DEC-1 is a 0 px HDR gate in the modes without secondary-hit shading (unlit, legacy, ReSTIR DI, clustered DI); in the other modes it is a guide and `direct`-signal identity, the HDR difference is published as the declared exclusion |
| D-B2 | blocker | the hook has no inputs and no binding in the frozen contracts: `shadeSurface` gets frame constants, materials, lights, textures; `SurfaceInput` has no pixel, instance slot or geometric normal; the resolve argument table is full (18 buffers) | `shaders/material_shading.h:36-52,713-720`, `src/platform/metal/visibility_renderer.cpp:91`, `src/renderer/gpu_types.h:487-515` | ticket 02 freezes a `GPUDecalFrame` block and its GPU address in `FrameConstants` (192 → 200 B: struct growth flagged, no per-pixel cost) and the new `SurfaceInput` fields |
| D-M1 | major | identities hold only inside the same pipelines: two specialisations of one source are not bit-equal in fast math; the exact module covers only the two resolve kernels | `shaders/materials/exact_math_begin.h:4-11`, `src/pipeline/forward_variants.cpp:86-89` | DEC-1 and DEC-3 references keep a decal parked out of view, so both sides run `DECALS` pipelines; "no decal code without decals" is proven separately by descriptor identity |
| D-M2 | major | no capture exposes the guides (albedo, shading normal) | `src/core/launch_options.cpp:737-749` | ticket 38a adds the capture signals |
| D-M3 | major | "emission added in the resolve only" is wrong twice: the overflow fragments must add it too (F13.1 precedent), and it must not enter `ShadingResult::emission` / the guide's packed emission (that value is "emission integrated by DI", subtracted from the SSR source) | `shaders/forward_surface.inc:152,195,224`, `shaders/visibility_resolve.metal:516`, `shaders/reflection_composite.metal:112` | spec and decision 09 corrected |
| D-M4 | major | attached decals need a GPU step: world matrices of hierarchy children and of roots with motion exist only on the GPU | `src/scene/components.h:24-43`, `src/platform/metal/scene_renderer.cpp:407` | spec pass table gains "Decal rows" (compute) for attached decals |
| D-M5 | major | the negative control of DEC-5 (raster derivatives, 2×2 blocks) cannot exist literally: the resolve and guides are compute, the overflow fragments have per-triangle derivatives | decision 12 | control = emulated quad differences in the resolve (debug variant), ROI_edge defined from the position capture |
| D-M6 | major | DEC-6 cites "max abs <= 2e-3 (the F15 overflow check bound)" but the F15 scripts bound the mean and compare directions by angle | `tools/f15_transport_overflow_check.sh:7`, `tools/f15_lobe_guide_overflow_check.sh:34-36` | decision 12 corrected before measurement: max abs <= 2e-3 with a 1-pixel footprint band on constant decals; mean <= 2e-3 (the F15 rule) on textured ones; normals by angle |
| D-M7 | major | DEC-3 does not name the signal: outside the footprint the HDR legitimately changes with ReSTIR spatial reuse, the denoiser and SSR | decision 12 | DEC-3 = guides in every mode, HDR in legacy only |
| D-M8 | major | index dependencies incomplete (38 needs 02, 03, 04, 38a; 37 needs 03) | `issues/00-index.md` | index corrected |
| D-M9 | major | temporal fallback: `materialRevision` in the guide is a global epoch, the overflow pack has no free channel, `GPUDecal` has no free word for a counter; the "decal after the guides" control may not discriminate (a stationary bias, not history lag) | `shaders/visibility_resolve.metal:515`, `shaders/lighting_guides.metal:95`, `src/platform/metal/direct_lighting_passes.cpp:67-70`, `tools/temporal_light_metrics.py:150-153` | decision 04 fallback = per-pixel hash of the applied decal rows; control = a stale decal (previous frame's row) |
| D-m1 | minor | the hook's code path is shared, but the entry points are many (four resolve kernels, two with an exact copy; the guides kernel; five overflow fragments each with a `_vc` twin); adaptive shading reuses a 2×2 result; the plain forward shader also calls `shadeSurface` | `shaders/visibility_resolve.metal:221,250,289,376,432`, `shaders/forward_surface.inc:128,165,226,257,269`, `shaders/forward_plain.inc:63-68` | spec: decals are refused with `--tile-resolve` and `--adaptive-shading`; the plain forward shader never defines `DECALS` |
| D-m2 | minor | gradient inputs differ per site; the fragments derive the geometric normal from `cross(dfdx, dfdy)`; `mipBias` is not visible to the hook | `shaders/visibility_resolve.metal:147-152,169,182`, `shaders/forward_surface.inc:16,53,89,138` | `GPUDecalFrame` carries the mip scale; spec wording: "no raster derivative of decal coordinates" |
| D-m3 | minor | class-bin pipelines with `DECALS` cannot be archived by the class tool; binning is off by default | `tools/material_class_archive.py:9-17`, `src/core/launch_options.h:519` | declared: with material binning on, decal pipelines compile on demand |
| D-m4 | minor | occlusion cannot be matched by a material exactly (`mix(1, texel, strength)`) | `shaders/material_shading.h:759` | DEC-1 runs with occlusion 1; the channel is checked through the guide capture |
| D-m5 | minor | missing options `--debug-decals N`, `--debug-decals-corrupt KIND` and report fields | spec, ticket 03 | ticket 03 amended |
| D-m6 | minor | the material normal is built inside `if (dot(T,T) > 1e-8)`: the decal step must come after the block | `shaders/material_shading.h:947,993` | ticket 40 |
| D-m7 | minor | free decals under a hierarchy or motion component have no world matrix on the CPU | `src/scene/components.h` | rejected and counted (ticket 36), or attached |
| D-m8 | minor | the receiver lambda always builds the lobe-guide fragment; a featureless scene with decals needs `forward_di_receiver_fs` + `DECALS` | `src/platform/metal/direct_lighting_passes.cpp:129`, `shaders/forward_surface.inc:261` | ticket 38c |
| D-m9 | minor | no reactive rule for a moving decal in the MetalFX temporal (unlit) path | `shaders/visibility_resolve.metal:212-217` | declared limit |
| D-m10 | minor | DDGI irradiance is read at the geometric normal: a decal normal does not bend it (as for normal maps) | `shaders/ddgi.metal:156` | declared |
| D-m11 | minor | `angleFadeStart/End` has no rule, fixture or gate | ticket 02 draft | angle fade removed from F16 |

Writer's open questions for the owner batch: which decals survive beyond the
limit; whether a decal normal at opacity 1 adds to or replaces the receiver's
relief; whether F16 needs an authoring file format for decals and emitters;
decals on receivers with material features (base parameters only).
