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

## Glass and liquids (tickets 23–29; 25b and 27b split out)

| id | sev | finding | evidence | disposition |
|---|---|---|---|---|
| G-B1 | blocker | the foreground test and liquid thickness need the opaque depth at another pixel; the final Hi-Z is half resolution, farthest-of-2×2, built before the overflow geometry writes depth | `shaders/hiz.metal:36-50`, `src/platform/metal/mesh_renderer.cpp:564-575,744`, `src/platform/metal/shadow_passes.cpp:594`, `src/platform/metal/visibility_renderer.cpp:615` | one owner of an "Opaque depth copy" (R32F, full resolution, compute copy of `visibility_->depth()` after the overflow fallback), present when the raster transport, liquids, soft particles or collision need it; ticket 27b owns it (same as P-F1) |
| G-B2 | blocker | no GPU carrier for `--transmission raster` (FrameConstants full, constant 28 has two bits) | `src/renderer/gpu_types.h:475-515` | ticket 02: `TRANSPARENCY_ROUTE_TRANSMISSIVE = 4` (bit 2 of constant 28) |
| G-M3 | major | scaled instances: the meshlet `VertexOut` has no volume scale, so the thickness would stay mesh-local | `shaders/meshlet.metal:451-459`, `shaders/material_shading.h:48` | ticket 27 adds a twin mesh stage with the scale |
| G-M4 | major | `shadeSurface` adds `environment · transWeight` whenever it owns the ambient specular | `shaders/material_shading.h:1187-1193,1279` | ticket 26: `ShadingResult::transmittedWeight`, the term suppressed behind constant 28 |
| G-M5 | major | a liquid with thickness 0 gets no volume bit (`featureActive(Volume)` = thickness > 0) | `src/renderer/material_description.cpp:44` | ticket 28 changes the rule for the scene-depth source |
| G-M6 | major | removing transmissive instances from the visibility buffer keeps the F15 pipelines and the lobe guide selected (3 × 158.2 MiB at 1080p) | `docs/F15_HANDOFF.md:189`, `src/platform/metal/feature_pipelines.h:97-112` | ticket 24 measures it; cost declared |
| G-M7 | major | routed glass is still an opaque hit for AO, GI and reflection rays | `shaders/rt_intersections.metal:148-150,184-188` | owner item (same exclusion (a) as F15 glass, recommended kept) |
| G-M8 | major | `--transmission probes` cannot be honoured with `--rt on` (the RT lobe kernel always traces) | `shaders/reflections.metal:456-463` | refused by ticket 03 |
| G-M9 | major | the LOD formula needs a remap because roughness is clamped to 0.04 | `shaders/material_shading.h:757` | decision 07 and reference: `(r − 0.04) / 0.96` |
| G-M10 | major | pyramid 21.1 MiB + depth copy 7.9 MiB = 29.0 MiB > the 24 MiB row | decision 13 | decision 13: separate depth-copy row (8 MiB) |
| G-M11 | major | the F15 tests assert the dispersion refusal; the dispersion value needs a spare word | `tests/test_gltf_loader.cpp:534-546`, `src/renderer/gpu_types.h:159-177` | ticket 29 (owner-conditional), ticket 02 reserves `GPUMaterialExt1::pad[0]` |
| G-m12 | minor | transient mip chains are supported but written per level with in-pass barriers | `src/rendergraph/render_graph.h:100`, `src/platform/metal/hiz_builder.cpp:158-167` | ticket 23 follows the Hi-Z precedent |
| G-m13 | minor | the background is the environment only while reflections are ready | `src/app/engine.cpp:1717` | rigs use an emissive backdrop |
| G-m14 | minor | the signed refraction term can make a composite negative with two tinted rows | spec | composite clamps at 0; acceptance check with two tinted panes |
| G-m15 | minor | model numbers left open (edge fade, foreground margin, closed thin-walled meshes, double-sided volumes) | decision 07 | decision 07 fixes them: edge fade 0.05 of the screen dimension, foreground margin 1e-3 in view depth, thin-walled closed meshes refract on both faces, back faces of volume boundaries discarded |

## Foundations, corpus, defects, cost, closure (tickets 01–05, 43–46)

| id | sev | finding | evidence | disposition |
|---|---|---|---|---|
| F-B1 | blocker | four corpus models have BLEND materials, not two: IridescenceDielectricSpheres and IridescenceMetallicSpheres use a BLEND "Guides Material" | `jq` audit of the approved copy; `tools/f15_corpus_notes.json:151-168` | spec, decision 12 and owner item G1 restated for four models |
| F-B2 | blocker | decisions 01 and 03, the S1/S4 results and the "F16 — Spike" opt-log record were missing | — | written (b5aa9167, ec23c220); opt-log record with the quiet-machine re-run |
| F-B3 | blocker | budgets, defaults and J2 have no owner answer | `decisions/00-owner-batch.md` | owner batch asked |
| F-M4 | major | decision 13 describes the estimator two ways; the preserved script is a paired rotation | `research/f15-d2-scripts/f15_d2_rotation.sh:11-13`, `rot_summary.py:25-28` | decision 13: paired rotation, order reversed every replica, median of the per-replica GPU p95 deltas |
| F-M5 | major | with 3 replicas the band is barely resolvable (spread ~0.08 ms vs 0.10 ms) | `docs/perf-log.md:1543-1546` | decision 13: 5 replicas |
| F-M6 | major | decision 09 said `GPUDecal` 80 B, the spec 128 B | — | 128 B (ticket 02) |
| F-M7 | major | forward pipelines carry at most 6 constants in the committed script, 8 only with salt + 22 + 25 + 26 + 27 | `shaders/pipelines.mtl4-json` | audit R35 and decision 11 corrected; raise to 12 kept |
| F-M8 | major | the attachment bytes of the predicate are measured only for a few formats | F16-S1 | decision 01: other formats refused until measured |
| F-M9 | major | OIT-2 asks for 7 submission orders but the engine sorts blended instances | decision 02 | OIT-2 rigs: planes with equal sort keys (same bounding-sphere centre), plus `--debug-oit-order` for the runner |
| F-M10 | major | OIT-4 "any fragment count" fails beyond ~10 fragments (half-float n·2^-11); OIT-3 cannot use full-screen planes | decision 12 | decision 12 corrected before measurement: OIT-4 up to 8 fragments; OIT-3 on the quad rig |
| F-M11 | major | the reference validity "must equal" has no metric | decision 12 | 0 ULP outside the tie band, 90 % ROI rule |
| F-M12 | major | the A arm `--transparency off` draws the surfaces opaque, so B − A is not the pass cost | decision 13 | A arm = the same rig without the blended objects (`/bg` twin) |
| F-M13 | major | memory by category is not in the report JSON | `src/diagnostics/bench_report.cpp:340` | ticket 03 adds `memory.categories` |
| F-M14 | major | D01 is pinned by a unit test that asserts the defective rule | `tests/test_shadows.cpp:320` | ticket 44a rewrites it (owner J2) |
| F-M15 | major | 43 also needs 27 | — | index corrected |
| F-M16 | major | F15 battery helpers unversioned | — | preserved in `research/f15-battery-scripts/`; ticket 01 versions them |
| F-M17 | major | `--transparency on` changes nothing on the default (forward) path | `src/core/launch_options.h:519` | report carries the effective state and the reason |
| F-m18..21 | minor | `RtPayloadLite` assert taken unconditionally; `[D01]` placeholders vs defect D01 naming clash; `docs/plans/F16.md` mentions capsule collision and a grazing-angle glass case; "layer" used for a pane in decision 13 | — | placeholders renamed; capsule collision declared out, grazing-angle case added to ticket 27 rigs; "pane" |

## OIT lighting, rays, reconstruction, activation (tickets 14–22)

| id | sev | finding | evidence | disposition |
|---|---|---|---|---|
| O-B1 | blocker | LIT-3's configuration (`--lighting legacy` with DDGI) is refused | `src/core/launch_options.cpp:1424-1425` | decision 12: `--lighting clustered` with no local lights and no emitters |
| O-B2 | blocker | no gate exists for coverage shadows | decision 12 | decision 12 gains SHD-1 / SHD-2 (F15 transmissive-shadow bounds, frozen now) |
| O-M3 | major | the MetalFX denoised scaler never runs in the product configuration (unqualified radiometric domain; only under `--metalfx-native-diagnostic`) | `src/platform/metal/metalfx_denoise.h:38`, `metalfx_denoise.cpp:324-334`, `src/app/engine.cpp:1824-1827` | owner item B3 restated: exclude the mode from F16 (recommended) |
| O-M4 | major | `linkedFunctions` honoured only for compute pipelines; intersection tables and trace reads are compute-only | `src/platform/metal/pipeline_cache.cpp:182-230`, `gpu_memory.cpp:234-246`, `acceleration_structures.cpp:1045-1054` | ticket 15 extends them, timeboxed; fallback fixed now: blended instances of RT scenes are drawn through the indexed vertex + fragment pipeline (the combination F16-S5 proved) |
| O-M5 | major | fragment `shadeSurface` uses raster derivatives, the resolve analytic ones: textured surfaces can differ | `shaders/forward_surface.inc:138-139`, `shaders/visibility_resolve.metal:169-171` | LIT-1 gated on untextured fixtures; textured case reported (declared) |
| O-M6 | major | the exact module covers only the resolve kernels | `src/pipeline/forward_variants.cpp:86-89` | transparent fragments run the fast module; LIT references use featureless materials (fast module both sides) |
| O-M7 | major | unlit blended surfaces need the feature-union pipeline; the base fallback would draw a wrong image | `src/renderer/material_description.cpp:51-79`, `src/platform/metal/feature_pipelines.h:54-57` | transparent draws wait for final pipelines and are counted as deferred |
| O-M8 | major | three per-class draws force class-major submission, contradicting back-to-front by instance | `src/platform/metal/mesh_renderer.cpp:722-726` | spec: one transparent draw with culling off; back faces of single-sided materials (mirroring included) discarded in the fragment |
| O-M9 | major | the lite sun kernel cannot accumulate coverage; serving keys on the transmission feature | `src/platform/metal/shadow_passes.cpp:123,437` | ticket 18: serve the full kernel when blended casters exist |
| O-M10 | major | `--ao` or `--lighting-denoise` also create the reflection passes and move the ambient terms to the composite | `src/app/engine.cpp:368-369,1831` | LIT configurations require all of them off |
| O-M11 | major | latent: `forward_surface_lit_fs` passes a black declared environment to overflow pixels | `shaders/forward_surface.inc:190` vs `shaders/visibility_resolve.metal:285` | audit D07; owner J2 (fixture first) |
| O-m12..22 | minor | no nearest-first light order; no option for the sun angular radius; DDGI lookup must use the geometric normal and the current atlas; `runsShadeSurface` must list the new fragments; option name `--lighting-denoise metalfx`; no fog-buffer export, `fog_apply` reads the filtered injection; `shadow_transmit_fragment` reads the extension record unconditionally; hitch runs must not use `--pipeline-sync`; `GPUTransparencyParams` lacks `physicalGI` and `sunAngularRadius`; clip 1 lacks a negative control; tool restrictions | see the writer's report in ticket notes | absorbed in tickets 14–22 and 02 / 03; decision 06 states geometric normal + current atlas |

## Spikes S1 and S4

| id | sev | finding | disposition |
|---|---|---|---|
| S-1 | major | a raster order group on a nested struct compiles but does not order draws | decision 01: eight named members, negative control |
| S-2 | major | the partial-render flush could not be provoked; 44 M × 16 varyings fails with a command-queue error | decision 03: a counted transparent-triangle cap of 4 M and an engine fixture at the cap |

## OIT core (tickets 06–13; 09 split into 09a / 09b)

| id | sev | finding | evidence | disposition |
|---|---|---|---|---|
| C-B1 | blocker | the transparent list cannot be a late pass: the joint overflow decision must precede "Draw build" and the opaque raster arguments | `src/platform/metal/scene_renderer.cpp:427-430`, `src/platform/metal/mesh_renderer.cpp:350-351`, `shaders/meshlet.metal:137-169` | spec: the transparent list is built inside "Meshlet candidates" (one joint overflow gate); the Hi-Z test of transparent meshlets happens in the Transparency pass object stage |
| C-M2 | major | "executor sets imageblockSampleLength from the pipeline" cannot work: pass descriptors are built at graph compile, pipelines appear asynchronously | `src/platform/metal/metal_graph_executor.cpp:399`, `src/pipeline/pipeline_cache.h:89-91` | spec: the graph declares the explicit length; the cache refuses a pipeline whose reported length differs |
| C-M3 | major | per-class draws make submission class-major | `src/platform/metal/mesh_renderer.cpp:722-749` | already disposed (O-M8): one stream with culling off |
| C-M4 | major | raster order group syntax: arrays verified only by S2 | `bench/f16_spike/shaders/s1_capacity.metal:4-6` | decision 01: eight named members; 09b skewed-cost fixture |
| C-M5 | major | three opaque overflow passes need the skip, not one | `src/platform/metal/visibility_renderer.cpp:615-633`, `src/platform/metal/shadow_passes.cpp:594-597`, `src/platform/metal/direct_lighting_passes.cpp:258` | ticket 13 covers the three |
| C-M6 | major | no gate for "forced-overflow image equals meshlet image" | decision 12 | decision 12 gains OVF-1 (0 ULP on unlit blended rigs: same fragment function, same rows; mean <= 2e-3 on lit rigs, the F15 overflow rule) |
| C-M7 | major | S4 inconclusive; a hard per-pass limit exists for every raster pass | F16-S4 | decision 03 written; the 4 M cap; ticket 12 fixture at the cap |
| C-M8 | major | unlit rigs are feature scenes (`lowerUnlit` sets SpecularIor); the ECS path cannot set the unlit flag | `src/renderer/material_description.cpp:30-33,66-69`, `src/renderer/scene_extract.cpp:31-34` | tickets 04/05: library materials; the module of each rig is named |
| C-M9 | major | no switch disables the instance sort: OIT-5 and K4 have no discriminating control | — | `--debug-transparency-corrupt unsorted` (ticket 03) |
| C-m10 | minor | the depth attachment is stored (read by post and MetalFX later) | `src/rendergraph/tbdr_passes.cpp:255-273` | spec: "loaded and stored" |
| C-m11 | minor | refusing unmeasured formats is superseded by the S1 rounding rule | F16-S1 | spec keeps the rule, refusal limited to formats whose byte size the predicate does not know |
| C-m12 | minor | the overflow counter has no clear rule | — | composite copies and zeroes it (ticket 10) |
| C-m13 | minor | the equal-depth rule is invisible to the gates | — | doctest pins it |
| C-m14 | minor | overflow frames submit in ICB order, not back to front | — | declared |
| C-m15 | minor | OIT-2 orders vary only with bit-equal sort keys | — | decision 12 rig note |
| C-m16 | minor | `blendCount` counts unused library materials | — | presence counts referenced materials (instances) |
| C-m17 | minor | `--debug-split-encoding` line is `engine.cpp:2476` | — | citations updated |
| C-m18 | minor | candidate kernels with `TRANSPARENCY` have no fallback object; blended surfaces must be counted as deferred until final | — | ticket 22 |
| C-m19 | minor | the transparent list shares the candidate capacity clamp | — | declared in ticket 08 |
| C-m20 | minor | no `access::read_write` precedent | — | ticket 09a fallback |
