# Code map 3: ray tracing, shadows, GI, denoiser (raw input)

Status: subagent sweep, every citation re-verified against origin/main 06750122 on 2026-11-18 (items that could not be verified are marked UNVERIFIED inline).
Nothing was built or run.

## 0. Current state of BLEND

- `src/scene/gltf_material_extensions.cpp:184`: BLEND gets cutoff 0;
  `src/scene/gltf_loader.cpp:531-532`: the warning. No other alphaMode handling.
  BLEND surfaces are fully OPAQUE in every system below: visibility buffer, TLAS
  (Opaque option), CSM depth, every RT ray type, DI/GI guides, denoiser.
- No particle or decal code (only a synthetic graph scenario,
  `src/rendergraph/scenario.cpp:520`).
- Blend enum `{ Disabled, AlphaOver, TransmittanceMap }`
  (`src/pipeline/pipeline_desc.h:47`; `pipeline_cache.cpp:141-158`).
- Frame order (`src/app/engine.cpp:2406-2442`): RT AS → mesh raster → shadows →
  direct lighting → GI → visibility resolve → reflections (AO, denoise,
  composite) → atmosphere (sky, clouds, fog) → optional MetalFX → post.

## 1. Acceleration structures

- **BLAS**: one per GpuScene mesh, built once in `load()`
  (`src/platform/metal/acceleration_structures.cpp:271-318`),
  `geo->setOpaque(false)` (`:298`), refit usage (`:302`), compaction
  (`:334-350`). No path adds a mesh at runtime; maintenance pass `:765-803`.
  Vertex refit only through `updateVertices` (`:1112`), whose only caller is
  `--debug-rt-deform` (`engine.cpp:1758-1765`, refused with lighting,
  `launch_options.cpp:1412`). Proxy geometry keeps full meshes for MASK or
  emissive materials (`src/renderer/rt_proxy.cpp:355-373`) and throws when a
  material becomes MASK / emissive on a proxied mesh
  (`acceleration_structures.cpp:614-620`).
- **TLAS**: one descriptor per scene-store slot (`setInstanceCount(slots)`,
  `acceleration_structures.cpp:646`), indirect descriptors, refit + prefer-fast-build (`:403-414`); passes
  "RT instances" (`:805-819`) and "RT TLAS" (`:820-842`); build vs refit
  `RtScene::tlasAction` (`src/renderer/rt_scene.cpp:159-166`).
- **Which instances enter** (`shaders/rt_scene.metal:22-104`): every slot; dead
  slots get mask 0, parked 100 m below the origin, scaled 1e-4 (`:31-39`,
  `:53-54`); live = VALID + valid mesh/BLAS + valid material + finite transform
  (`:42-51`). **No material-based exclusion.**
- **Instance masks** (`src/renderer/gpu_types.h:384-387`): `RT_MASK_PRIMARY=1`,
  `RT_MASK_SHADOW=2`, `RT_MASK_INDIRECT=4`, `RT_MASK_ALL=7`; visible (flag bit 0)
  → PRIMARY | INDIRECT, casts shadows (bit 1) → SHADOW (`rt_scene.metal:61-62`).
- **Instance options**: 1 = disable culling for DOUBLE_SIDED (`rt_scene.metal:69`); `d.options
  |= (material.alphaCutoff <= 0.0f && !transmissive) ? 4u : 8u;` (`rt_scene.metal:76`, 4 =
  Opaque, 8 = NonOpaque).
- **MASK in RT**: one IFT slot 0 (`rt_intersections.metal`); `rtAlphaMaskedTest`
  (`rt_intersections.metal:65-113`: base alpha × layer coverage × COLOR_0 alpha at LOD 0, cone LOD only
  for `RT_PROBE_PRIMARY`, `:105-110`); `rt_alpha_generic` (`:115-163`),
  `rt_alpha_lite` (`:167-191`); shadow rays `accept_any_intersection`
  (`shaders/rt_common.h:126`); primary rays cull back faces (`:125`).
- **Transmissive flagging**: feature bit + valid extension → NonOpaque
  (`rt_scene.metal:74-76`). In `rt_alpha_generic` only
  `RT_PROBE_SHADOW_TRANSMITTED` rays accumulate transmittance and reject the hit
  (`rt_intersections.metal:136-147`; transmissive + masked `:155-161`); every
  other ray type returns true, an opaque hit (`:148-150`); `rt_alpha_lite`
  always accepts transmissive triangles (`:184-188`). "Every other ray type sees
  a transmissive surface as an opaque hit." (`gpu_types.h:398`).
- **Mirrored instances**: no CCW option (`rt_scene.metal:64-68`); `frontFacing =
  triangle_front_facing != MIRRORED` (`rt_common.h:139-143`,
  `src/renderer/rt_geometry.h:10`); transmittance normal flips
  (`rt_intersections.metal:30`); CSM transmit vertex `mirrored`
  (`shaders/shadows.metal:296`); `DI_LIGHT_MIRRORED`
  (`shaders/light_cluster.metal:63`).

## 2. RT payloads

- `RtPayload` (`rt_common.h:30-40`): coneWidth, type, alphaTests,
  opaqueAlphaTests, lnTransmittance[3], openSigma[3], listCount, listed[8]
  (uint2), direction[3]; `static_assert(sizeof(RtPayload) == 128)` (`:47`); the
  Apple compiler hits an ICE at 132 / 136 bytes, 144 and 128 compile (`:41-46`);
  144 → 128 saved 3.7 ms in `Local clustered RT shading`; `kRtTransmitList = 8`
  (`:29`).
- `RtPayloadLite` (`rt_common.h:54-59`): 16 bytes, **no static_assert**.
- The payload type is part of the intersection-function signature: a pipeline
  links exactly one entry (`lighting::kernel(name, rt, rtLite)`,
  `src/platform/metal/lighting_dispatch.h:12-15`;
  `src/platform/metal/rt_consumer.cpp:20-23`).
- Lite kernels: `ao_rtao` (`reflection_passes.cpp:96`; `ao.metal:26`),
  `fog_inject_rt` (`atmosphere_passes.cpp:134`; `fog.metal:28`), base
  `reflection_rt` (`reflections.metal:418-422`), `shadow_sun_rt_lite`
  (`shadow_passes.cpp:123`; `shadows.metal:557-564`), `subsurface_walk`
  (`visibility_renderer.cpp:388`; `subsurface_walk.metal:277,327`; lite only while the scene feature union has no TRANSMISSION, see below).
- Full-payload kernels: `rt_trace_rays` (`acceleration_structures.cpp:149`),
  `reflection_rt_lobe` (`reflection_passes.cpp:243`), `reflection_capture_rt`
  (`:96`), `shadow_sun_rt` (only with TRANSMISSION in the union,
  `shadow_passes.cpp:437`), `restir_di_shade_rt`
  (`direct_lighting_passes.cpp:76,135`), `light_cluster_shade_rt[_lobe]`
  (`:77,136`), `ddgi_trace`, `gi_candidates`, `gi_temporal`, `gi_spatial`
  (`gi_passes.cpp:46`), and `subsurface_walk_glass` (`shaders/subsurface_walk_glass.metal`, `visibility_renderer.cpp:217`: the same walk compiled with `PHOSPHOR_SSS_GLASS`, full `RtPayload`, exit shadow rays of type `RT_PROBE_SHADOW_TRANSMITTED`; served instead of `subsurface_walk` while `store.featureUnion() & MATERIAL_FEATURE_TRANSMISSION`, `visibility_renderer.cpp:215-219`, `subsurface_walk.metal:31-43`).
- Host ABI asserts: `GPURtInstanceDesc==72`, `GPURtRay==48`, `GPURtHit==32`,
  `GPURtParams==32`, `GPURtMesh==32` (`gpu_types.h:405-439`).

## 3. F15 transmission transport (tickets 13 / 14 / 15)

- Constants (`src/renderer/transmission_math.h`): `kTransmissionSelectFloor =
  1/32` (`transmission_math.h:30`), `kTransmissionMaxCrossings = 4u` (`:34`),
  `kTransmissionMaxEvents = 8u` (`:35`), `kTransmissionSmoothAlpha = 0.00201f`
  (`:38`); `transmissionFresnel` (`:54`), `transmissionBeerLambert` (`:87`),
  `transmissionG1` (`:95`); shadow helpers `:139`, `:168`, `:195`, `:206`.
- RT transport (`shaders/reflections.metal`, `#ifdef PHOSPHOR_REFL_LOBE`,
  `reflections.metal:176-390`): `reflectionGlassHit` (`:195-233`), `reflectionGlassEvent`
  (`:239-272`), `reflectionRefractWalk` (`:275-311`, loop bound
  `kTransmissionMaxEvents`, Beer-Lambert `:290-291`), `reflectionRefractEndpoint`
  (`:318-351`), `reflectionRefractSample` (`:355-389`); called from
  `reflection_rt_lobe` (`:456-463`, `:494-507`); `reflectionTransmissiveSelect`
  (`shaders/reflection_common.h:155`), `reflectionDirectionVndf` (`:132`). Walk
  rays are `RT_MASK_INDIRECT` + `RT_PROBE_DIFFUSE` with RtPayload
  (`reflections.metal:286-287, 330-331`).
- `--rt off` model: `reflectionDeclaredTransmission` (probe or environment along
  the refracted direction, Beer-Lambert over the thickness hint,
  `reflection_common.h:225-242`), used by `reflection_ssr_lobe`
  (`reflections.metal:407-409`, never SSR) and `reflection_probe_only_lobe`
  (`reflection_probes.metal:229-231`); with reflections off the resolve adds the
  environment along the refraction (`shaders/material_shading.h:1183-1194`).
  `--rt off` also forbids GI, local-light DI and RT sun
  (`launch_options.cpp:1364,1371-1372`).
- Shadow-ray attenuation (ray type `RT_PROBE_SHADOW_TRANSMITTED`, mask
  `RT_MASK_SHADOW`): sun `shadowSunRt` (`shadows.metal:517-548`); DI
  `diEndpointTransmittance` (`shaders/light_visibility.h:12-40`), used by
  `restir_di_shade_rt` (`restir_di.metal:207`), `light_cluster_shade_rt`
  (`light_cluster.metal:242-243`) and reflection secondary lighting
  (`reflections.metal:121,126`); GI `giShadowTransmittance`
  (`shaders/gi_common.h:163-171`, used `:210,220`); accumulation
  `rtAccumulateTransmittance` (`rt_intersections.metal:12-62`, 8-entry dedup
  list, open-medium correction `rt_common.h:152-157`).
- CSM transmittance map: passes "CSM transmittance 0..3"
  (`src/platform/metal/shadow_passes.cpp:620-628`), `RGBA32Float`,
  `mapResolution / transmittanceDivisor`, cleared to 0, standalone encoder, no
  depth, cull none (`:466`); blend RGB add (sum of ln T), alpha max
  (`pipeline_cache.cpp:149-157`); shaders `shadow_transmit_vertex/mesh/fragment`
  (`shadows.metal:281-380`), receiver `shadowTransmitFilter` (`:444-470`) in
  `shadow_csm_pcss` (`:471-506`); the passes exist only while a transmissive
  caster exists in Cascaded mode (`shadow_passes.cpp:287-289`), otherwise a 1×1
  dummy (`:133`); defaults `shadowMapResolution = 2048`,
  `shadowTransmittanceDivisor = 2` (`src/core/launch_options.h:470-473`: "64.25 /
  16.06 / 4.2 MiB per cascade at 2048^2"); full-res RGBA16Float "Receiver own
  transmittance ln" (`shadow_passes.cpp:590`); caster test
  `shadowCasterTransmissive` (`src/renderer/shadow_math.h:77-80`).
- "AO, fog, ReSTIR reconnection and sky rays see glass as opaque" has no special
  code: it follows from the ray type and payload. AO `RT_MASK_INDIRECT` +
  `RT_PROBE_SHADOW` + Lite (`ao.metal:25-26`); fog `RT_MASK_SHADOW` +
  `RT_PROBE_SHADOW` + Lite (`fog.metal:27-28`); ReSTIR GI reconnection
  `giReconnectVisible` (`restir_gi.metal:39-51`); sky / escape rays are
  `RT_PROBE_DIFFUSE` (`ddgi.metal:31-36`; `restir_gi.metal:106-108`) and
  `giMaterial` treats glass as double-sided diffuse (`gi_common.h:156-159`).
  Declared in `src/renderer/material_support.cpp:141-142,155`. CSM-mode fog
  reads only the opaque depth maps (`fogCsm`, `fog.metal:13-20`).

## 4. Shadows

- CSM graph (`shadow_passes.cpp:579-649`) in order: "Shadow receiver clear",
  "Pre-resolve geometric guides", "Indexed overflow receiver prepass", "Indexed
  receiver pack", "CSM caster selection", "CSM cascade 0..3" (Depth32Float) or
  the cache graph (`:506-562`), optional "CSM transmittance N", "Solar RT
  visibility" or "CSM PCSS visibility", "Solar temporal moments", "Solar spatial
  filter", optional "Solar contact detail", "Lighting zero fallback".
- Casters: instances with VALID and flag bit 1, any material
  (`shadow_passes.cpp:258`; `shadows.metal:162-164, 182-184`); transmissive
  casters leave the depth maps only while the map is on (`shadowTransmitCaster`,
  `shadows.metal:149-153`); alpha test `shadow_depth_fragment` (`:202-212`),
  `_vc` twins (`:268-279`); "Shadow depth remains conservatively two-sided"
  (`shadow_passes.cpp:470`).
- RT sun: `shadow_sun_rt` / `_lite` (`shadows.metal:514-564`), one cone-sampled
  any-hit ray per pixel from `GPUShadowSurface` (48 B, `gpu_types.h:846-851`),
  then temporal and spatial filtering.

## 5. DI and ReSTIR

- `GPUDISurface` (`gpu_types.h:1011-1023`, 96 B): position, depth,
  geometricNormal, roughness, shadingNormal, metallic, albedo, materialRevision,
  viewDirection, instanceSlot, instanceGeneration, valid, pad[2] (occlusion,
  packed emission).
- Writers (one surface per pixel, the first visibility-buffer hit):
  `material_lighting_guides` (`shaders/visibility_resolve.metal:432-524`, also
  "Pre-resolve pixel motion" and the lobe guide); "Indexed overflow material
  receivers" + "Indexed DI receiver pack" (`di_receiver_pack`,
  `lighting_guides.metal:82`; `direct_lighting_passes.cpp:256-261`). Not written
  by `visibility_resolve` itself.
- Readers: restir_di.metal, light_cluster.metal, reflections.metal,
  reflection_probes.metal, reflection_composite.metal, ao.metal, denoise.metal,
  lighting_guides.metal, lighting_checks.metal, visibility_resolve.metal, forward.metal, reflection_lobe.h. GI
  reads the shadow pass's world-position and geometric-normal textures
  (`gi_passes.cpp:137-143`, the `gi != DDGI` block that builds the GI cosine candidates; DDGI mode does not read them).
- Clustered lights: pass name `direct_lighting_passes.cpp:288`; clusters "3D
  light clusters" (`light_cluster_build`, `light_cluster.metal:114-128`); shading
  `light_cluster_shade_rt` (`:199-250`), one `diEndpointTransmittance` ray per
  contributing light, budget `lightShadeBudget()=128`
  (`src/renderer/light_budget.h:34`). ReSTIR DI traces only in
  `restir_di_shade_rt` (`restir_di.metal:188-210`).

## 6. GI: DDGI and radiance cache

- Field lookup `giIrradiance(float3 point, float3 normal, constant
  GPUProbeGridParams& p, const device GPUProbeState* states, texture2d<float>
  irradiance, texture2d<float> moments, bool currentAtlas=false)`
  (`shaders/gi_common.h:51-79`): 0 when `p.reset && !currentAtlas` or outside
  the grid; 8 probes with Chebyshev visibility. Bindings: `GPUProbeGridParams`
  (184 B, `gpu_types.h:1083-1098`), probe states (32 B each), irradiance atlas
  RGBA32Float, distance moments RG32Float. Host access
  `GiPasses::readResources()` (`gi_passes.cpp:186-189`); example consumer
  `reflection_passes.cpp:309-314`; volume example `fogGi` (`fog.metal:31-40`).
- Radiance cache: `giCacheLookup(point, normal, outgoing, p, cache, L)`
  (`shaders/gi_cache_common.h:33-47`) returns the **outgoing radiance of a keyed
  surface cell × normal bin × direction bin, not irradiance**; 16 384 entries
  (`gi_passes.cpp:80`, capacity also `:111`), single-lane update `radiance_cache_update`
  (`radiance_cache.metal:8-56`), updated only when gi != DDGI or
  `--debug-lighting` (`gi_passes.cpp:135`); callers `restir_gi.metal:116`,
  `reflection_common.h:292`.
- Stage availability: every caller is a compute kernel (`ddgi.metal:156,175,192`;
  `restir_gi.metal:209`; `fog.metal:34`; `reflections.metal:129`;
  `gi_common.h:182`). **No fragment, vertex or mesh shader
  calls `giIrradiance` or `giCacheLookup`.** CORRECTION: `shaders/reflection_probes.metal` (which has the graphics entry points
  `reflection_probe_capture_vs/_fs/_vs_vc/_fs_vc`, lines 15, 38, 82, 91) includes `reflection_common.h` -> `gi_cache_common.h` -> `gi_common.h`
  -> `rt_common.h` (metal_raytracing), so the header chain does compile in a translation unit that holds vertex and fragment functions (the
  helpers are never called there). Whether `giIrradiance` itself is valid when called from a graphics stage is UNVERIFIED (never done).
- Defaults: `GiMode gi = GiMode::Off` (`launch_options.h:466`); GI requires
  `--rt on` (`launch_options.cpp:1371`) and a non-legacy `--lighting` (`:1424`);
  `GiPasses` exists only if gi != Off (`engine.cpp:367`). Default grid
  `counts{8, 4, 8}`, `raysPerProbe = 64` (`probe_grid.h:13-15`); reduced / Apple9
  `{4,3,4}` and ≤ 32 rays (`gi_passes.cpp:57`). "Dense" = explicit `--gi-grid
  16x8x16` (axes separated by `x`, each 2..32) (`launch_options.cpp:639-642`), no preset flag; decision text
  `docs/F10_F14_HANDOFF.md:154-157`. DDGI output is not denoised unless
  `--ddgi-denoise on` (`launch_options.h:435-438`).

## 7. Denoiser and temporal

- Passes (`src/platform/metal/denoise_passes.cpp`): per signal DI=0, GI=1,
  SPECULAR=2, AO=3 (`gpu_types.h:1194-1197`): "F13 denoise <sig> temporal"
  (`:189`), "atrous N" (`:217`), variants (`:242,251`), batched "F13 denoise
  diffuse atrous 2" (`:281`); wired at `reflection_passes.cpp:457-464`.
- Guides: `GPUDISurface`, "Pre-resolve pixel motion", `GPUSpecularSample` (48 B),
  the lobe guide (80 B). Albedo is used only by the MetalFX pack
  (`denoise_pack.metal:9-10`).
- History rejection `denoiseCompatible` (`denoise.metal:120-149`): reset, view,
  epoch, signal revision; slot, generation, materialRevision; normal, depth,
  plane distance; specular: roughness, stochastic flag, lobe key, path,
  secondary slot, hit distance. Transmissive pixels use endpoint-matched history
  (9×9 search, smooth-only `1/maxHistory` blend, `denoise.metal:84-106, 174-207`).
- F13.6 gate: `tools/f13_f14_check.py:28-29`; metrics
  `tools/temporal_light_metrics.py` (`analyse_clips` `:127`); clips
  `tools/f13_reference_clip.py`, frozen in `build/f13-reference-clips-20261110`;
  F15 glass clip runner `tools/f15_clip_check.py`, judge `tools/f15_clip_bias.py`.
- Transmission clip history (`.scratch/f15/issues/13-transmission-and-volume.md`):
  smooth p95 0.1745 / 0.1690 / 0.1448 vs 0.06 (`:220-222`); "The surface motion
  vectors do not move the refracted image ... it needs the virtual-image motion
  ... an EDGE/F16 item" (`:232-234`, `:241`); fixed for smooth glass by the
  endpoint history b6c7ee6 / 8d43c2e (`:331`, `:353-357`: p95 0.0230 / 0.0236 /
  0.0306 PASS); rough glass r0.1 / r0.3 still fails (`:369-372`), candidate "a
  sub-pixel, gradient-aware (bilinear on the endpoint offset) history"
  (`:400-402`); owner declaration: rough ROIs ≤ 0.3 leave the gate (`:405-409`).
  The ticket-24 carry list `.scratch/f15/issues/24-phase-closure.md:22-24` still carries
  the older failing state, but the same file now closes it (`:283`: "13 temporal clip: CLOSED for the gated scope") and `docs/F15_HANDOFF.md`
  no longer carries it (rewritten; PASS rows at `:300`, `:342`, `:399`). Ticket 13 itself ends with a final-tip section (`:465-473`).

## 8. RTAO and fog rays

- RTAO `ao_rtao` (`shaders/ao.metal:16-29`), pass "F13 world-radius RTAO"
  (`reflection_passes.cpp:454`); GTAO alternative (`ao.metal:44-81`).
- Fog `fog_inject_rt` (`fog.metal:84-101`), used whenever RT is active
  (`atmosphere_passes.cpp:244`). Fog is applied once per pixel at opaque depth
  (`fog_apply`, `fog.metal:150-165`); the integrated froxels are a
  `GPUFogIntegrated` buffer (16 B per froxel).

## 9. Emissive geometry as lights

- `LocalLightScene::rebuild` runs on the CPU for every VALID + visible instance
  whose material is emissive and not UNLIT: one `DI_LIGHT_TRIANGLE`
  `GPUSampledLight` (80 B) plus one `GPUEmissiveSurface` (96 B) **per triangle**
  (`src/renderer/local_light_scene.cpp:13-35`), called **every frame**
  (`direct_lighting_passes.cpp:119`) and at load (`:91`). GPU "World emissive
  lights" (`light_emissive_update`, `light_cluster.metal:21-76`) refreshes world
  positions. Revision hashes `local_light_scene.cpp:37-53`.
- The DDGI atlas strips first-segment Le (`ddgi.metal:57-59`;
  `restir_gi.metal:118`); fog samples local emitters through the alias table
  (`fog.metal:41-51`).
- History: an unbounded emissive mesh hung clustered DI; the fix 1bf0e19 caps
  shading at 128 lights per pixel, stratified
  (`docs/implementation/F13-F14-CLOSURE-2026-11-12.md:125`).

## 10. Carry-list quotes

`.scratch/f15/issues/24-phase-closure.md`: `:14` deferred items (caustics,
dispersion, …, GI/probe rays hitting glass as opaque); `:22-24` the older
smooth-glass temporal failure; `:29` "Later EDGE candidate: an RT volumetric
random walk."; `:38` one Fresnel-chosen sample, 4 crossings / 8 events; `:40`
"15: single-layer map; glass is opaque with `--shadow-cache on`; the froxel fog
ignores glass"; `:65-66` "14 AO, fog and reconnection/sky rays see glass as
opaque, ... transmissive + alpha-masked caster = opaque-masked, dedup list of 8
surfaces"; `:76` "23 layers blend base parameters only". The words F16, OIT,
particle, decal, liquid, shallow water and virtual image do not appear in
ticket 24.

Elsewhere: `docs/F15_HANDOFF.md:360` ("F16 starts only after F15 is on main"; the old `:127-128` text about F16 on-tile OIT / glass and liquids is gone from the rewritten handoff); ADR-0004 `:10-11`;
`.scratch/f15/decisions/09-transmission-scope.md:31-33`;
`.scratch/f15/review-2026-11-13.md:9` ("Make shallow water qualitative, or move
it to F16"). F13/F14: `docs/implementation/F13-F14-INCREMENTAL-HANDOFF.md:69`
("F14.5 weather remains unactivated pending real particle/material consumers");
`F13-F14-CLOSURE-2026-11-12.md:87`; `F13-F14-DYNAMIC-SPONZA-2026-11-05.md:182`;
`docs/F10_F14_HANDOFF.md:36`, `:56-57, 79, 84-87` (alpha receiver parity);
`F13-F14-DYNAMIC-SPONZA-2026-11-10.md:20`. None mention decals, OIT or fog on
transparent surfaces.

## Surprises

1. BLEND is silently opaque everywhere, including the TLAS Opaque option, CSM
   and emissive light extraction: a BLEND emissive mesh already becomes
   per-triangle DI lights.
2. Every GI, DI-guide, AO and denoiser input is single-layer (one `GPUDISurface`
   or `GPUShadowSurface` per pixel). GI is screen-resolved. No graphics-stage
   shader samples DDGI, CSM transmittance, clusters or froxels today.
3. The TLAS has one descriptor per scene slot with no material filter, and
   BLASes are fixed at scene load: no runtime BLAS add.
4. Masks are per instance; there is no "transparent" bit. AO uses INDIRECT, so
   non-shadow-casters still occlude AO; fog uses SHADOW.
5. Glass-as-opaque is a side effect of ray type and payload, not of masks. The
   lite subsurface walk's shadow rays (`subsurface_walk.metal:199`, `swShadowType` -> `RT_PROBE_SHADOW`) also see glass as opaque, which is not
   in the declared list; scenes with transmission are now served by `subsurface_walk_glass`, whose exit rays are `RT_PROBE_SHADOW_TRANSMITTED`.
6. RT and CSM disagree on transmissive + MASK materials: RT treats the kept
   texels as glass (`rt_intersections.metal:152-161`), CSM's
   `shadowCasterTransmissive` excludes `alphaCutoff > 0` (`shadow_math.h:77-80`);
   the `shadow_math.h` comment claims they agree.
7. Stale declarations on the static cache: `material_support.cpp:149,156`
   ("csm_static_cache_keeps_casters_opaque") and ticket 24 `:40`, while
   `shadow_passes.cpp:282-289,620` adds the map with the cache too.
8. `RtPayloadLite` has no static_assert; comments still say "124-byte"
   (`reflections.metal:416`; `shadows.metal:516`) while the pin is 128.
9. The emissive light list is rebuilt on the CPU every frame over all emissive
   triangles: emissive particles as scene instances would go through this path.
10. Fog is composited once at opaque depth by a compute pass after the
    reflection composite; the froxel integral is a device buffer; CSM-mode fog
    ignores the transmittance map.
11. **The radiance cache is a sparse directional surface-outgoing-radiance hash
    (16k entries, single-lane update, off in DDGI mode unless debugging), not an
    irradiance field.** The usable "light a world point" lookup is
    `giIrradiance` on the DDGI atlas.
12. GI exists only with `--rt on` + non-legacy `--lighting` + `--gi` ≠ off;
    default off.
13. The ticket-24 carry list (`:22-24`) still reports the smooth-glass temporal failure that ticket 13 fixed (ticket 24 `:283` and the
    rewritten `docs/F15_HANDOFF.md` carry the PASS state; `docs/F15_HANDOFF.md:86` no longer says it).

## Changes since 00b68a1

Mechanical shifts (content unchanged; every `file:line` was remapped through `git diff -U0 00b68a1 HEAD`): engine.cpp +1 after 230; launch_options.cpp +1 after 262; launch_options.h +3 after 67/325; visibility_renderer.cpp +6 after 213/247; shadow_passes.cpp +2; direct_lighting_passes.cpp +1/+2/+5 (lines after 2/104/113); reflection_passes.cpp +2 after 248; gltf_loader.cpp +6 after 405 (BLEND warning now `:531-532`); material_shading.h +7 after 1163; reflection_composite.metal +5/+7; reflection_probes.metal +3/+12/+23; subsurface_walk.metal +13 after 30 and further small shifts; gpu_types.h +3 / +10 / +16 after lines 828 / 1035 / 1365 (GPUShadowSurface now `:846-851`, GPUDISurface `:1011-1023`, GPUProbeGridParams `:1083-1098`, denoise signals `:1194-1197`).

Facts that changed or were wrong (old -> new):

- Old: the subsurface walk is a lite-payload kernel (`subsurface_walk`, `visibility_renderer.cpp:382`, `subsurface_walk.metal:263,313`). New: two kernels. `subsurface_walk` (RtPayloadLite, `RT_PROBE_SHADOW`) and `subsurface_walk_glass` (full `RtPayload`, `RT_PROBE_SHADOW_TRANSMITTED`, `shaders/subsurface_walk_glass.metal`), chosen per frame by `MATERIAL_FEATURE_TRANSMISSION` in the scene feature union (`visibility_renderer.cpp:214-219`; `.h:203-205`; `subsurface_walk.metal:31-43`, `swShadowType` `:199`, kernel `:277`, walk call `:327`). Surprise 5 (walk shadow rays see glass as opaque) is now true only for the lite kernel.
- Old: `GPUDIParams` 120 B, `GPUFogParams` 456 B. New: 128 B and 464 B (`vertexColors` pointer, `gpu_types.h:1043-1048`, `:1379-1384`). `GPUSampledLight` 80 B, `GPUEmissiveSurface` 96 B, `GPUDISurface` 96 B, `GPUShadowSurface` 48 B, `GPUProbeGridParams` 184 B, `GPUSpecularSample` 48 B, `GPULobeGuide` 80 B are unchanged.
- Old: reflection probe-only kernel `reflection_probe_only`. New: `reflection_probe_only_ms` when `specularMs` (`reflection_passes.cpp:95`; `shaders/reflection_probes.metal` `PHOSPHOR_REFL_MS`; `reflection_probes_ms.metal` is new); reflection composite has an anisotropic diffuse complement and skips the MS environment copy under `REFLECT_COMPOSE_SHEEN_FROM_PROBE`+`SPECULAR_MS` (`reflection_composite.metal:138-143,206-209`).
- New shadow flag `SHADOW_FLAG_RECEIVER_PLANE_BIAS = 1u << 8` (set when `hasFeatureCasters`, i.e. a caster has a material-extension record; `gpu_types.h:829-831`, `shadow_passes.cpp:259,286,402`). No pass change.
- New: `ReflectionPasses::check` verifies metadata records (radiance without flags fails under `--debug-lighting`), `reflection_passes.cpp:510-518`.
- Corrected (never true at 00b68a1): "No fragment, vertex or mesh shader includes `gi_common.h`". `reflection_probes.metal` has vertex and fragment capture entry points and reaches `gi_common.h` through `reflection_common.h`. Whether `giIrradiance` can be called from a graphics stage remains UNVERIFIED.
- Corrected (off by one in the original, files unchanged): radiance cache 16 384 entries `gi_passes.cpp:80` (was 81); cache update gate `gi_passes.cpp:135` (was 136); Apple9/reduced `{4,3,4}` `gi_passes.cpp:57` (was 58); GI texture reads `gi_passes.cpp:137-143`.
- Corrected: dense grid flag is `--gi-grid 16x8x16` (axes separated by `x`, not commas; `launch_options.cpp:639-642`).
- Changed docs: `docs/F15_HANDOFF.md` was rewritten (445 lines changed). The older "transmission temporal clip fails F13.6" sentence at `:86` is gone; the next-step text about F16 (`:127-128`) is now `:360`. `.scratch/f15/issues/24-phase-closure.md` grew by 425 lines: `:22-24` still carries the old failing text, `:283` says "CLOSED for the gated scope", `:342`/`:399` record the final PASS. `.scratch/f15/issues/13-transmission-and-volume.md` gained a closure line (`:463`) and a final-tip section (`:465-473`); its older cited lines (`:220-222`, `:232-234`, `:241`, `:331`, `:353-357`, `:369-372`, `:400-402`, `:405-409`) still read as quoted.
- No pass was added, removed or renamed in any pass-declaring source (compared by `addPass` name sets); no RT mask bit, `RtPayload` size (128), BLAS/TLAS behaviour, default GI mode, light budget (128) or F13.6 threshold changed.

## Load-bearing facts re-derived

h. **Payload size pin and kernel lists.** `static_assert(sizeof(RtPayload) == 128, ...)` at `shaders/rt_common.h:47` (struct `:30-40`, comment `:41-46`: ICE at 132 / 136 bytes, 144 and 128 compile; `kRtTransmitList = 8` `:29`). `RtPayloadLite` (`:54-59`, 16 bytes) has no `static_assert` (`rg static_assert shaders/rt_common.h`: lines 20, 21, 22, 47 only). The payload is chosen by `lighting::kernel(name, rt, rtLite)` (`lighting_dispatch.h:12-15`: `rtLite` links `rt_alpha_lite`, else `rt_alpha_generic`). Lite (`rtLite == true`): `ao_rtao`, `reflection_rt` base path (`reflection_passes.cpp:96`), `fog_inject_rt` (`atmosphere_passes.cpp:134`), `shadow_sun_rt_lite` (`shadow_passes.cpp:123`), `subsurface_walk` (`visibility_renderer.cpp:388`). Full: `rt_trace_rays` (`acceleration_structures.cpp:148-149`), `reflection_rt_lobe` (`reflection_passes.cpp:243`), `reflection_capture_rt` (`:96`), `shadow_sun_rt` (`shadow_passes.cpp:437`), `restir_di_shade_rt[_lobe]` and `light_cluster_shade_rt[_lobe]` (`direct_lighting_passes.cpp:75-77,134-136`), `ddgi_trace` / `gi_*` (`gi_passes.cpp:46`; payload at `ddgi.metal:32`, `restir_gi.metal:49,106`), and new `subsurface_walk_glass` (`visibility_renderer.cpp:217`).

i. **Instance masks and Opaque/NonOpaque.** `RT_MASK_PRIMARY=1`, `RT_MASK_SHADOW=2`, `RT_MASK_INDIRECT=4`, `RT_MASK_ALL=7` (`gpu_types.h:384-387`); `rt_scene.metal:61-62`: flag bit 0 -> PRIMARY|INDIRECT, bit 1 -> SHADOW. Options: `MATERIAL_FLAG_DOUBLE_SIDED` -> 1 (`:69`); `d.options |= (material.alphaCutoff <= 0.0f && !transmissive) ? 4u : 8u;` (`:76`), 4 = Opaque, 8 = NonOpaque, where `transmissive` = TRANSMISSION feature bit and a valid extension index (`:74-75`). BLAS geometry is `setOpaque(false)` (`acceleration_structures.cpp:298`), so the per-instance option decides; BLEND materials keep alphaCutoff 0 (`gltf_material_extensions.cpp:184`) and are therefore Opaque.

j. **`giIrradiance`.** `inline float3 giIrradiance(float3 point, float3 normal, constant GPUProbeGridParams& p, const device GPUProbeState* states, texture2d<float> irradiance, texture2d<float> moments, bool currentAtlas=false)` (`gi_common.h:51-79`); returns 0 when `p.reset && !currentAtlas`, non-finite input or outside the grid (`:53,57`). Required bindings: grid params (184 B), probe-state buffer, irradiance atlas, moments atlas (`GiPasses::readResources()`, `gi_passes.cpp:186-189`). Non-compute shaders: no graphics entry point calls it; `reflection_probes.metal` (vertex/fragment capture entry points) includes the header chain (see the correction above); all callers are kernels (`ddgi.metal:156,175,192`, `restir_gi.metal:209`, `fog.metal:34`, `reflections.metal:129`, `gi_common.h:182`). `giCacheLookup(point, normal, outgoing, p, cache, thread float3& L)` (`gi_cache_common.h:33-47`) returns `bool` and writes the cached outgoing radiance of a keyed (surface cell x normal bin x direction bin) entry into `L`; it is not an irradiance.

k. **GI defaults and requirements.** `GiMode gi = GiMode::Off` (`launch_options.h:466`); GI needs `--rt on` (`launch_options.cpp:1371-1372`) and a non-legacy `--lighting` (`:1424-1425`); `GiPasses` is built only if `gi != Off` (`engine.cpp:367`); GI also needs the lighting prerequisites (visibility path, `launch_options.cpp:1334-1335`). Default grid `counts{8,4,8}`, 64 rays (`probe_grid.h:13-15`); reduced/Apple9 `{4,3,4}`, <= 32 rays (`gi_passes.cpp:57`).

l. **F13.6 gate and glass clips.** `tools/f13_f14_check.py:28-29`: `THRESHOLDS={"linear_rmse_p95_max":0.06,"linear_rmse_max":0.15,"residual_flicker_mean_max":0.02,"support_ghost_fraction_max":0.25,"recovery_frames_max":4,"recovery_linear_rmse":0.06}` (file unchanged since 00b68a1). Ticket 13 status (`.scratch/f15/issues/13-transmission-and-volume.md:9`): "resolved with carried items (2026-11-16, ... temporal clip: smooth glass PASSES F13.6 under unchanged thresholds ... p95 0.0230 / 0.0236 / 0.0306 vs 0.06, refract-axis control fails as required) and by owner decision the rough-glass temporal ROIs with transmission roughness <= 0.3 are declared OUT of the F13.6 gate for F15 and stay measured as information ...". Final dated entry (`:465-473`, final-tip clip, `tools/f15_clip_check.py --evaluate --group transmission`): "ALL EXPECTATIONS MET"; smooth ior 1.33 / 1.5 / 2.0 p95 0.0230 / 0.0234 / 0.0307 (gate 0.06) PASS; negative-refract-axis 0.1745 / 0.1690 / 0.1445 FAILS as required; rough ROIs (declared, option b) r0.1 0.0889, r0.3 0.0845, r0.6 0.0517, grid 0.0609. Virtual-image reprojection for rough glass remains a named future fix.

m. **Emissive geometry as lights.** `LocalLightScene::rebuild` (`local_light_scene.cpp:7-35`) loops every instance that is VALID, visible (flag bit 0), has a valid mesh and material, is not `MATERIAL_FLAG_UNLIT` and has non-zero emissive, and appends one `DI_LIGHT_TRIANGLE` `GPUSampledLight` plus one `GPUEmissiveSurface` per triangle. It is rebuilt on the CPU every frame in `DirectLightingPasses::prepareFrame` -> `Impl::prepare` (`direct_lighting_passes.cpp:118-119`, `:302`) and at load (`:91`, `:301`); the revision hash is `local_light_scene.cpp:37-53`. The GPU "World emissive lights" pass refreshes world positions (`light_cluster.metal:21-76`). Per-pixel cap: `lightShadeBudget() = 128` (`light_budget.h:34`), applied by `lightBudgetCount` with stratified sampling in the clustered fallback only (`light_cluster.metal:171,225`); the fix is documented in `docs/implementation/F13-F14-CLOSURE-2026-11-12.md:125`.
