# Code map 1: materials, loader, scene data, pipeline permutations (raw input)

Status: raw subagent report, read-only sweep on the F15 tip (`00b68a1`),
2026-11-16. Not yet verified line by line by the planner: every `file:line` is
rechecked when it is cited in the audit, and again after the F15 merge.
Nothing was built or run.

## 1. glTF loader (`src/scene/gltf_loader.cpp`, `src/scene/gltf_material_extensions.cpp/.h`)

**alphaMode**
- No alpha-mode enum or field exists anywhere. The mode only survives as
  `alphaCutoff`.
- `gltf_material_extensions.cpp:184`: `b.alphaCutoff = material.alphaMode ==
  "MASK" ? static_cast<float>(material.alphaCutoff) : 0.0f;` OPAQUE and BLEND
  both become cutoff 0; a MASK material authored with cutoff 0 is
  indistinguishable from OPAQUE.
- `gltf_loader.cpp:523-527`: `mc.alphaCutoff = base.alphaCutoff;` then `if
  (material.alphaMode == "BLEND") { LOG_WARN("glTF BLEND material rendered opaque
  until F16 transparency is implemented"); }`. The only place BLEND is read,
  straight from the tinygltf material; once per material (`materialCache_`,
  `:489-493`); the message has no material name.
- `gltf_loader.cpp:548-549`: `gpu.alphaCutoff`, `gpu.flags = (doubleSided ?
  MATERIAL_FLAG_DOUBLE_SIDED : 0u) | (unlit ? MATERIAL_FLAG_UNLIT : 0u)`;
  `:552` `gpuScene_.addMaterial(gpu, parsed.description, material.name, support)`.
- glTF entities reference library materials through
  `MeshInstanceComponent::materialIndex` (`gltf_loader.cpp:271,290`); they get no
  `MaterialComponent`.

**doubleSided**: `gltf_material_extensions.cpp:185`, `gltf_loader.cpp:528`.

**Base-colour alpha**: factor `gltf_material_extensions.cpp:169-170`, texture
slot `:173`; copied to `GPUMaterial::baseColor[3]` at `gltf_loader.cpp:535`.
Alpha is used only for the alpha test and the reactive mask.

**Vertex colour (COLOR_0) alpha**: `readColor0` `gltf_loader.cpp:57-91` (VEC3 gets
alpha 1; float / unorm8 / unorm16); read at `:378-386`; stored by
`GpuScene::uploadMesh(..., colors)` (`gltf_loader.cpp:465`, `gpu_scene.cpp:35-38`);
the stream exists only once some mesh has COLOR_0 (`gpu_scene.h:47-50`). Alpha
multiplies base alpha, including the test: `material_shading.h:750`.

**KHR_materials_transmission**: `gltf_material_extensions.cpp:277-283`
(`TransmissionBlock`).
**KHR_materials_volume**: `:285-293` (thicknessFactor, attenuationColor,
attenuationDistance, thicknessTexture).
**KHR_materials_ior**: `:218-233`, into `SpecularBlock::ior` (feature SpecularIor,
bit 0), not the transmission block.
**KHR_materials_diffuse_transmission**: `:341-352`, mapped onto `SubsurfaceBlock`
(thin mode); the draft `KHR_materials_scatter` wins over it (`:295-340`).
**KHR_materials_dispersion**: not parsed (absent from `kMaterialExtensions`,
`:32-35`); when in `extensionsRequired` the asset is refused
(`unsupportedRequiredExtensions`, `:398-419`). Tests relying on this:
`tests/test_gltf_loader.cpp:534-546`, `tests/test_gltf_materials.cpp:427-429, 603,
613-618, 626, 641`.
**Extension gating**: `isExtensionRendered` `:380-396` (`currentSupportTable()`).

**F16 mentions in this area**: `src/scene/gltf_loader.cpp:526`;
`tests/test_gltf_loader.cpp:534` ("dispersion is F16");
`tools/test_f15_corpus.py:14` (log fixture quoting the warning at a stale line
433; the regex matches the file name only, `tools/f15_corpus.py:177`;
`tools/test_f15_corpus.py:33` asserts "BLEND" appears in `loader_messages`);
`tools/f15_corpus_notes.json:13`, `:195`.

## 2. CPU material description (`src/renderer/material_description.h`)

- `MATERIAL_DESCRIPTION_VERSION = 1` (`:28`), `MATERIAL_LAYER_MAX = 4` (`:29`).
- `BaseMaterial` (`:78-97`): baseColor[4], metallic, roughness, normalScale,
  occlusionStrength, emissive[3], `alphaCutoff` (`:85`, 0 = no alpha test),
  `doubleSided` (`:86`), `unlit` (`:90`), five texture slots. No alphaMode, blend
  or transparency field.
- `SpecularBlock` (`:101-107`), `TransmissionBlock` (`:147-150`: factor, texture
  R), `VolumeBlock` (`:154-159`: thickness in mesh-local units,
  attenuationColor[3], attenuationDistance +inf default, thicknessTexture G),
  `SubsurfaceBlock` (`:180-193`), `ScatterDraftParams` (`:172-176`).
- `MaterialDescription` (`:226-239`): `base` plus optional blocks.
- Layer rules (`:204-211`): a layer's transmission and volume are not blendable
  (`layerUnblendableMask`, `:293`); SceneStore drops them with a warning
  (`scene_store.cpp:363-371`).
- `MaterialFeature` (`:251-261`): SpecularIor 0, Clearcoat 1, Sheen 2,
  Anisotropy 3, Iridescence 4, Transmission 5, Volume 6, Subsurface 7, Layers 8;
  `MATERIAL_FEATURE_COUNT = 9` (`:262`); static_assert against the GPU constants
  (`:265-275`).
- `featureMask()` / `featureActive()` (`:283-287`); `validate()` `:307` (volume
  requires transmission or subsurface).
- File I/O `material_description_io.cpp:184-198` (`alphaCutoff`, `doubleSided`
  at `:191-192`; no alpha-mode key).

**Material flags word** `GPUMaterial::flags` (`gpu_types.h:120`): bit 0
`MATERIAL_FLAG_DOUBLE_SIDED` (`:60`), bit 1 `MATERIAL_FLAG_TEXTURE_TRANSFORM`
(`:63`), bit 2 `MATERIAL_FLAG_UNLIT` (`:70`), bit 3
`MATERIAL_FLAG_LAYER_TRANSFORM` (`:67`), disjointness static_assert (`:73-75`);
bits 8..16 feature bits (`MATERIAL_FEATURE_SHIFT = 8`, `:83-94`; transmission =
flags bit 13). **Free: bits 4-7 and 17-31.** No alpha-test bit (alpha test is
`alphaCutoff > 0`), no separate transmissive bit.

Helpers: `material_extension_pack.h:28,52,55`. Support table
`material_support.h:37-46`; transmission and volume declared Approximated at
`material_support.cpp:130-159`.

## 3. `src/renderer/gpu_types.h`

- `GPUInstance` (`:37-44`, 80 B): modelMatrix[16], meshIndex, materialIndex,
  flags, generation; no padding. Flags bits 0-2 mirror `MeshInstanceComponent`
  (`:46-47`), `INSTANCE_FLAG_MIRRORED = 1u<<3` (`:50`), `INSTANCE_FLAG_VALID =
  1u<<4` (`:53`). **Free: bits 5-31.** `MeshInstanceComponent::flags` is OR-ed in
  unfiltered (`scene_store.cpp:767`).
- `GPUMaterial` (`:107-124`, static_assert 80 B): 20 words, no padding.
  `MATERIAL_EXTENSION_INVALID` (`:102`), `MATERIAL_EXT_RECORDS = 4` (`:105`),
  host-only union markers `FEATURE_UNION_TEXTURE_TRANSFORM = 1u<<31` (`:98`),
  `FEATURE_UNION_VERTEX_COLOR = 1u<<30` (`:100`).
- Extension records (80 B each): `GPUMaterialExt0` (`:138-156`, 1 spare word),
  `GPUMaterialExt1` (`:159-177`: anisotropy, iridescence, transmissionFactor,
  transmissionTex, volumeThickness, volumeThicknessTex, attenuationColor[3],
  attenuationDistance; 3 spare words), `GPUMaterialExt2` (`:180-192`, subsurface,
  7 spare words), `GPUMaterialExt3` (`:198-208`, layer stack, none spare).
  `GPUTextureTransformRecord` (`:252-257`), `GPUMaterialExtRecord` (`:260-263`).
  A group exists only when the feature mask is non-zero
  (`scene_store.cpp:373-376`): a plain BLEND material has no extension group.
- `GPULobeGuide` (`:307-329`, 80 B, `reserved` at word 19);
  `LOBE_GUIDE_RESOLVED_FEATURES` (`:303-305`).
- RT: `RT_MASK_*` (`:384-387`), `RT_PROBE_*` (`:392-399`), `RT_TRANSMITTANCE_*`
  (`:401-402`), `RT_MESH_ALPHA = 1u` (`:403`, never referenced),
  `GPURtInstanceDesc` (`:405-410`, 72 B), `GPURtMesh` (`:412-417`), `GPURtParams`
  (`:419-424`), `GPURtCounters` (`:450-454`).
- `GPULight` (`:460-472`, 64 B), `FrameConstants` (`:475-515`, 192 B;
  `materialExtensions` `:496`, `vertexColors` `:510`), `GPUDeltaRecord`
  (`:535-540`, 96 B, `payload[20]`: every synced record must be exactly 80 B,
  `scene_store.cpp:1019`), `SCENE_CULL_CLASSES = 3` (`:530`), `GPUDrawBucket`
  (`:570-580`), `GPUMeshInfo` (`:371-380`, `pad[3]` free).
- Visibility ID: R32Uint `((cluster << 7) | triangle) + 1`,
  `VISIBILITY_TRIANGLE_BITS = 7`, `VISIBILITY_CLUSTER_LIMIT = 2^25-1`
  (`visibility_math.h:7-24`); texture "Visibility IDs" `mesh_renderer.cpp:488`.
  `GPUVisibilityParams` (`visibility_layout.h:23-32`, 144 B),
  `GPUShadingHistory` (`:5-9`), `VISIBILITY_FEATURE_CLASSES = 16`,
  `VISIBILITY_BIN_CLASS / _OVERFLOW` (`:18-21`). `GPUResolveLightingParams`
  (`gpu_types.h:915-920`). Forward MRT outputs `shaders/forward.metal:36-75`.
- **`GPUDISurface`** (`gpu_types.h:1008-1020`, 96 B): position[3], depth,
  geometricNormal[3], roughness, shadingNormal[3], metallic, albedo[3],
  materialRevision, viewDirection[3], instanceSlot, instanceGeneration, valid,
  pad[2] (both used: pad[0] = material occlusion, pad[1] = packed emission,
  `:1016-1017`). **No free word.** `GPUDIParams` (`:1022-1038`), `DI_*` flags
  with a disjointness static_assert (`:927-960`).

## 4. SceneStore and ECS

- Components (`src/scene/components.h`): Transform (`:11`), Hierarchy (`:28`),
  Motion (`:37`), MeshInstance (`:45`), Material (`:59-79`: alphaCutoff `:71`,
  doubleSided `:72`, `MaterialDescriptionPtr extension` `:78`), Light
  (`:87-95`), Camera (`:97-102`). Change lists `scene/ecs.h:31-39`,
  `markChanged` `:99, 272-273`.
- SceneStore (`scene_store.h:113-215`, design comment `:18-77`) reads Transform,
  MeshInstance, Material, Hierarchy and Motion only (`scene_store.cpp:116-120,
  1096-1100`); lights are not read. `applyMaterial` `:359-397`; `setMaterial`
  `:341-353` maintains `emissiveCount_`, `featureCount_` (`:335-339`),
  `ttCount_` (the pattern for a per-scene "has X" query). `toGPUMaterial`
  `scene_extract.cpp:13-37`. Deltas `deltas()` `:1011-1024` (full copy when
  `dirty*8 > size`, capacity change or `fullAll_`), applied in `finish()`
  `:1031-1035`; GPU kernel `scene_scatter` (`shaders/gpu_scene.metal:61`).
  Library edits: `GpuScene::setMaterialDescription` (`gpu_scene.cpp:171`), picked
  up at `scene_store.cpp:1115-1135`; a double-sided flip triggers a full rebuild
  (`:1117-1118`). Queries: `featureUnion()` (`scene_store.cpp:1497-1502`),
  `pipelineFeatureUnion()`, `hasEmissive()`, `textureTransformInUse()`,
  `vertexColorInUse()`, `volumetricSubsurface()` (`scene_store.h:162-178`).
- Cull class: `scene_store.cpp:563-576` (`doubleSided ? None : (neg ?
  BackMirrored : Back)`), `makeKey(cls, mesh)` (`:26`), enum
  `scene_extract.h:15-20`, legacy `scene_extract.cpp:132-135`.
- Lights are not delta-synced: `extractLights` (`scene_extract.cpp:40-76`)
  rebuilds the whole vector every frame (`engine.cpp:1514`), uploaded through
  the frame upload ring (`platform/metal/scene_renderer.cpp:205, 233-237`, bound
  `:345`). DI: `LocalLightScene::rebuild` (`renderer/local_light_scene.cpp:7-54`)
  every frame (`direct_lighting_passes.cpp:114`); emitter positions moved on the
  GPU by `light_emissive_update` (`direct_lighting_passes.cpp:250`).

## 5. How MASK geometry is routed (every site where `alphaCutoff > 0` picks a path)

- **Forward path (the default render path)**: no separate bucket or pipeline;
  the alpha test is in the shading fragment (`material_shading.h:745-754`,
  `forward_plain.inc:69-70`, `forward_surface.inc:86-88, 115-117, 148-149,
  191-192, 218`). Meshlet forward `meshlet_object` = `meshletObject<0u>`
  (`meshlet.metal:408-419`).
- **Visibility path (opt-in)**: object shader split per candidate
  (`meshlet.metal:366-367`: `masked`, `materialPass = Pass == 0u || (Pass == 2u ?
  masked : !masked)`); entry points `visibility_object_opaque` (`:421-432`),
  `visibility_object_alpha` (`:434-445`); fragments `visibility_opaque_fs`
  (`:927`), `visibility_alpha_fs` / `_lit_fs` / `_tt_fs` / `_lit_tt_fs`
  (`:940-1019`), `_vc` twins (`:1067-1146`); pipelines
  `MeshRenderer::visibilityRasterDesc` (`mesh_renderer.cpp:78-86`, requested
  `:103-104`); passes "Visibility alpha A/B" (`addAlpha`, `:508-527`, called at
  `:527`, `:563`). The resolve calls `shadeSurface(..., false, ...)` (no alpha
  test, `visibility_resolve.metal:183, 507`).
- **Reactive mask**: 0.75 for alpha-masked or transmissive
  (`visibility_resolve.metal:212-216`, `forward_surface.inc:160, 203`); adaptive
  shading needs `alphaCutoff == 0` for a coarse rate (`visibility_resolve.metal:322`).
- **CSM**: one caster pipeline, run-time `if(m.alphaCutoff>0)`
  (`shadows.metal:203-212`, `_vc` `:272-277`; pipelines `shadow_passes.cpp:126,128`);
  static cache `shadow_cache.metal:97-102, 153-159` (`shadow_passes.cpp:137,139`);
  `shadowCasterTransmissive(flags, extensionIndex, alphaCutoff)`
  (`renderer/shadow_math.h:77-79`, false for alpha-masked), used at
  `shadow_passes.cpp:256-262`, `shadows.metal:152`, `shadow_cache.metal:41`,
  `shadow_receiver_own.h:18`; transmittance-map pipelines
  `shadow_passes.cpp:304-311`.
- **RT**: instance opacity per instance in `rt_scene.metal:69-76` (`d.options |=
  (material.alphaCutoff <= 0.0f && !transmissive) ? 4u : 8u;`); BLAS geometry
  always `setOpaque(false)` (`acceleration_structures.cpp:298`); one
  intersection-function-table slot (`rt_common.h:111-113`,
  `acceleration_structures.cpp:149, 572-575`); `rt_alpha_generic`
  (`rt_intersections.metal:115-163`, transmissive accumulation for
  `RT_PROBE_SHADOW_TRANSMITTED`; masked test `rtAlphaMaskedTest` `:65-113`),
  `rt_alpha_lite` (`:165-196`); RT validation `rt_visibility.metal:40, 75`, CPU
  check `rt_check.cpp:102-139`; RT proxy protects MASK and emissive meshes
  (`rt_proxy.cpp:366`, `engine.cpp:1522-1538`).
- **DI / emitters**: alpha-masked emitter has zero radiance where cut out
  (`restir_common.h:131-144`, `light_sampling.cpp:194-207`).
- **Probes**: capture discards (`reflection_probes.metal:44, 97`).
- **Layer stacks**: coverage only when `alphaCutoff > 0` (`layer_resolve.h:198`).

## 6. Function constants and permutations

Declarations: `shaders/variants.def:31-69`; generator
`tools/variant_gen/variant_gen.cpp:200-289` (C++ `gen::k<Name>ConstantIndex`,
MSL `FC_<NAME>`, `k<Name>`, `k<Name>Specialised`); for reserved constants an
undefined value means `k<Name> = 0` (generator `:277`, `variants.def:22-26`).

| Idx | Name | Declared | C++ use | MSL use | Undefined means |
|---|---|---|---|---|---|
| 0 | LIGHT_TYPES (axis) | variants.def:31 | — | — | generic value 7 |
| 1 | EMISSIVE (axis) | variants.def:32 | — | — | true |
| 2 | DEBUG_MODE (axis) | variants.def:33 | — | — | runtime (FrameConstants::debugMode) |
| 21 | FC_RESOLVE_CLASS | not in variants.def | literal 21, `visibility_renderer.cpp:74, 229` | `material_shading.h:19-20` | 4 (generic reference) |
| 22 | MATERIAL_FEATURES | variants.def:43 | `forward_variants.cpp:75, 96-107`; `class_gen.cpp:238` | `kMaterialFeatures` | 0 (no lobes) |
| 23 | SSS_OUTPUT | variants.def:48 | `visibility_renderer.cpp:39` (static_assert `:44`) | `material_shading.h:22-24` | 0 |
| 24 | RESOLVE_BIN | variants.def:55 | `visibility_renderer.cpp:113` | — | 0 |
| 25 | SPECULAR_MS | variants.def:69 | auto-added by `PipelineCache::request` (`pipeline_cache.cpp:420-447`) | `material_shading.h:31` | 0 |
| 26 | TEXTURE_TRANSFORM | variants.def:60 | `forward_variants.cpp:109-120` | — | 0 |
| 27 | VERTEX_COLOR | variants.def:65 | `forward_variants.cpp:123-166` (renames to `_vc` twins) | `vertex_color.h:5` | 0 |
| 31 | SALT | variants.def:35 | `forward_variants.cpp:73, 193` | `forward_plain.inc:61` | — |
| 40 | FC_DENOISE_SIGNAL | not in variants.def | `denoise_passes.cpp:85, 93, 119` | `denoise.metal:26-27` | 0xffffffff |

`shaders/scenario.metal:25-26` reuses indices 0 and 1 in a separate synthetic
module. **Free indices: 3-20 and 28-30.**

F15.2 feature classes: `shaders/material_classes.def` (budgets `archived 64`,
`active 16`, `:15-16`); generator `tools/variant_gen/class_gen.cpp`; runtime
table `buildMaterialClassTable` (`renderer/material_class_table.h:22-56`, built
at `visibility_renderer.cpp:256`; bins only when `binning_ && featureUnion != 0`,
`:251`); scene union `SceneStore::featureUnion` (`scene_store.cpp:1497`),
consumers `scene_renderer.cpp:365`, `mesh_renderer.cpp:387`; serving
`FeaturePipelines` (`platform/metal/feature_pipelines.h:36-58, 63-68, 75-85`),
`TransmissionPipelines` (`:97-112`).

`pipe::PipelineDesc` (`src/pipeline/pipeline_desc.h:62-96`): `kind` (Render /
Compute / Mesh / Tile, `:26`), `functions[3]`, `linkedFunctions`, `mesh` limits,
`constants[8]` (`MAX_FUNCTION_CONSTANTS = 8`, `:38`; overflow asserts and is
silently dropped in release, `pipeline_desc.cpp:12-17`), `color[8]`,
`indirectCommandBuffers`; `ColorOutput` (`:43-50`: format, unspecialized, blend
`Disabled` / `AlphaOver` / `TransmittanceMap`, writeMask). Metal translation
`pipeline_cache.cpp:120-160`; key `pipeline_key.cpp:105`.
`PipelineCache::request` `pipeline_cache.h:91`, `pipeline_cache.cpp:449`.

`shaders/pipelines.mtl4-json` (80 015 lines at `00b68a1`), built by
`cmake/PipelineArchive.cmake`. Full re-harvest `tools/harvest_pipelines.sh`;
stale detection `tests/test_pipeline_script.cpp`. Targeted update
(`tools/filter_pipeline_harvest.py:1-16`): run with `--harvest-pipelines RAW`,
filter with `--constant N --skip-present shaders/pipelines.mtl4-json --output
KEPT`, merge with `tools/merge_pipeline_harvests.py`, `jq -S`. Class pipelines:
`tools/material_class_archive.py check|update`, fed by
`tools/f15_permutations.py harvest`; also `tools/exact_module_archive.py`,
`tools/f15_layers_archive.py`. References ADR-0003 `:60-61`.

## 7. Existing blended / transparent rendering

Fixed-function blending (three users of `ColorOutput::Blend`): ImGui `AlphaOver`
(`src/imgui/imgui_renderer.cpp:90, 94`); debug overlay composite `AlphaOver`
(`platform/metal/debug_overlays.cpp:78`); CSM transmittance map
`TransmittanceMap` (RGB additive, alpha max, RGBA32Float; `shadow_passes.cpp:306-310`,
blend state `pipeline_cache.cpp:149-158`, semantics `shadow_math.h:68-79`), the
only blended pipeline over scene geometry.

Programmable blending, ROG, tile shaders: `overdraw_fs` reads `[[color(0)]]`
(`overlay.metal:58-63`); synthetic scenario passes (`scenario.metal:168-179`; the
OPT-1 synthetic graph has a "Transparents" pass, `rendergraph/scenario.cpp:385-390`,
not real rendering); lobe-guide write `raster_order_group(0)`
(`forward_surface.inc:261`); tile pipeline `visibility_tile` with an imageblock
(`visibility_resolve.metal:373-395`, `visibility_renderer.cpp:66-71, 243-248`).

Not present: particles, decals, any forward-blended pass or OIT. MetalFX
transparency overlay explicitly disabled (`metalfx_denoise.cpp:193, 567`).

## Surprises

1. **BLEND is lost at parse time.** A blend flag must be added end to end:
   description, I/O, `toGPUMaterial`, `GpuScene::setMaterialDescription`, and
   SceneStore's rebuild trigger (today only double-sided flips).
2. **The visibility path is opt-in** (`launch_options.h:516`: `bool visibility =
   false, materialBinning = false;`). The forward path is the default and splits
   nothing for MASK.
3. **The constant slots can be full.** A forward pipeline can already carry 3
   axes + SALT + 22 + 26 + 27 + 25 = 8 constants; a ninth is silently dropped in
   release builds.
4. **The constant index space is wider than `variants.def` says** (21 and 40
   declared elsewhere; 0 and 1 reused in `scenario.metal`).
5. **No free space in `GPUMaterial` or `GPUDISurface`.** Free material flag bits
   are 4-7 and 17-31. Extension records exist only for materials with an active
   feature.
6. **Lights are not delta-synced**: there is no existing "non-mesh entity → GPU
   through SceneStore" pattern for emitters and decals to imitate.
7. **RT opacity is per instance**, decided on the GPU each build
   (`rt_scene.metal:76`), with one generic intersection function;
   `RT_MESH_ALPHA` is dead code.
8. **Transmission is already rendered as an opaque surface** with ray-traced
   refraction, with its own CSM transmittance pipelines and reactive handling;
   alpha-masked + transmissive has special rules
   (`rt_intersections.metal:152-161`).
9. **`KHR_materials_diffuse_transmission` is subsurface**, IOR lives in
   `SpecularBlock`, dispersion is unknown to the loader and tests assert the
   refusal.
10. **Tests and notes depend on the warning text**
    (`tools/test_f15_corpus.py:14,33`, `tools/f15_corpus_notes.json`). Every
    alpha-test entry point has a `_vc` twin (`forward_variants.cpp:125-152`): a
    new alpha or blend fragment needs one too.
11. **Groundwork exists**: Tile pipeline kind with an imageblock,
    `raster_order_group` in production, programmable blending in the overlay.
