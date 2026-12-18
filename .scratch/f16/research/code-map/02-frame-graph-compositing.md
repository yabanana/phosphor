# Code map 2: frame graph and compositing (raw input)

Status: subagent sweep, every citation re-verified against origin/main 06750122 on 2026-11-18 (items that could not be verified are marked UNVERIFIED inline).
Nothing was built or run. Items marked "inferred" were not verified at runtime.

## 0. Which path is "default"

- With no flags the app runs the **indexed forward path**: `geometryPath =
  Indexed` (`src/core/launch_options.h:373`), `visibility = false` (`:519`),
  `post = false` (`:531`), `rtEnabled = false` (`:385`). One raster pass
  "Forward" writes the **drawable** (BGRA8Srgb) with a transient `Depth` (D32F);
  no HDR target (`src/app/engine.cpp:2451-2480`).
- Any F10+ lighting flag, atmosphere / fog / clouds or MetalFX denoise forces
  `post = true`, which forces `visibility = true` (`launch_options.cpp:1306-1308`);
  `visibility` forces `geometryPath = Mesh` (`:1326`). Lighting requires the
  visibility path with the generic / binned compute resolve and rejects
  `--tile-resolve` and `--adaptive-shading` (`:1333-1335`). RT sun, non-legacy DI
  and GI need `--rt on` (`:1371-1373`).
- Module construction: `engine.cpp:252-417` (mesh_ `:266`, visibility_ `:269`,
  post_ `:294`, rt_ `:340`, shadows_ `:363-364` created for any lighting flag
  even with `--shadows off`, directLighting_ `:365-366`, gi_ `:367`,
  reflections_ `:368-369`, atmosphere_ `:370-371`, denoised_ `:372-389`).

## 1. Graph declaration

`buildFrameGraph` `engine.cpp:2527-2651`; passes are declared in
`declareFrameGraph` (`engine.cpp:2372-2525`, called at `:2550`, again at `:2561`
when a plan is rejected); compile `:2600`; `graphReport_` `:2620-2637`.
R = raster, C = compute, B = blit, X = external. Order = stable Kahn sort on the
declaration index (`render_graph.cpp:487-540`).

### Visibility + lighting path, in declaration order

a. Debug probes (`engine.cpp:2392`, `engine.cpp:2393`).

b. Scene passes (`engine.cpp:2400`; `scene_renderer.cpp:398-430`): "Scene update"
C `:398`, "Scene transforms" C `:407`, "Instance cull" C `:418`, "Meshlet
candidates" C (`mesh_renderer.cpp:441`), "Draw build" C `:427` (F5 ICB, gated by
the meshlet overflow word, `mesh_renderer.cpp:350-351`).

c. RT when `rt_ && rt_->active()` (`engine.cpp:2406`;
`acceleration_structures.cpp:714+`): "RT vertex update" B `:735`, "RT BLAS
maintenance" C `:765`, "RT instances" C `:805`, "RT TLAS" C `:820`, diagnostics
`:847`, `:870-949`.

d. Geometry (`engine.cpp:2410`; `mesh_renderer.cpp:453-627`). Targets allocated at
**renderBackingWidth/Height = max(output, render)** (`engine.cpp:1608-1609`).
"Visibility opaque A" R `mesh_renderer.cpp:477-507` (creates "Depth" D32F `:486` cleared to 0,
"Visibility IDs" R32Uint `:488`), "Visibility alpha A" R `:511-525`; with
two-phase culling (default, `launch_options.h:374`): "Hi-Z A" C `mesh_renderer.cpp:529`, "Meshlet
B" C `:541`, "Visibility opaque B" R `:549`, "Visibility alpha B" R, "Hi-Z
final" C `:564`. "Forward B" (`meshlet_layout.h:138`) is only the phase-B pass
name of the non-visibility mesh path, not an overflow path.

e. Shadows (`engine.cpp:2413`; `shadow_passes.cpp:567-650`): "Shadow receiver
clear" C `:579`, "Pre-resolve geometric guides" C `:583` ("Receiver world
position" RGBA32F, "Receiver geometric normal" RGBA16F, GPUShadowSurface),
**"Indexed overflow receiver prepass" R `:594`**, "Indexed receiver pack" C
`:598`, "CSM caster selection" C `:611`, static-cache set (`:506-564`) or "CSM
cascade 0..3" R `:616`, "CSM transmittance 0..3" R `:620` (`setStandalone`
`:626`, only while `hasTransmissive`), "Solar RT visibility" | "CSM PCSS
visibility" C `:630`, "Solar temporal moments" C `:640`, "Solar spatial filter"
C `:644`, "Solar contact detail" C `:647`, "Lighting zero fallback" C `:649`.

f. Direct lighting (`engine.cpp:2414`; `direct_lighting_passes.cpp:237-296`):
"World emissive lights" C `:255`, "Pre-resolve material lighting guides" C
`:256` (`material_lighting_guides`: "DI surfaces" GPUDISurface buffer,
"Pre-resolve pixel motion" RG32F, Indexed DI fallback textures, lobe guide),
**"Indexed overflow material receivers" R `:258`**, "Indexed DI receiver pack" C
`:260`, "DI numerical errors clear" C `:270`, early return on
`emptyLocalLighting` (`:272`), ReSTIR "DI candidates / temporal / spatial" C
`:281-283` or "3D light clusters" C `:285`, "Local ReSTIR RT shading" | "Local
brute-force RT shading" | "Local clustered RT shading" C `:288` ("Local direct
radiance" RGBA32F), "DI history snapshot" B `:295`.

g. GI (`engine.cpp:2415`; `gi_passes.cpp:132-162`): DDGI trace / classify /
atlases, "Bounded radiance cache update", GI candidates / temporal / spatial,
"DDGI indirect irradiance" | "GI reservoir irradiance", "GI back irradiance",
"GI history snapshot" B. `engine.cpp:2416` hands sun mask, direct and GI
textures to the resolve (`setLightingTextures`).

h. Material resolve (`engine.cpp:2418`; `visibility_renderer.cpp:448-782`): tile
path "On-tile material resolve" R `:472` (`tileResolve_`, incompatible with
lighting) or compute path "Visibility clear" C `:496` (six outputs at backing
size), "Material classification" C `:516`, "Subsurface clear" C `:536`,
**"Material resolve" C `:556`** (per-class indirect dispatches `:583-612`).
**"Visibility overflow fallback" R `:615-633`, always added**: all six resolve
outputs as colour attachments 0..5 (+ SSS) and depth, Preserve, indexed ICB with
`forward_surface_lit_fs` / `forward_surface_fs`; the ICB is empty unless meshlet
candidates overflowed (the F13.1 precedent). Then "Subsurface RT walk" C `:643` +
"Subsurface walk accumulation" C `:695`, or "Subsurface diffusion" C `:748`.

i. Reflections when `graphKey_.reflectionReady` (`engine.cpp:2419`;
`reflection_passes.cpp:359-487`): probe passes (`:328-354`), "F13 positive RAW
pre-reflection lighting" C `:388` (SSR source), "F13 reflection samples" C
`:411` / "sample N" `:435`, "F13 world-radius RTAO|GTAO" `:454`, custom denoiser
(`denoise_passes.cpp:185-281`), **"F13 single-count positive lighting composite"
C `reflection_passes.cpp:477`** ("F13 composed linear HDR" RGBA32F, backing size).

j. Atmosphere (`engine.cpp:2420`; `atmosphere_passes.cpp:356-425`): LUTs
`:367-371`, "Physical sky and aerial perspective" C `:374`, clouds `:384-407`
(**"Cloud depth-aware physical composition" C `:403`**), fog `:408-425`
(**"Near-volume physical fog composition" C `:424`**).

k. MetalFX denoised when `denoised_ && ready()` (`engine.cpp:2424-2430`;
`metalfx_denoise.cpp:496-530`): "Denoised roughness channel" C, guide pack,
**"MetalFX temporal denoised HDR" X**, "MetalFX physical radiance restore" C
(output resolution).

l. Linear capture (`engine.cpp:2435`).

m. Post (`engine.cpp:2442`; `post_processor.cpp:503-617`): "Histogram clear" C
`:525`, "Luminance histogram" C `:535`, "Exposure" C `:552`, "Temporal
reconstruction" X `:568` (unless the MetalFX-denoised output replaces it,
`:567`), "Display tone map" R `:582` (Drawable, Clear). Without post_:
"Visibility present" R (`visibility_renderer.cpp:828`).

n. Tail: checks, "Adaptive shading history" C, **"Previous pose snapshot" B**
(`visibility_renderer.cpp:806`, always), reference snapshot `engine.cpp:2482`, "RT
present" R `:2486`, **"ImGui overlay" R** `:2489-2499`, capture `:2504-2523`.

### Specific items

- **All lighting is compute.** DI, GI and sun visibility run before the resolve
  on pre-resolve guides; "Material resolve" composes sun, emission and DI/GI
  unless reflections are ready, in which case it writes a residual
  (`visibility_renderer.cpp:35-37`) and the reflection composite adds
  DI/GI/specular/AO. Resolve flags `engine.cpp:1830-1835`.
- **Motion vectors**: "Motion pixels" RG16F from the resolve
  (`visibility_resolve.metal:195-208`) and the overflow fallback; render pixels,
  previous minus current, unjittered (`temporal_motion.h:14-22`). A second set,
  "Pre-resolve pixel motion" RG32F, feeds DI/GI/denoisers/MetalFX denoised.
- **HDR chain** (`visibility_->color()`): "Linear HDR" (RGBA32F with lighting,
  RGBA16F otherwise; `visibility_renderer.cpp:31-38`, `:45-46`) → "Subsurface
  linear HDR" → "F13 composed linear HDR" RGBA32F, all backing size → "Physical
  atmosphere RGBA32 HDR", "Cloud physical RGBA32 HDR", "Fog physical RGBA32 HDR"
  at **render size** (`atmosphere_passes.cpp:374/403/424`, `:262/:302`).

## 2. Where a transparent pass would sit (facts only)

- Last lit HDR before the upscaler: whatever `visibility_->color()` is when
  `post_->addToGraph` reads it (`post_processor.cpp:506`): fog, else clouds, else
  atmosphere, else the reflection composite, else subsurface, else "Linear HDR".
- After the upscaler: "Reconstructed HDR" at output size
  (`post_processor.cpp:523-524`, `:182`) or the MetalFX-denoised
  "RestoredOutput"; then "Display tone map" writes the drawable.
- Composite order: reflection composite → sky + aerial perspective
  (`atmosphere_apply`) → clouds (`clouds_apply`) → fog (`fog_apply`), each its
  own compute pass reading the previous HDR version and `visibility_->depth()`;
  clouds are the far medium, fog is composed over cloud + scene
  (`atmosphere_passes.cpp:375-376`).
- Depth: the only scene depth is "Depth" D32F reverse-Z
  (`mesh_renderer.cpp:486`), backing size with active region render size;
  versions written by the visibility passes, the shadow receiver prepass and the
  overflow fallback (`shadows_->depth()`, `shadow_passes.h:49`). Sampled by Hi-Z,
  resolve, atmosphere / cloud / fog, histogram and MetalFX. **No depth at output
  resolution after the upscale.**

## 3. Fusion, tile usage, barriers, conditional passes, graph key

- Fusion: `tbdr_passes.h:7-33`, `canJoin` `tbdr_passes.cpp:114-151` (standalone
  `:115`, tile sizes `:116-117`, size and sample count `:118`, slots and one
  depth `:119-130`, no shader read of something the group wrote `:131-139`, no
  write of something read outside an attachment and no mid-group Clear
  `:140-149`). Load/store `:179-260`. Memoryless: transient used only as an
  attachment inside one group without Load/Store (`tbdr_passes.h:27-28`,
  `metal_graph_executor.cpp:386-395`).
- Render pass descriptor `metal_graph_executor.cpp:399-437`
  (`setTileWidth/Height` `:403-406`). **Nothing sets `imageblockSampleLength` or
  threadgroup memory in `src/`.** Raster loop `:679-700`; external passes get an
  isolated encoder with a fence (`:701-745`); async or external makes the frame
  `segmented_` (`:308`).
- Tile shaders today: only "On-tile material resolve"
  (`visibility_renderer.cpp:472-494`): `readColor(visibility, 0, StageTile)`,
  `setTileSize(16,16)`, `dispatchThreadsPerTile`; kernel `visibility_tile` with
  the implicit imageblock `VisibilityTile{uint id [[color(0)]]}`
  (`visibility_resolve.metal:373-405`); pipeline kind Tile
  `pipeline_cache.cpp:164-175`; test `tests/test_tbdr_passes.cpp:518`.
- `raster_order_group`: once, on a device buffer in
  `forward_di_receiver_guide_fs` (`shaders/forward_surface.inc:261`), negative
  control `--debug-lobe-guide-no-rog`. `PassBuilder::readColor`
  `render_graph.h:267-271`.
- Barrier rules: `barrier_plan.h:9-85` (tile notes `:77-81`),
  `barrier_plan.cpp:65-75` (`rasterUnsupportedBefore = Tile` promoted to geometry
  stages; `unsupportedAfter = Tile` promoted to Fragment;
  `rasterForbiddenEncoderAfter = Fragment|Tile`, a violation is a compile error
  `:189-197`; same render group gets no barrier `:175`; attachments default to
  Fragment `:14-17`).
- "May record nothing": no flag; the executor always opens the encoder
  (`metal_graph_executor.cpp:684-699`) and the callback may return early ("Hi-Z
  view" `mesh_renderer.cpp:589`; the overflow fallback draws an ICB that is
  usually empty). Counter-example: "Frame capture" always copies because an
  empty encoder can be dropped and break timestamps (`engine.cpp:2517-2518`).
  Culling keeps a pass with a side effect, a final ImportOutput version or a
  live reader (`render_graph.cpp:423-448`).
- Conditional passes: `if (...) addPass` plus a module version in the graph key
  (`engine.cpp:2489` ui; `visibility_renderer.cpp:515`, `:534`;
  `shadow_passes.cpp:620` with the flip at `:289` bumping `graphVersion`, comment
  `:282-285` "absent from the graph (no empty encoders)", `version()` `:676`;
  `atmosphere_passes.cpp:377-378`).
- Graph key: struct `engine.h:293-316`, built `engine.cpp:1885-1905`, compared
  `:1906-1911`. Members: drawable size, ui, capture, splitEncoding,
  asyncCompute, overlay, gpuDriven, scene buffers version, mesh version, debug
  view, output format, backing and logical sizes, per-module versions (rt,
  shadows, direct, gi, reference, linear, reflections, denoise, atmosphere,
  fixture), rtVisibilityReady, reflectionReady, fixtureReady, subsurfaceKey.

## 4. Visibility-buffer resolve

- Entry points (`shaders/visibility_resolve.metal`): `visibility_clear` `visibility_resolve.metal:48`
  (reactive = 1), `visibility_classify` `:68`, `resolveVisibilityPixel`
  `:105-218`, `visibility_resolve` `:221`, `visibility_lit_resolve` `:250`,
  `visibility_adaptive` `:289`, `visibility_tile` `:376`,
  `material_lighting_guides` `:432-525`. Host `visibility_renderer.cpp:59-88`,
  `:202-278`.
- **Derivatives are analytic**: `visibilityBarycentrics`
  (`src/renderer/visibility_math.h:37-71`); UV gradients
  `visibility_resolve.metal:169-171` and `:493-495`, scaled by
  `exp2(p.mipBias)`; `sample(..., gradient2d(dx,dy))`
  (`material_shading.h:83-90`).
- Material fetch: visibility ID → candidate (A/B lists, `visibility_resolve.metal:18-22`) → instance →
  `materials[instance.materialIndex]` (`visibility_resolve.metal:126-130`) → meshlet vertices →
  `shadeSurface` (`material_shading.h:713`).
- Outputs (backing size; `visibility_renderer.cpp:31-38`, `:45-46`, getters
  `visibility_renderer.h:104-111`): 0 "Linear HDR", 1 "Signed normal +
  roughness" RGBA16F, 2 "Diffuse albedo" RGBA16F, 3 "Specular albedo" RGBA16F,
  4 "Motion pixels" RG16F, 5 "Reactive mask" R8Unorm.
- Consumers of those outputs: post (histogram, MetalFX temporal: colour, depth,
  motion, reactive), MetalFX denoised (normalRoughness, albedos, reactive,
  roughness channel; `engine.cpp:2425-2428`), subsurface passes, adaptive
  history, present, checks.
- **Not consumers of those outputs**: DI, GI, reflection composite and the
  custom denoiser read the **GPUDISurface buffer**, written by
  `material_lighting_guides` (a second, independent `shadeSurface` call,
  `visibility_resolve.metal:507-518`) and by "Indexed DI receiver pack"; the
  composite reads albedo / normal / roughness from it
  (`reflection_composite.metal:105-131`).
- **Every site that computes material albedo / normal / roughness per pixel**:
  (1) `material_lighting_guides`; (2) `resolveVisibilityPixel`; (3) the indexed
  overflow fragments `forward_surface_lit_fs` / `forward_surface_fs`
  (`forward_surface.inc:128/165`) and `forward_di_receiver_fs` / `_guide_fs`
  (`:226/257`; a third twin `forward_di_receiver_guide_norog_fs` `:269` is the `--debug-lobe-guide-no-rog` negative control). RT secondary-hit shading reads `materials[]` directly. The plain indexed "Forward" path (no lighting) has a fourth call, `shaders/forward_plain.inc:68`.

## 5. MetalFX

- Reactive mask (`visibility_resolve.metal:210-217`): 1 no valid history and
  background (clear `:65`, tile `:397`), 0.75 `alphaCutoff > 0` or transmission,
  0 otherwise; same rule in the overflow fragments (`forward_surface.inc:160`,
  `:203`).
- Temporal scaler descriptor `post_processor.cpp:229-244` (input size = output
  size with content scale 1..2; colour RGBA16F, motion RG16F, depth D32F,
  reactive R8; auto-exposure off); encode `:437-456`
  (`setDepthReversed(true)`, jitter, reset, fence); native fallback
  `post_native` (`shaders/post.metal:80-100`).
- **Hard constraint**: `physicalFloat32 && temporal` throws
  (`post_processor.cpp:83-84`); `physicalFloat32` is set for any lighting /
  atmosphere / fog / clouds (`engine.cpp:276`). **The lit path can never use the
  MetalFX temporal upscaler**: it uses native-spatial or the MetalFX temporal
  denoised scaler (`effectiveUpscaler` `:300-303`). Jitter only when
  `temporalReady()` (`:333-337`).
- Passes after the upscale at output resolution: "Display tone map", debug
  probes, capture, "RT present", "ImGui overlay". "Previous pose snapshot" B is
  declared between tone map and ImGui, which likely keeps them in separate
  render encoders (inferred).

## 6. Fog / atmosphere / clouds (F14)

- **The froxel volume is buffers, not a 3D texture.** Grid 64x36x32
  (`src/renderer/fog_settings.h:7`), slices near 0.1 to far 500, logarithmic
  (`:8`; `fogSlice` `shaders/fog.metal:5`). `GPUFogCell` 48 B;
  `GPUFogIntegrated {float radiance[3], transmittance}` 16 B
  (`gpu_types.h:1385-1392`); imports `atmosphere_passes.cpp:410-413`.
- Per-pixel lookup: `static GPUFogIntegrated fogPrefix(uint2 column, float
  viewDepth, ...)` (`shaders/fog.metal:139-149`); `fog_apply` (`:150-165`)
  bilinearly blends 4 columns at the **opaque** depth and outputs `L + T*scene`.
- Clouds `clouds_apply` (`shaders/clouds.metal:120+`); sky `atmosphere_apply`
  (`shaders/atmosphere.metal:44-67`); helpers `shaders/atmosphere_common.h`
  (`atmoIntegrate` `atmosphere_common.h:78`, `atmoPixelRay` `:158`, `atmoOpaqueDistance` `:162`).
- **No API lets a forward fragment shader sample fog**: `fogPrefix` is
  file-static and the froxel buffers are bound only to fog kernels
  (`atmosphere_passes.cpp:426-431`).

## 7. Report schema

`BENCH_REPORT_SCHEMA_VERSION = 12` (`src/diagnostics/bench_report.h:219`);
`"graph"` `bench_report.cpp:238-252` (`GraphReport` `bench_report.h:81-96`);
`"rendering"` `bench_report.cpp:311-355` (`RenderingReport` `bench_report.h:166+`,
filled `engine.cpp:910+`); assembly `bench_report.cpp:356-362`.

## 8. Debug and self-check flags

- `--debug-split-encoding` (`launch_options.cpp:220-221`, key `engine.cpp:1889`)
  acts only on the indexed "Forward" pass with gpu-driven off
  (`setParallelChunks(4)`, `engine.cpp:2476`). **No effect in the mesh /
  visibility path.**
- `--debug-async-compute` (`launch_options.cpp:222-223`; `AsyncComputeProbe` `engine.cpp:303`,
  `:2392`, `:2501`; `async_probe_reference.cpp:30-46`).
- `--debug-graph-transients` (`launch_options.cpp:192-193`; `engine.cpp:302`, `:2502`;
  `graph_debug_reference.cpp:35-63`).
- `--resize-every N` (`launch_options.cpp:202-203`; `engine.cpp:636-640`, `:1173-1176`, `:1908`).

## Surprises

1. With no flags the app runs the indexed forward path that writes the drawable
   directly: no HDR, no visibility buffer, no post.
2. In the lit visibility path all lighting is compute, and the lighting inputs
   are computed before the material resolve from separate pre-resolve guides.
3. **Only one render pass writes the HDR scene colour, and it is early**:
   "Visibility overflow fallback" (`visibility_renderer.cpp:615`). Every later
   HDR version (composed, atmosphere, cloud, fog) is written by compute. No
   render encoder holds the final pre-upscale HDR; after the upscale the only
   colour render passes target the drawable.
4. Albedo / normal / roughness are produced in two independent places (the
   GPUDISurface buffer and the resolve's guide textures), each by a separate
   `shadeSurface` call, plus the indexed-overflow fragments.
5. MetalFX temporal is forbidden whenever lighting / fog / atmosphere is on
   (Float32 HDR vs the RGBA16 ABI): the lit path reconstructs with native
   bilinear or the MetalFX denoised scaler.
6. `outputWidth/Height` in the visibility code is the **backing allocation**;
   the atmosphere / cloud / fog HDR outputs are allocated at render size, so the
   HDR chain changes allocation size mid-chain when the render scale is below 1.
7. There is no output-resolution depth and no opaque colour pyramid; the SSR
   source is a single RGBA32F level.
8. Glass goes through the opaque visibility path (reactive 0.75); the only
   `AlphaOver` pipelines are ImGui and debug overlays.
9. Tile shading exists only in the `--tile-resolve` experiment, incompatible
   with lighting. In two-phase culling "Hi-Z final" (compute) is declared
   between "Visibility alpha B" and the resolve, so the IDs are likely reloaded
   rather than kept on-tile (inferred).
10. Conditional passes are kept out of the graph by `if` at declaration time
    plus a module `version()` bump; an encoder whose callback records nothing is
    still opened.
11. `shadows_` is created and fully added whenever any lighting flag is on, even
    with `--shadows off`.

## Changes since 00b68a1

Mechanical shifts (content of the cited line unchanged; every citation above was remapped through `git diff -U0 00b68a1 HEAD`):

- `src/app/engine.cpp` +1 line at 230 (`pipe::forward::setExactModuleAllScenes(options_.debugMaterialModuleAll)`): every engine.cpp citation after 230 moved +1.
- `src/core/launch_options.cpp` +1 after 262 (`--debug-material-module exact-all` parse); `launch_options.h` +2 after 67 and +1 after 325: citations moved +1 and +3 respectively.
- `visibility_renderer.cpp` +5 after 213 (glass walk selection) and +1 at 248: citations after 248 moved +6 ("Material resolve" 550 -> 556, "Visibility overflow fallback" 609 -> 615, "Visibility present" 822 -> 828, "Previous pose snapshot" 800 -> 806).
- `shadow_passes.cpp` +2 (receiver-plane bias flag, `hasFeatureCasters`), `direct_lighting_passes.cpp` +5 (include and two LOG_INFO lines), `scene_renderer.cpp` +3 (anisotropic albedo table appended to the DFG buffer), `reflection_passes.cpp` +2 after 248 (and +9 check lines after the old 507), `gpu_types.h` +3 / +10 / +16 after lines 828 / 1035 / 1365.

Facts that changed (old -> new):

- Old: "Subsurface RT walk" runs the single kernel `subsurface_walk` with the 16-byte lite payload. New: `sssWalk_` is the served kernel, `subsurface_walk` (lite) or `subsurface_walk_glass` (full `RtPayload`, `RT_PROBE_SHADOW_TRANSMITTED`) while the scene feature union has `MATERIAL_FEATURE_TRANSMISSION` (`visibility_renderer.cpp:214-219`, `visibility_renderer.h:203-205`; `subsurface_walk.metal:31-43`). The pass name and graph position are unchanged.
- Old: `GPUDIParams` 120 B, `GPUFogParams` 456 B (not cited here, but the fog kernels' parameter blocks). New: 128 B and 464 B (`vertexColors` pointer added, `gpu_types.h:1043-1048`, `:1379-1384`).
- Old: the reflection probe-only kernel is `reflection_probe_only`. New: `reflection_probe_only_ms` when `specularMs` (`reflection_passes.cpp:95`).
- Old: "Scene transforms"/"Draw build" etc. at `scene_renderer.cpp:395-427`. New: 398-430 (DFG buffer now also holds `AnisoTable`; no pass change).
- Old: `forward_di_receiver_guide_fs` at `forward_surface.inc:258`. New: it starts at `:257` (the old number was off by one); the file is unchanged since 00b68a1.
- Added to the per-pixel material-shading site list: `shaders/forward_plain.inc:68` (indexed "Forward" path, no lighting). It already existed at 00b68a1 but was not listed.
- No pass was added, removed or renamed in any of engine.cpp, mesh_renderer.cpp, visibility_renderer.cpp, shadow_passes.cpp, direct_lighting_passes.cpp, gi_passes.cpp, reflection_passes.cpp, denoise_passes.cpp or atmosphere_passes.cpp (compared by the set of `addPass` names). No default, format or allocation size cited in this file changed.

## Load-bearing facts re-derived

a. **Passes writing the pre-upscale HDR colour after "Material resolve" (lit path).** All compute except one. Compute: "Subsurface RT walk" `visibility_renderer.cpp:643-644` / "Subsurface walk accumulation" `:695-696` / "Subsurface diffusion" `:748-749`; reflection composite `reflection_passes.cpp:477` ("F13 single-count positive lighting composite", `PassType::Compute`); "Physical sky and aerial perspective" `atmosphere_passes.cpp:374`, "Cloud depth-aware physical composition" `:403`, "Near-volume physical fog composition" `:424` (all `PassType::Compute`). The only raster pass with the HDR colour as an attachment is "Visibility overflow fallback" (`visibility_renderer.cpp:615-616`, `writeColor(outputs_[i], i, Preserve)` at `:619`, SSS at `:620`); every other `writeColor` in src targets IDs (`mesh_renderer.cpp:491,514,552,582`), the drawable (`post_processor.cpp:587`, `visibility_renderer.cpp:834`, `engine.cpp:2461,2493`), shadow/DI receiver guides (`shadow_passes.cpp:595`, `direct_lighting_passes.cpp:258`) or debug images. `On-tile material resolve` (`visibility_renderer.cpp:473-475`, `readColor(visibility_,0,StageTile)`) is excluded with lighting (`launch_options.cpp:1334-1335`).

b. **`physicalFloat32 && temporal` still throws**: `post_processor.cpp:83-84`. `physicalFloat32` is set for any lighting / atmosphere / fog / clouds / reflections / AO / denoise flag (`engine.cpp:276`), and the launch parser already rejects the combination (`launch_options.cpp:1360`, "requires native or F13 denoised reconstruction") and denoised + temporal (`:1365`). The MetalFX temporal upscaler is therefore impossible with lighting on. The lit path upscales with `post_native` (native spatial, `shaders/post.metal:80-100`) or the MetalFX temporal *denoised* scaler (`PostProcessor::effectiveUpscaler`, `post_processor.cpp:299-302`: "denoised" if `externalReconstruction_`, else "native-spatial" without a ready temporal scaler).

c. **Formats and allocation sizes.** Scene depth "Depth": Depth32Float, `{width,height}` = backing size (`mesh_renderer.cpp:486`, called with `renderBackingWidth_/Height_` at `engine.cpp:2410`; backing = max(output, render), `engine.cpp:1608-1609`). "Linear HDR": RGBA32Float with lighting, RGBA16Float otherwise (`visibility_renderer.cpp:31-37`), `params_.outputWidth/Height` = backing (`visibility_renderer.cpp:482,501`; `visibility_->prepareFrame(..., renderBackingWidth_, renderBackingHeight_...)` `engine.cpp:1752-1753`); "Subsurface linear HDR" same format/size (`:700-701`, `:756-757`). "F13 composed linear HDR": RGBA32Float, descriptor copied from the incoming HDR (backing size) with the format forced to RGBA32Float (`reflection_passes.cpp:362,476,479`). "Physical atmosphere RGBA32 HDR", "Cloud physical RGBA32 HDR", "Fog physical RGBA32 HDR": RGBA32Float at `frame.width/height` (`atmosphere_passes.cpp:374,403,424`), and `frame` comes from `sf.width=renderWidth` (`engine.cpp:1801-1802`, `atmosphere_->prepareFrame(sf,...)` `:1829`), i.e. render size, not backing. "Motion pixels": RG16Float, backing (`visibility_renderer.cpp:31-33`, index 4). "Reactive mask": R8Unorm, backing (index 5). MetalFX temporal descriptor formats: colour RGBA16Float, depth Depth32Float, motion RG16Float, reactive R8Unorm (`post_processor.cpp:234-239`).

d. **Froxel fog data.** Buffers, not textures: `GPUFogCell` (48 B) and `GPUFogIntegrated` (16 B) (`gpu_types.h:1385-1392`), imported with `importBuffer` ("Current froxel injection", "Persistent froxel history ...", `atmosphere_passes.cpp:410-413`) and bound to fog kernels only (`:426-431`). Grid 64x36x32 (`fog_settings.h:7`), near 0.1 / far 500, log slices (`:8`, `fogSlice` `fog.metal:5`). The per-pixel lookup is `static GPUFogIntegrated fogPrefix(uint2 column, float viewDepth, constant GPUFogParams&, const device GPUFogIntegrated*, const device GPUFogCell*)` at `shaders/fog.metal:139`, file-static; its only caller is `fog_apply` (`:150-165`, bilinear over 4 columns at the opaque depth). No header exposes it.

e. **Tile size and imageblocks.** `setTileWidth/Height` is applied only in `MetalGraphExecutor::buildPassDescriptors` (`metal_graph_executor.cpp:403-406`) from the fused group's `tileWidth/Height` (`tbdr_passes.cpp:155-156,189`). `rg imageblockSampleLength|setImageblock|setThreadgroupMemoryLength` over `src/`: no matches, so nothing sets `imageblockSampleLength` or tile threadgroup memory.

f. **Fusion and graph key.** `canJoin` (`tbdr_passes.cpp:114-151`): rejects standalone passes (`:115`); differing tile sizes (`:116-117`); differing size or sample count (`:118`); the same resource bound to another slot/depth-ness, two depth attachments, or one slot bound to two resources (`:119-130`); a shader read (non-attachment) of something the group wrote, or an attachment read of something written by a shader write (`:131-139`); a write to something the group read as a non-attachment, or a Clear of an already attached resource (`:140-149`). `GraphKey` (`engine.h:293-316`, `bool operator==` defaulted): width, height, ui, capture, splitEncoding, asyncCompute, overlay, gpuDriven, sceneBuffers, meshletBuffers, debugView, outputFormat, backingWidth/Height, rtResources, rtVisibilityReady, shadow/direct/gi/reference/linear resources, logicalWidth/Height, reflection/denoise/atmosphere resources, reflectionReady, fixtureResources, fixtureReady, subsurface (u32: 0 none, 1 diffusion, 2 RT walk). Built `engine.cpp:1885-1905`, compared `:1906`.

g. **Per-pixel material albedo/normal/roughness sites** (all call `shadeSurface`, `material_shading.h:713`): `visibility_resolve.metal:183` (`resolveVisibilityPixel`, resolve outputs), `:507` (`material_lighting_guides`, GPUDISurface), `forward_surface.inc:147` (`forward_surface_fs`), `:186` (`forward_surface_lit_fs`), `:217` (`diReceiverResolve`, behind `forward_di_receiver_fs` and `diReceiverGuideBody` for `forward_di_receiver_guide_fs` / `_norog_fs`), and `forward_plain.inc:68` (plain indexed "Forward" path). So three sites in the lit path (resolve, guides, overflow/receiver fragments) plus the unlit plain forward shader.

