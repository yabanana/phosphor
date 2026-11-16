# Code map 2: frame graph and compositing (raw input)

Status: raw subagent report, read-only sweep on the F15 tip (`00b68a1`),
2026-11-16. Not yet verified line by line by the planner: every `file:line` is
rechecked when it is cited in the audit, and again after the F15 merge.
Nothing was built or run. Items marked "inferred" were not verified at runtime.

## 0. Which path is "default"

- With no flags the app runs the **indexed forward path**: `geometryPath =
  Indexed` (`src/core/launch_options.h:370`), `visibility = false` (`:516`),
  `post = false` (`:528`), `rtEnabled = false` (`:382`). One raster pass
  "Forward" writes the **drawable** (BGRA8Srgb) with a transient `Depth` (D32F);
  no HDR target (`src/app/engine.cpp:2450-2479`).
- Any F10+ lighting flag, atmosphere / fog / clouds or MetalFX denoise forces
  `post = true`, which forces `visibility = true` (`launch_options.cpp:1305-1307`);
  `visibility` forces `geometryPath = Mesh` (`:1325`). Lighting requires the
  visibility path with the generic / binned compute resolve and rejects
  `--tile-resolve` and `--adaptive-shading` (`:1332-1334`). RT sun, non-legacy DI
  and GI need `--rt on` (`:1370-1372`).
- Module construction: `engine.cpp:251-416` (mesh_ `:265`, visibility_ `:268`,
  post_ `:293`, rt_ `:339`, shadows_ `:362-363` created for any lighting flag
  even with `--shadows off`, directLighting_ `:364-365`, gi_ `:366`,
  reflections_ `:367-368`, atmosphere_ `:369-370`, denoised_ `:371-388`).

## 1. Graph declaration

`buildFrameGraph` `engine.cpp:2526-2650`; passes are declared in
`declareFrameGraph` (`engine.cpp:2371-2524`, called at `:2549`, again at `:2560`
when a plan is rejected); compile `:2599`; `graphReport_` `:2619-2636`.
R = raster, C = compute, B = blit, X = external. Order = stable Kahn sort on the
declaration index (`render_graph.cpp:487-540`).

### Visibility + lighting path, in declaration order

a. Debug probes (`:2391`, `:2392`).

b. Scene passes (`engine.cpp:2399`; `scene_renderer.cpp:395-427`): "Scene update"
C `:395`, "Scene transforms" C `:404`, "Instance cull" C `:415`, "Meshlet
candidates" C (`mesh_renderer.cpp:441`), "Draw build" C `:427` (F5 ICB, gated by
the meshlet overflow word, `mesh_renderer.cpp:350-351`).

c. RT when `rt_ && rt_->active()` (`engine.cpp:2405`;
`acceleration_structures.cpp:714+`): "RT vertex update" B `:735`, "RT BLAS
maintenance" C `:765`, "RT instances" C `:805`, "RT TLAS" C `:820`, diagnostics
`:847`, `:870-949`.

d. Geometry (`engine.cpp:2409`; `mesh_renderer.cpp:453-627`). Targets allocated at
**renderBackingWidth/Height = max(output, render)** (`engine.cpp:1607-1608`).
"Visibility opaque A" R `:477-507` (creates "Depth" D32F `:486` cleared to 0,
"Visibility IDs" R32Uint `:488`), "Visibility alpha A" R `:511-525`; with
two-phase culling (default, `launch_options.h:371`): "Hi-Z A" C `:529`, "Meshlet
B" C `:541`, "Visibility opaque B" R `:549`, "Visibility alpha B" R, "Hi-Z
final" C `:564`. "Forward B" (`meshlet_layout.h:138`) is only the phase-B pass
name of the non-visibility mesh path, not an overflow path.

e. Shadows (`engine.cpp:2412`; `shadow_passes.cpp:565-648`): "Shadow receiver
clear" C `:577`, "Pre-resolve geometric guides" C `:581` ("Receiver world
position" RGBA32F, "Receiver geometric normal" RGBA16F, GPUShadowSurface),
**"Indexed overflow receiver prepass" R `:592`**, "Indexed receiver pack" C
`:596`, "CSM caster selection" C `:609`, static-cache set (`:504-562`) or "CSM
cascade 0..3" R `:614`, "CSM transmittance 0..3" R `:618` (`setStandalone`
`:624`, only while `hasTransmissive`), "Solar RT visibility" | "CSM PCSS
visibility" C `:628`, "Solar temporal moments" C `:638`, "Solar spatial filter"
C `:642`, "Solar contact detail" C `:645`, "Lighting zero fallback" C `:647`.

f. Direct lighting (`engine.cpp:2413`; `direct_lighting_passes.cpp:232-291`):
"World emissive lights" C `:250`, "Pre-resolve material lighting guides" C
`:251` (`material_lighting_guides`: "DI surfaces" GPUDISurface buffer,
"Pre-resolve pixel motion" RG32F, Indexed DI fallback textures, lobe guide),
**"Indexed overflow material receivers" R `:253`**, "Indexed DI receiver pack" C
`:255`, "DI numerical errors clear" C `:265`, early return on
`emptyLocalLighting` (`:267`), ReSTIR "DI candidates / temporal / spatial" C
`:276-278` or "3D light clusters" C `:280`, "Local ReSTIR RT shading" | "Local
brute-force RT shading" | "Local clustered RT shading" C `:283` ("Local direct
radiance" RGBA32F), "DI history snapshot" B `:290`.

g. GI (`engine.cpp:2414`; `gi_passes.cpp:132-162`): DDGI trace / classify /
atlases, "Bounded radiance cache update", GI candidates / temporal / spatial,
"DDGI indirect irradiance" | "GI reservoir irradiance", "GI back irradiance",
"GI history snapshot" B. `engine.cpp:2415` hands sun mask, direct and GI
textures to the resolve (`setLightingTextures`).

h. Material resolve (`engine.cpp:2417`; `visibility_renderer.cpp:442-776`): tile
path "On-tile material resolve" R `:466` (`tileResolve_`, incompatible with
lighting) or compute path "Visibility clear" C `:490` (six outputs at backing
size), "Material classification" C `:510`, "Subsurface clear" C `:530`,
**"Material resolve" C `:550`** (per-class indirect dispatches `:577-606`).
**"Visibility overflow fallback" R `:609-627`, always added**: all six resolve
outputs as colour attachments 0..5 (+ SSS) and depth, Preserve, indexed ICB with
`forward_surface_lit_fs` / `forward_surface_fs`; the ICB is empty unless meshlet
candidates overflowed (the F13.1 precedent). Then "Subsurface RT walk" C `:637` +
"Subsurface walk accumulation" C `:689`, or "Subsurface diffusion" C `:742`.

i. Reflections when `graphKey_.reflectionReady` (`engine.cpp:2418`;
`reflection_passes.cpp:357-485`): probe passes (`:326-352`), "F13 positive RAW
pre-reflection lighting" C `:386` (SSR source), "F13 reflection samples" C
`:409` / "sample N" `:433`, "F13 world-radius RTAO|GTAO" `:452`, custom denoiser
(`denoise_passes.cpp:185-281`), **"F13 single-count positive lighting composite"
C `:475`** ("F13 composed linear HDR" RGBA32F, backing size).

j. Atmosphere (`engine.cpp:2419`; `atmosphere_passes.cpp:356-425`): LUTs
`:367-371`, "Physical sky and aerial perspective" C `:374`, clouds `:384-407`
(**"Cloud depth-aware physical composition" C `:403`**), fog `:408-425`
(**"Near-volume physical fog composition" C `:424`**).

k. MetalFX denoised when `denoised_ && ready()` (`engine.cpp:2423-2429`;
`metalfx_denoise.cpp:496-530`): "Denoised roughness channel" C, guide pack,
**"MetalFX temporal denoised HDR" X**, "MetalFX physical radiance restore" C
(output resolution).

l. Linear capture (`engine.cpp:2434`).

m. Post (`engine.cpp:2441`; `post_processor.cpp:503-617`): "Histogram clear" C
`:525`, "Luminance histogram" C `:535`, "Exposure" C `:552`, "Temporal
reconstruction" X `:568` (unless the MetalFX-denoised output replaces it,
`:567`), "Display tone map" R `:582` (Drawable, Clear). Without post_:
"Visibility present" R (`visibility_renderer.cpp:822`).

n. Tail: checks, "Adaptive shading history" C, **"Previous pose snapshot" B**
(`visibility_renderer.cpp:800`, always), reference snapshot `:2481`, "RT
present" R `:2485`, **"ImGui overlay" R** `:2488-2498`, capture `:2503-2522`.

### Specific items

- **All lighting is compute.** DI, GI and sun visibility run before the resolve
  on pre-resolve guides; "Material resolve" composes sun, emission and DI/GI
  unless reflections are ready, in which case it writes a residual
  (`visibility_renderer.cpp:35-37`) and the reflection composite adds
  DI/GI/specular/AO. Resolve flags `engine.cpp:1829-1834`.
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
  (`visibility_renderer.cpp:466-488`): `readColor(visibility, 0, StageTile)`,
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
  empty encoder can be dropped and break timestamps (`engine.cpp:2516-2517`).
  Culling keeps a pass with a side effect, a final ImportOutput version or a
  live reader (`render_graph.cpp:423-448`).
- Conditional passes: `if (...) addPass` plus a module version in the graph key
  (`engine.cpp:2488` ui; `visibility_renderer.cpp:509`, `:528`;
  `shadow_passes.cpp:618` with the flip at `:287` bumping `graphVersion`, comment
  `:281-284` "absent from the graph (no empty encoders)", `version()` `:674`;
  `atmosphere_passes.cpp:377-378`).
- Graph key: struct `engine.h:293-316`, built `engine.cpp:1884-1904`, compared
  `:1905-1910`. Members: drawable size, ui, capture, splitEncoding,
  asyncCompute, overlay, gpuDriven, scene buffers version, mesh version, debug
  view, output format, backing and logical sizes, per-module versions (rt,
  shadows, direct, gi, reference, linear, reflections, denoise, atmosphere,
  fixture), rtVisibilityReady, reflectionReady, fixtureReady, subsurfaceKey.

## 4. Visibility-buffer resolve

- Entry points (`shaders/visibility_resolve.metal`): `visibility_clear` `:48`
  (reactive = 1), `visibility_classify` `:68`, `resolveVisibilityPixel`
  `:105-218`, `visibility_resolve` `:221`, `visibility_lit_resolve` `:250`,
  `visibility_adaptive` `:289`, `visibility_tile` `:376`,
  `material_lighting_guides` `:432-525`. Host `visibility_renderer.cpp:59-88`,
  `:202-272`.
- **Derivatives are analytic**: `visibilityBarycentrics`
  (`src/renderer/visibility_math.h:37-71`); UV gradients
  `visibility_resolve.metal:169-171` and `:493-495`, scaled by
  `exp2(p.mipBias)`; `sample(..., gradient2d(dx,dy))`
  (`material_shading.h:83-90`).
- Material fetch: visibility ID → candidate (A/B lists, `:18-22`) → instance →
  `materials[instance.materialIndex]` (`:126-130`) → meshlet vertices →
  `shadeSurface` (`material_shading.h:713`).
- Outputs (backing size; `visibility_renderer.cpp:31-38`, `:45-46`, getters
  `visibility_renderer.h:104-111`): 0 "Linear HDR", 1 "Signed normal +
  roughness" RGBA16F, 2 "Diffuse albedo" RGBA16F, 3 "Specular albedo" RGBA16F,
  4 "Motion pixels" RG16F, 5 "Reactive mask" R8Unorm.
- Consumers of those outputs: post (histogram, MetalFX temporal: colour, depth,
  motion, reactive), MetalFX denoised (normalRoughness, albedos, reactive,
  roughness channel; `engine.cpp:2424-2427`), subsurface passes, adaptive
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
  (`:226/258`). RT secondary-hit shading reads `materials[]` directly.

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
  atmosphere / fog / clouds (`engine.cpp:275`). **The lit path can never use the
  MetalFX temporal upscaler**: it uses native-spatial or the MetalFX temporal
  denoised scaler (`effectiveUpscaler` `:299-302`). Jitter only when
  `temporalReady()` (`:332-336`).
- Passes after the upscale at output resolution: "Display tone map", debug
  probes, capture, "RT present", "ImGui overlay". "Previous pose snapshot" B is
  declared between tone map and ImGui, which likely keeps them in separate
  render encoders (inferred).

## 6. Fog / atmosphere / clouds (F14)

- **The froxel volume is buffers, not a 3D texture.** Grid 64x36x32
  (`src/renderer/fog_settings.h:7`), slices near 0.1 to far 500, logarithmic
  (`:8`; `fogSlice` `shaders/fog.metal:5`). `GPUFogCell` 48 B;
  `GPUFogIntegrated {float radiance[3], transmittance}` 16 B
  (`gpu_types.h:1369-1376`); imports `atmosphere_passes.cpp:410-413`.
- Per-pixel lookup: `static GPUFogIntegrated fogPrefix(uint2 column, float
  viewDepth, ...)` (`shaders/fog.metal:139-149`); `fog_apply` (`:150-165`)
  bilinearly blends 4 columns at the **opaque** depth and outputs `L + T*scene`.
- Clouds `clouds_apply` (`shaders/clouds.metal:120+`); sky `atmosphere_apply`
  (`shaders/atmosphere.metal:44-67`); helpers `shaders/atmosphere_common.h`
  (`atmoIntegrate` `:78`, `atmoPixelRay` `:158`, `atmoOpaqueDistance` `:162`).
- **No API lets a forward fragment shader sample fog**: `fogPrefix` is
  file-static and the froxel buffers are bound only to fog kernels
  (`atmosphere_passes.cpp:426-431`).

## 7. Report schema

`BENCH_REPORT_SCHEMA_VERSION = 12` (`src/diagnostics/bench_report.h:219`);
`"graph"` `bench_report.cpp:238-252` (`GraphReport` `bench_report.h:81-96`);
`"rendering"` `bench_report.cpp:311-355` (`RenderingReport` `bench_report.h:166+`,
filled `engine.cpp:909+`); assembly `bench_report.cpp:356-362`.

## 8. Debug and self-check flags

- `--debug-split-encoding` (`launch_options.cpp:220-221`, key `engine.cpp:1888`)
  acts only on the indexed "Forward" pass with gpu-driven off
  (`setParallelChunks(4)`, `engine.cpp:2475`). **No effect in the mesh /
  visibility path.**
- `--debug-async-compute` (`:222-223`; `AsyncComputeProbe` `engine.cpp:302`,
  `:2391`, `:2500`; `async_probe_reference.cpp:30-46`).
- `--debug-graph-transients` (`:192-193`; `engine.cpp:301`, `:2501`;
  `graph_debug_reference.cpp:35-63`).
- `--resize-every N` (`:202-203`; `engine.cpp:635-639`, `:1172-1175`, `:1907`).

## Surprises

1. With no flags the app runs the indexed forward path that writes the drawable
   directly: no HDR, no visibility buffer, no post.
2. In the lit visibility path all lighting is compute, and the lighting inputs
   are computed before the material resolve from separate pre-resolve guides.
3. **Only one render pass writes the HDR scene colour, and it is early**:
   "Visibility overflow fallback" (`visibility_renderer.cpp:609`). Every later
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
