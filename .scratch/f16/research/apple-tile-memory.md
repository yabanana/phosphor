# Apple tile memory, imageblocks, tile shaders, raster order groups — primary-source research for F16

Status: COMPLETE for the seven questions asked (2026-11-18); the last section lists what only a measured prototype can settle.
Date: 2026-11-18. No build, no GPU process and no download was performed for this document.

Source abbreviations used below:

- `SDK/` = `/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/Metal.framework/Headers/`
- `CPP/` = `/Users/danielsan/Documents/phosphor/build/_deps/metal_cpp-src/Metal/`
- `MSLLIB/` = `/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-v27.2.47.0.HUPhtZ/Metal.xctoolchain/usr/metal/32023/lib/clang/32023/include/metal/`
  (the MSL standard library headers shipped with the installed Metal toolchain 32023; the mount path contains a
  random suffix and can change after a toolchain update: relocate it with `xcrun -f metal`)
- `WT/` = `/Users/danielsan/Documents/phosphor/.claude/worktrees/phase-f16/`

Every statement is followed by its source. Statements I could not verify in a primary source are marked **UNVERIFIED**.

---

## 1. Host API (Metal 3 names and Metal 4 names)

### 1.1 Tile size on the render pass descriptor

| | Metal 3 | Metal 4 |
|---|---|---|
| ObjC | `MTLRenderPassDescriptor.tileWidth` / `.tileHeight` — `SDK/MTLRenderPass.h:344`, `:351` | `MTL4RenderPassDescriptor.tileWidth` / `.tileHeight` — `SDK/MTL4RenderPass.h:57`, `:66` |
| metal-cpp | `MTL::RenderPassDescriptor::setTileWidth/setTileHeight` — `CPP/MTLRenderPass.hpp:284`, `:282`; getters `:298`, `:296` | `MTL4::RenderPassDescriptor::setTileWidth/setTileHeight` — `CPP/MTL4RenderPass.hpp:95`, `:93`; getters `:109`, `:107` |

- Header text (Metal 3): "The width in pixels of the tile. Defaults to 0. Zero means Metal chooses a width that fits within the
  local memory." (`SDK/MTLRenderPass.h:340-344`; same for height `:347-351`).
- Header text (Metal 4): "For tile-based rendering, Metal divides each render attachment into smaller regions, or _tiles_. The
  property's default is `0`, which tells Metal to select a size that fits in tile memory." (`SDK/MTL4RenderPass.h:50-57`).
- **Allowed values**: neither header lists them (`SDK/MTLRenderPass.h:340-351`, `SDK/MTL4RenderPass.h:50-66`).
  See 3.1 for the documented list (web) and for what this project measured.
- Project measurement (M5 Max, macOS 27.2): only 32x32, 32x16 and 16x16 are accepted by `MTL4RenderPassDescriptor`;
  "16x8 and 8x8 (and every other size tried: 8x16, 16x32, 32x8, 64x*, 16x4) abort in MTL4RenderPassDescriptor validation
  (\"Invalid tile dimensions\")" (`WT/bench/soc/b15_imageblock.cpp:42-44`).
- The encoder exposes the size actually chosen: `MTLRenderCommandEncoder.tileWidth/tileHeight` (readonly,
  `SDK/MTLRenderCommandEncoder.h:829`, `:836`; `CPP/MTLRenderCommandEncoder.hpp:347`, `:345`) and
  `MTL4RenderCommandEncoder.tileWidth/tileHeight` (readonly, `SDK/MTL4RenderCommandEncoder.h:61`, `:64`;
  `CPP/MTL4RenderCommandEncoder.hpp:131`, `:129`).
- Project use: `MetalGraphExecutor::buildPassDescriptors` sets the tile size only when the render group asks for one
  (`WT/src/platform/metal/metal_graph_executor.cpp:403-405`).

### 1.2 `imageblockSampleLength`

- On the pass descriptor (read/write): "The per sample size in bytes of the largest explicit imageblock layout in the
  renderPass." — Metal 3 `SDK/MTLRenderPass.h:328-331`; Metal 4 "Assigns the per-sample size, in bytes, of the largest
  explicit imageblock layout in the render pass." `SDK/MTL4RenderPass.h:44-45`.
  metal-cpp: `MTL::RenderPassDescriptor::setImageblockSampleLength` `CPP/MTLRenderPass.hpp:264` (getter `:244`),
  `MTL4::RenderPassDescriptor::setImageblockSampleLength` `CPP/MTL4RenderPass.hpp:75` (getter `:59`).
- On the pipeline state (readonly): "Returns imageblock memory length used by a single sample when rendered using this
  pipeline." `SDK/MTLRenderPipeline.h:431-434`; metal-cpp `MTL::RenderPipelineState::imageblockSampleLength()`
  `CPP/MTLRenderPipeline.hpp:405`. There is no MTL4-specific pipeline state type: Metal 4 compilers return
  `id<MTLRenderPipelineState>` (`SDK/MTL4Compiler.h:158-170`), so the same property is used.
- The pass value must cover the largest explicit layout of every pipeline used in the pass (wording of the header above);
  the project sets `pd->setImageblockSampleLength(pso->imageblockSampleLength())` (`WT/bench/soc/b15_imageblock.cpp:77`).
- Related: `threadgroupMemoryLength` on the pass ("The per tile size in bytes of the persistent threadgroup memory
  allocation", `SDK/MTLRenderPass.h:334-337`; `SDK/MTL4RenderPass.h:47-48`).

### 1.3 `imageblockMemoryLength`

- `-[MTLRenderPipelineState imageblockMemoryLengthForDimensions:]`: "Returns imageblock memory length for given image
  block dimensions. Dimensions must be valid tile dimensions." (`SDK/MTLRenderPipeline.h:437-440`); metal-cpp
  `MTL::RenderPipelineState::imageblockMemoryLength(MTL::Size)` (`CPP/MTLRenderPipeline.hpp:403`).
  Note that the header comment names the method `imageblockMemoryLengthForDimensions:sampleCount:` but the declared
  selector has no `sampleCount` argument (`SDK/MTLRenderPipeline.h:437` vs `:440`).
- Compute pipelines have the same query, `-[MTLComputePipelineState imageblockMemoryLengthForDimensions:]`
  (`SDK/MTLComputePipeline.h:241-244`, `CPP/MTLComputePipeline.hpp:144`), together with
  `setImageblockWidth:height:` on compute encoders (`SDK/MTLComputeCommandEncoder.h:205-208`,
  `SDK/MTL4ComputeCommandEncoder.h:62-67` "Specifies the size, in pixels, of imageblock data in tile memory").

### 1.4 Tile render pipeline creation

Metal 3:
- `MTLTileRenderPipelineDescriptor` (`SDK/MTLRenderPipeline.h:571-665`): `tileFunction` (`:586`), `rasterSampleCount`
  (`:589`), `colorAttachments` (array of `MTLTileRenderPipelineColorAttachmentDescriptor`, pixel format only, `:552-557`,
  `:590`), `threadgroupSizeMatchesTileSize` (`:597`), `tileBuffers`, `maxTotalThreadsPerThreadgroup`, `binaryArchives`,
  `linkedFunctions`, `requiredThreadsPerThreadgroup` (macOS 26, `:663`).
- `tileFunction` documentation (important semantics, quoted in full): "The kernel or fragment function that serves as
  the tile shader for this pipeline. Both kernel-based and fragment-based tile pipelines dispatches will barrier against
  previous draws and other dispatches. Kernel-based pipelines will wait until all prior access to the tile completes.
  Fragment-based pipelines will only wait until all prior access to the fragment's location completes."
  (`SDK/MTLRenderPipeline.h:579-586`).
- Creation: `-[MTLDevice newRenderPipelineStateWithTileDescriptor:options:reflection:error:]` (`SDK/MTLDevice.h:906-909`),
  async variant `:913-916`; metal-cpp `MTL::Device::newRenderPipelineState(const MTL::TileRenderPipelineDescriptor*, ...)`
  (`CPP/MTLDevice.hpp:487-488`).

Metal 4:
- `MTL4TileRenderPipelineDescriptor : MTL4PipelineDescriptor` (`SDK/MTL4TileRenderPipeline.h:22-61`):
  `tileFunctionDescriptor` (an `MTL4FunctionDescriptor`, `:26`), `rasterSampleCount` (`:29`), `colorAttachments`
  (the Metal 3 `MTLTileRenderPipelineColorAttachmentDescriptorArray`, `:33`), `threadgroupSizeMatchesTileSize` (`:36`),
  `maxTotalThreadsPerThreadgroup` (`:40`), `requiredThreadsPerThreadgroup` (`:50`), `staticLinkingDescriptor` (`:54`),
  `supportBinaryLinking` (`:57`), `reset` (`:60`).
  metal-cpp: `MTL4::TileRenderPipelineDescriptor` (`CPP/MTL4TileRenderPipeline.hpp:44-82`).
- Creation: `-[MTL4Compiler newRenderPipelineStateWithDescriptor:compilerTaskOptions:error:]` — "Use this method to build
  any render pipeline type, including render, tile, and mesh render pipeline states. The type of the descriptor you pass
  indicates the pipeline type this method builds." (`SDK/MTL4Compiler.h:156-170`); metal-cpp
  `MTL4::Compiler::newRenderPipelineState(const MTL4::PipelineDescriptor*, ...)` (`CPP/MTL4Compiler.hpp:127-131`).
- Project use: `buildDescriptor` in `WT/src/platform/metal/pipeline_cache.cpp:164-175` (kind `Tile`, sets the function
  descriptor, `threadgroupSizeMatchesTileSize(true)` and the colour attachment formats).

### 1.5 `threadgroupSizeMatchesTileSize`

- Descriptor (Metal 3): "Whether all threadgroups associated with this pipeline will cover tiles entirely. Metal can
  optimize code generation for this case." (`SDK/MTLRenderPipeline.h:592-597`).
- Descriptor (Metal 4): "Indicating whether the size of the threadgroup matches the size of a tile in the render
  pipeline." (`SDK/MTL4TileRenderPipeline.h:35-36`); metal-cpp `CPP/MTL4TileRenderPipeline.hpp:71`, `:79`.
- Pipeline state (readonly): "Returns true when the pipeline state requires a tile shader threadgroup size equal to the
  tile size" (`SDK/MTLRenderPipeline.h:422-426`; `CPP/MTLRenderPipeline.hpp:442`).

### 1.6 Dispatching a tile kernel inside a render encoder

- Metal 3: `-[MTLRenderCommandEncoder dispatchThreadsPerTile:]` — "dispatch threads to perform a mid-render compute
  operation." (`SDK/MTLRenderCommandEncoder.h:933-936`; `CPP/MTLRenderCommandEncoder.hpp:159`). Tile resources are bound
  with `setTileBuffer:offset:atIndex:`, `setTileTexture:atIndex:`, ... (`SDK/MTLRenderCommandEncoder.h:838-899`).
- Metal 4: `-[MTL4RenderCommandEncoder dispatchThreadsPerTile:]` (`SDK/MTL4RenderCommandEncoder.h:591-598`;
  `CPP/MTL4RenderCommandEncoder.hpp:64`). Parameter documentation, quoted: "A `MTLSize` instance that represents the
  number of threads the render pass uses per tile. Set the size's `width` and `height` properties to values that are less
  than or equal to `tileWidth` and `tileHeight`, respectively. Some GPU families only support square tile dispatches and
  require the same value for width and height. Set `depth` to `1`." (`SDK/MTL4RenderCommandEncoder.h:593-597`).
- Metal 4 has no `setTile*` binders: tile-stage resources come from an argument table bound with
  `setArgumentTable:atStages:` using `MTLRenderStageTile` (`SDK/MTL4RenderCommandEncoder.h:612-622`;
  `MTLRenderStageTile = 1 << 2`, `SDK/MTLRenderCommandEncoder.h:122`). Project use:
  `re->setArgumentTable(ctx.table(), MTL::RenderStageTile); re->dispatchThreadsPerTile(MTL::Size::Make(tile.w, tile.h, 1));`
  (`WT/bench/soc/b15_imageblock.cpp:83-84`).
- Threadgroup memory for fragment and tile functions: `-[MTL4RenderCommandEncoder setThreadgroupMemoryLength:offset:atIndex:]`
  "Configures the size of a threadgroup memory buffer for a threadgroup argument in the fragment and tile shader
  functions." (`SDK/MTL4RenderCommandEncoder.h:601-611`; `CPP/MTL4RenderCommandEncoder.hpp:118`).
- Barrier stage for tile work in Metal 4: `MTLStageTile = 1 << 2` "Represents all tile shading stage work in a render
  pass." (`SDK/MTLCommandEncoder.h:50-51`, enum `MTLStages` `:42-52`). Project measurement: a queue barrier naming Tile is accepted but
  synchronises nothing, and inside a render encoder the producer side of `barrierAfterEncoderStages` may only be
  Vertex/Object/Mesh (`WT/docs/APPLE_SOC_PLAYBOOK.md:178-181`, item S-TBDR-5).

### 1.7 Reflection

- `MTLBindingTypeImageblockData = 16`, `MTLBindingTypeImageblock = 17` (`SDK/MTLArgument.h:70-71`;
  `CPP/MTLArgument.hpp:52-53`).

---

## 2. MSL syntax and rules

Primary source: *Metal Shading Language Specification, Version 4.1* (page footer "2026-06-04"), local copy
`/Users/danielsan/Documents/phosphor/build/f13-sdk-exact-exposure-review/Metal-Shading-Language-Specification.pdf`
(published at https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf; the web copy is larger than
the fetch tool limit, so the local copy was read with `pdftotext`). Cited below as **MSL §n (p. N)**.
Secondary local primary source: the shipped standard library header `MSLLIB/metal_imageblocks`.

### 2.1 What an imageblock is

- "An imageblock is a 2D data structure (represented by width, height, and number of samples) allocated in threadgroup
  memory that is an efficient mechanism for processing 2D image data. Each element of the structure can be a scalar or
  vector integer or floating-point data type, pixel data types (specified in Table 2.6 in section 2.7), an array of these
  types, or structures built using these types. The data layout of the imageblock is opaque." — MSL §2.11 (p. 48).
- "Imageblocks are only used with fragment and kernel functions. [...] For fragment functions, you can access only the
  fragment's imageblock data (identified by the fragment's pixel position in the tile). [...] For kernel functions, all
  threads in the threadgroup can access the imageblock." — MSL §2.11 (p. 49).
- Availability: "macOS: Metal 2.3 and later support imageblocks for Apple silicon." — MSL §5.6 (p. 177).

### 2.2 Pixel data types (packed members) — sizes and alignment

MSL Table 2.6 (§2.7, p. 40), cross-checked against the `storage_type` typedefs in `MSLLIB/metal_pixel`:

| Type | T | Size (B) | Align (B) | stdlib storage (`MSLLIB/metal_pixel` line) |
|---|---|---|---|---|
| `r8unorm<T>` | half, float | 1 | 1 | `uchar METAL_ALIGN(1)` (:1702) |
| `r8snorm<T>` | half, float | 1 | 1 | `uchar METAL_ALIGN(1)` (:1728) |
| `r16unorm<T>` | float | 2 | 2 | `ushort METAL_ALIGN(2)` (:1754) |
| `r16snorm<T>` | float | 2 | 2 | `ushort METAL_ALIGN(2)` (:1778) |
| `rg8unorm<T>` | half2, float2 | 2 | 1 | `ushort METAL_ALIGN(1)` (:1802) |
| `rg8snorm<T>` | half2, float2 | 2 | 1 | `ushort METAL_ALIGN(1)` (:1828) |
| `rg16unorm<T>` | float2 | 4 | 2 | `uint METAL_ALIGN(2)` (:1854) |
| `rg16snorm<T>` | float2 | 4 | 2 | `uint METAL_ALIGN(2)` (:1878) |
| `rgba8unorm<T>` | half4, float4 | 4 | 1 | `uint METAL_ALIGN(1)` (:1902) |
| `srgba8unorm<T>` | half4, float4 | 4 | 1 | `uint METAL_ALIGN(1)` (:1928) |
| `rgba8snorm<T>` | half4, float4 | 4 | 1 | `uint METAL_ALIGN(1)` (:1954) |
| `rgba16unorm<T>` | float4 | 8 | 2 | `size_t METAL_ALIGN(2)` (:1980) |
| `rgba16snorm<T>` | float4 | 8 | 2 | `size_t METAL_ALIGN(2)` (:2004) |
| `rgb10a2<T>` | half4, float4 | 4 | 4 | `uint METAL_ALIGN(4)` (:2028) |
| `rg11b10f<T>` | half3, float3 | 4 | 4 | `uint METAL_ALIGN(4)` (:2054) |
| `rgb9e5<T>` | half3, float3 | 4 | 4 | `uint METAL_ALIGN(4)` (:2080) |

- There is **no `r32f`, `r16f`, `rgba16f` pixel data type**: Table 2.6 lists only the 16 types above (MSL §2.7, p. 40).
  A 32-bit float member is declared as plain `float` (4 B), a half as `half` (2 B), a `half4` as 8 B, etc.; such scalar and
  vector members are allowed ("A scalar or vector, integer or floating-point data type", MSL §5.6.3.2, p. 182).
- "Only assignments and equality/inequality comparisons between the pixel data types and their corresponding ALU types
  are allowed." — MSL §2.7 (p. 40).
- The spec's own examples are inconsistent about the template argument of `rgb9e5`/`rg11b10f`: Table 2.6 allows only
  `half3`/`float3` for `rgb9e5<T>`, yet the examples in §5.6.1 write `rgb9e5<float4> b` and §5.6.2 writes
  `rgb11b10f<half3> lighting` (a type name that does not exist in Table 2.6 or in `MSLLIB/metal_pixel`, where it is
  `rg11b10f`, `:2066`). The stdlib is authoritative: `_is_pixel_type<_rgb9e5_tag, half3>` and `float3` only
  (`MSLLIB/metal_pixel:2095-2097`), `_is_pixel_type<_rg11b10f_tag, half3/float3>` (`:2069-2071`).
- Layout rule for explicit imageblock structs: "The data members of the imageblock structure use the appropriate alignment
  rules for each data member type declared in the structure to determine the actual structure layout and size."
  — MSL §5.6.3.2 (p. 182). (So member order matters: e.g. `rgba8unorm` (align 1) members pack tightly, a `float` or
  `rg11b10f` member forces 4-byte alignment.)

### 2.3 Explicit imageblock: allowed members, arrays

- Allowed members (fragment functions): "A scalar or vector, integer or floating-point data type. One of the pixel data
  types described in section 2.7. An array of these types. Or a structure built with these types." — MSL §5.6.3.2 (p. 182).
- Allowed members (kernel `imageblock<T, L>`): "scalars; vectors and packed vectors; pixel data types; an array with
  elements that are one of the types on this list; a structure with members that are one of the types on this list"
  — MSL §5.6.4 (p. 183).
- **Arrays are allowed**; with raster order groups "Data members declared as an array have a single raster order group
  associated with all members of the array." — MSL §5.6.2 (p. 181). Project evidence that arrays compile and run in a
  kernel imageblock: `struct IbK { uint d[K]; }` (`WT/bench/soc/shaders/b15_imageblock.metal:25-26`).
- "Explicit imageblock types cannot have data members declared with the `[[color(n)]]` attribute." — MSL §5.6.1 (p. 180).
- "Do not use `[[function_constant(name)]]` with data members of an imageblock structure either as input to or as
  returned output from a fragment or kernel function." — MSL §5.6.6 (p. 185).
- A8Unorm: "The A8Unorm pixel format is incompatible with imageblocks with explicit layout. Use either an R8Unorm
  texture view, or imageblocks with implicit layout." — Metal Feature Set Tables (May 21, 2026), pixel-format footnote 3,
  local copy `/Users/danielsan/Documents/phosphor/build/f13-sdk-exact-exposure-review/Metal-Feature-Set-Tables.pdf`
  (published at https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf).

### 2.4 Fragment functions: explicit imageblock as input and output (exact syntax)

Input: a by-value struct argument with `[[imageblock_data]]` (master struct) or `[[imageblock_data(MasterType)]]` (a view,
i.e. a subset of the master). Output: a member of the return struct with the same attribute. Verbatim from MSL §5.6.3.2
(p. 182-183):

```metal
struct I {
     float a [[raster_order_group(0)]];
};
struct FragOut {
     float c [[color(0)]];
     I i [[imageblock_data]];
};
fragment FragOut
my_fragment(I i [[imageblock_data]])
{
     FragOut fragOut;
     …
     return fragOut;
}
```

- "A fragment function can read one or more data members in the per-fragment imageblock data and write to one or more
  data members in the per-fragment imageblock data. [...] The input and output imageblock structures can be the fully
  explicit imageblock structure (referred to as the master explicit imageblock structure), or be a subset of the master
  explicit imageblock structure (referred to as the imageblock view structure). For the latter, use the
  `[[imageblock_data(type)]]` attribute [...] where type specifies the fully explicit imageblock data structure."
  — MSL §5.6.3.2 (p. 182).
- "If you specify the `[[imageblock_data]]` attribute on the input argument or output structure element without type, by
  default the fragment function uses the master explicit imageblock data structure on the input or output." — ibid.
- View/master member matching is by `[[user(name)]]` or, without it, by member name and type (and then not inside nested
  structs) — MSL §5.6.1 (p. 177-179). Example (verbatim, p. 177-178):

```metal
struct IM {
     rgba8unorm<half4> a [[user(my_a), raster_order_group(0)]];
     rgb9e5<float4> b [[user(my_b), raster_order_group(0)]];
     int c [[user(my_c), raster_order_group(0)]];
     float d [[user(my_d), raster_order_group(0)]];
};
struct IVIn  { rgb9e5<float4> x [[user(my_b)]]; float y [[user(my_d)]]; };
struct IVOut { int z [[ user(my_c) ]]; };
struct FragOut { IVOut i [[ imageblock_data(IM) ]]; };
[[fragment]] FragOut my_fragment(IVIn i [[imageblock_data(IM)]], …) { … }
```

- The fragment function only ever sees its own pixel's entry: "For fragment functions, you can access only the fragment's
  imageblock data" — MSL §2.11 (p. 49). The `imageblock<T>` object type with `data(coord)` is kernel-only: "Only a kernel
  function can have an argument declared as an `imageblock<T>` type." — MSL §5.6.4 (p. 183).
- Tile-related fragment inputs: `[[pixel_position_in_tile]]`, `[[pixels_per_tile]]`, `[[tile_index]]` — MSL Table 5.6
  (p. 150-151).

### 2.5 Explicit imageblock AND colour attachments in the same fragment function

- **Yes, in the same function**: "Fragment functions can access both an implicit imageblock and an explicit imageblock as
  separate input arguments, or as fields in a return structure." with the verbatim example — MSL §5.6.3.2 (p. 183):

```metal
struct I { float a [[raster_order_group(0)]]; };
struct FragOut {
     float c [[color(0)]];
     I i [[imageblock_data]];
};
[[fragment]] FragOut
my_fragment(I i [[imageblock_data]],
           float c [[color(0)]])
{ … }
```

  i.e. the function reads the explicit imageblock and the current colour attachment value (`[[color(0)]]` input =
  programmable blending / framebuffer fetch) and writes both.
- **Storage is separate by default**: "By default, the explicit imageblock storage is separate from the storage of the
  implicit imageblock. To share storage between the explicit imageblock and implicit imageblock, see section 5.6.5."
  — MSL §5.6.3.2 (p. 183), repeated in §5.6.4 (p. 184). Consequence: explicit bytes + attachment bytes both count against
  tile memory (see section 3).
- The `[[color(m)]]` input: "The input value read from a color attachment. The index m indicates which color attachment
  to read from." (macOS: Metal 2.3 and later) — MSL Table 5.5 (p. 146). Using it may make the function run per sample on
  multisampled attachments — MSL §5.5 (p. 176).
- Project evidence of a `[[color(0)]]` input on M5 under Metal 4: `fragment half4 overdraw_fs(half4 previous [[color(0)]])`
  (`WT/shaders/overlay.metal:61`).

### 2.6 Implicit layout (colour attachments seen as an imageblock)

- "Metal creates an implicit imageblock that matches the behavior of color attachments (for input to and output from a
  fragment function). In this mode, the types associated with the color attachments, as described in the fragment
  function, are the ALU types [...]. The Metal runtime defines the actual pixel storage format." — MSL §5.6.3.1 (p. 182).
- "When accessing the imageblock data as color attachments, you cannot declare the pixel storage types described in
  section 2.7 in the imageblock slice structure." — ibid. Every member needs a unique `[[color(m)]]` — ibid.
- Kernel access: `imageblock<T, imageblock_layout_implicit>` with `T read(ushort2 coord) const` and
  `void write(T data, ushort2 coord)` — MSL §6.14.1 (p. 290); `MSLLIB/metal_imageblocks:220-250`.
  Project use: `struct VisibilityTile { uint id [[color(0)]]; }; kernel void visibility_tile(..., imageblock<VisibilityTile,
  imageblock_layout_implicit> image, ...)` reading `image.read(ushort2(local)).id`
  (`WT/shaders/visibility_resolve.metal:373-384`, `:400`).
- Kernel access to an explicit layout: `threadgroup_imageblock T* data(ushort2 coord)` — MSL §6.14.2 (p. 291);
  `MSLLIB/metal_imageblocks:179-190`. Out-of-range coordinates are undefined behaviour ("If coord refers to a location
  outside the imageblock dimensions or if index is an invalid index, the behavior of data() is undefined", MSL §6.14.2).
- If no layout argument is given the compiler deduces it from `T` — MSL §5.6.4 (p. 184);
  `MSLLIB/metal_imageblocks:176` (`template <typename T, typename = imageblock_layout_t<T>, ...> struct imageblock`).
- "Both explicit and implicit imageblocks can be arguments to a kernel function." — MSL §5.6.4 (p. 184).

### 2.7 Aliasing explicit and implicit storage

- "By default, explicit and implicit imageblocks do not alias. To alias the allocation of an explicit imageblock with the
  implicit imageblock fully or partially, you can use the following attributes to specify an explicit imageblock:
  `[[alias_implicit_imageblock]]`, `[[alias_implicit_imageblock_color(n)]]`." — MSL §5.6.5 (p. 184).
- "`[[alias_implicit_imageblock]]` [...] specifies that the explicit imageblock allocation completely aliases the implicit
  imageblock. `[[alias_implicit_imageblock_color(n)]]` [...] specifies that the explicit imageblock allocation aliases the
  implicit imageblock starting at a specific color attachment given by color(n)." — ibid. (Compile error if `n` is inside
  the declared range but undeclared; silently ignored if `n` exceeds the number of declared attachments.)
- "The behavior of accessing data members of an aliased implicit imageblock with an explicit imageblock is undefined if
  the kernel or fragment function modifies the aliased imageblock data members using the explicit imageblock and its
  associated member functions." — ibid. (i.e. after writing through the explicit view, the aliased colour attachments hold
  undefined values until rewritten.)
- Verbatim example (p. 184-185): `struct FragOut { float4 finalColor [[color(0)]]; I i [[imageblock_data,
  alias_implicit_imageblock_color(1)]]; };`.
- **UNVERIFIED on this device**: neither attribute is used anywhere in the project (`rg alias_implicit_imageblock WT/`
  finds nothing), so their behaviour under Metal 4 on M5 has not been exercised.

### 2.8 Lifetime of explicit imageblock data; what happens at the end of the pass

- Kernel side: imageblock variables "are allocated for each threadgroup executing the kernel, are shared by all threads
  in a threadgroup, and exist only for the lifetime of the threadgroup that executes the kernel" — MSL §4.5 (p. 121);
  "There is exactly one threadgroup per tile, and each threadgroup can access the threadgroup memory and the imageblock
  associated with its tile." — ibid.
- Persistence across draws and dispatches inside the tile: "Threadgroup variables in a mid-render kernel function are
  persistent across mid-render and fragment kernel functions over a tile." — MSL §4.4 (p. 120).
- The MSL specification does **not** state what happens to explicit imageblock contents when the render pass ends. The
  only export mechanisms it defines are (a) returning colour values (implicit layout → attachment store action) and
  (b) a kernel writing an imageblock slice to a texture (`texture.write(img_blk.slice(...), gid)`, MSL §6.14.3, p. 292-295).
  The API has no store action for explicit data (there is only `imageblockSampleLength` on the pass,
  `SDK/MTL4RenderPass.h:44-45`). Web documentation on this point: see section 4.
- Initial contents: the MSL specification does not define the initial value of explicit imageblock data at the start of
  a tile (no statement found in §2.11, §4.5, §5.6, §6.14). **UNVERIFIED / treat as undefined**: initialise with a tile
  kernel or a full-screen draw (this is what Apple's OIT sample does, see section 2.11).

### 2.9 `raster_order_group`

- Buffers and textures: "Loads and stores to buffers (in device memory) and textures in a fragment function are
  unordered. The `[[raster_order_group(index)]]` attribute used for a buffer or texture guarantees the order of accesses
  for any overlapping fragments from different primitives that map to the same (x,y) pixel coordinate and sample, if
  per-sample shading is active." — MSL §5.2.1.2 (p. 137).
- Where it may be used: "can be specified on a texture (which is always in device memory) or a buffer that is declared in
  device memory, but not in either the threadgroup or constant address space. The `[[raster_order_group(index)]]`
  attribute cannot be used with a structure or class." — ibid.
- **Ordering guarantee (verbatim)**: "Fragment function invocations that mark overlapping accesses to a buffer or texture
  with the `[[raster_order_group(index)]]` attribute are executed in the same order as the geometry is submitted. For
  overlapping fragment function invocations, writes performed by a fragment function invocation to a buffer or texture
  marked with the `[[raster_order_group(index)]]` attribute needs to be available to be read by a subsequent invocation
  and must not affect reads by a previous invocation. Similarly, reads performed by a fragment function invocation must
  reflect writes by a previous invocation and must not reflect writes by a subsequent invocation." — ibid.
  So: (1) the order is **submission order of the geometry**; (2) only **overlapping fragments (same pixel, and sample when
  per-sample shading is active) from different primitives** are ordered; fragments of different pixels are not ordered
  against each other.
- Group index: "an integer value that specifies a rasterizer order ID, which provides finer grained control over the
  ordering of loads and stores. For example, if two buffers A and B are marked with different rasterizer order ID
  values, then loads and stores to buffers A and B for overlapping fragments can be synchronized independently." — ibid.
  The index may be a function constant — MSL §5.8.1.5 (p. 196). Maximum 8 groups per fragment function on Apple4…Apple10
  — Metal Feature Set Tables (May 21, 2026), limits table row "Maximum number of raster order groups, per fragment
  function".
- Argument buffers: "you can use the `[[raster_order_group(index)]]` attribute on a buffer or texture member in a
  structure." — MSL §5.2.1.2 (p. 138).
- On explicit imageblock members: "In a fragment function, you **must** specify the `[[raster_order_group(index)]]`
  attribute for data members of the master explicit imageblock data structure." and "In a kernel function, a
  `[[raster_order_group(index)]]` attribute specified on data members of an imageblock is ignored." — MSL §5.6.2 (p. 180).
  A nested struct can carry one group for all its members (then its members may not declare one); view structs may repeat
  the attribute only with the same index — ibid.
- On colour inputs (`[[color(m), raster_order_group(n)]]`): the MSL specification text does not show this combination
  (no occurrence in the PDF; §5.2.1.2 only names buffers and textures, §5.6.2 imageblock members). Apple's TBDR article
  and WWDC material do use it; see section 2.10 (web sources).
- Project evidence (device buffer): `device GPULobeGuide* lobeGuide [[buffer(11), raster_order_group(0)]]` in an
  `[[early_fragment_tests]]` fragment function (`WT/shaders/forward_surface.inc:256-263`), with a negative control that
  removes the attribute (`WT/shaders/forward_surface.inc:265-267`).

### 2.10 Ordering of same-pixel fragments that touch the imageblock (Apple web sources)

Sources: **TBDR** = "Tailor your apps for Apple GPUs and tile-based deferred rendering",
https://developer.apple.com/documentation/metal/tailor-your-apps-for-apple-gpus-and-tile-based-deferred-rendering ;
**TT605** = Tech Talk "Metal 2 on A11 - Raster Order Groups", https://developer.apple.com/videos/play/tech-talks/605/ ;
**TT603** = "Metal 2 on A11 - Imageblocks", https://developer.apple.com/videos/play/tech-talks/603/ ;
**TT604** = "Metal 2 on A11 - Tile Shading", https://developer.apple.com/videos/play/tech-talks/604/ ;
**DL** = "Rendering a Scene with Deferred Lighting in Objective-C",
https://developer.apple.com/documentation/metal/rendering-a-scene-with-deferred-lighting-in-objective-c .
(Transcript quotations were extracted through a page-reading tool; wording should be re-checked against the page before
being quoted in project documentation.)

- What a ROG is: "Raster Order Groups is a feature that requires that the GPU execute part of your fragment shader threads
  in order with other threads that overlap it." — TT605. "The hardware will wait for any older Fragment Shader Threads
  that overlap with the current thread to finish before the current thread is allowed to proceed." — TT605 (same sentence
  in TBDR: "The hardware waits for any older fragment shader threads that overlap the current thread to finish before the
  current thread proceeds.").
- **Which order**: "This ordering comes from the submission order of your draw calls within a renderpass, and the order of
  each triangle within that draw call." — TT605. "Shaders that access pixels through those pointers go in per-pixel
  submission order." — TBDR. (Matches MSL §5.2.1.2 "executed in the same order as the geometry is submitted".)
- **Which fragments are serialised**: "Two fragment threads are determined to overlap if they target the same framebuffer
  X and Y location, the same sample, and the same layer." — TT605. "Raster order groups overcome this access conflict by
  synchronizing threads that target the same pixel coordinates and sample (if you activate per-sample shading)." — TBDR.
  So only overlapping fragments (same pixel/sample/layer) are serialised; nothing orders different pixels.
- It is mutual exclusion in a known order, not just atomicity: "It provides ordered mutual exclusion, where you know which
  thread is going to enter the critical section first, and which will do so second." — TT605.
- Without ROG: "Without raster order groups, work is only serialized after fragment shading completes, but before
  blending." — TT605; "The fragment shaders for each triangle run concurrently on their own thread. [...] Because of
  concurrency, this read-modify-write sequence can create a race condition." — TBDR. And: "Metal guarantees the GPU blends
  in draw call order" — TBDR (fixed-function blending is always in draw order).
- ROGs apply to tile memory on Apple GPUs: "Just like device and texture access, tile memory is a lot more useful if you
  can access it in a predictable order, and so Raster Order Groups can now apply to tile memory too." — TT605. "Metal on
  recent Apple GPUs extends raster order groups with additional capabilities. They allow you to synchronize individual
  channels of an imageblock and threadgroup memory." — TBDR.
- Multiple groups: "Outstanding writes into one group do not require that reads in another group have to wait." and
  "Multiple readers within a single group do not have to wait on each other." — TT605. "where Raster Order Groups on other
  GPUs are limited to only one mutex per pixel, A11 can go finer-grained than that" — TT605.
- Default behaviour for colour attachments as described by the deferred-lighting sample: "By default, when a fragment
  shader writes data to a pixel, the GPU waits until the shader has completely finished writing to that pixel before
  beginning the execution of another fragment shader for that same pixel." — DL, section "Deferred Lighting with Raster
  Order Groups". (This sentence and TT605's "work is only serialized after fragment shading completes, but before
  blending" describe the no-ROG default differently; which one holds for a `[[color(n)]]` input without a ROG attribute on
  M5 is **UNVERIFIED** — the project's overdraw overlay reads `[[color(0)]]` without a ROG, `WT/shaders/overlay.metal:61`.)
- `raster_order_group` on colour inputs is used in Apple samples (verbatim, DL `AAPLShaderCommon.h`):

```metal
struct GBufferData
{
    half4 lighting        [[color(AAPLRenderTargetLighting), raster_order_group(AAPLLightingROG)]];
    half4 albedo_specular [[color(AAPLRenderTargetAlbedo),   raster_order_group(AAPLGBufferROG)]];
    half4 normal_shadow   [[color(AAPLRenderTargetNormal),   raster_order_group(AAPLGBufferROG)]];
    float depth           [[color(AAPLRenderTargetDepth),    raster_order_group(AAPLGBufferROG)]];
};
```

- Tile shaders versus ROGs: "Tile shaders have the behavior that they do not launch until all fragment shader threads
  prior have completed, regardless of Raster Order Group declarations." and "If you want to rearrange your imageblock
  contents or change which fields a Raster Order Group protects, you need to put a tile shader in the middle to make that
  transition well-ordered and safe." — TT605.
- Draw/dispatch ordering: "Tile dispatches may be freely interleaved with draws and are executed in API submission
  order. Metal guarantees that the results of draws issued before the dispatch are visible when that dispatch is
  executed. Likewise, Metal guarantees that the results of each dispatch are visible when the next draw or dispatch is
  executed. No such guarantee is made between draws though." — TT604. (Same statement in the SDK header for
  `tileFunction`, `SDK/MTLRenderPipeline.h:579-586`, which adds that fragment-based tile pipelines "only wait until all
  prior access to the fragment's location completes".)
- Changing the explicit layout mid-pass needs a fragment-based tile pipeline: "To implement this transition, you need a
  fragment-based tile pipeline, which is a tile shader dispatch with a fragment function bound." — WWDC20 session 10632
  "Optimize Metal Performance for Apple silicon Macs", https://developer.apple.com/videos/play/wwdc2020/10632/ ; "And
  since fragment shaders copy data to and from imageblocks, we can ensure that each pixel is transitioned atomically."
  — TT604. Code shown at 32:20 in that session (as returned by the page-reading tool):

```metal
// Transitioning from deferred rendering to multi-layer alpha blending layout
struct DeferredShadingFragment {
    rgba8unorm<half4> albedo;
    rg11b10f<half3>   normal;
    float             depth;
    rgb9e5<half3>     lighting;
};
struct MultiLayerAlphaBlendFragments {
    half4 color_and_transmittence[3];
    float depth[3];
};
struct FragmentOutput {
    MultiLayerAlphaBlendFragments v [[imageblock_data]];
};
fragment FragmentOutput my_tile_shader(DeferredShadingFragment input [[imageblock_data]]) {
    FragmentOutput output;
    output.v.color_and_transmittence[0] = half4(input.lighting, 0.0h);
    output.v.depth[0]                   = input.depth;
    return output;
}
```

  Note 1: this slide shows that **one pass can use two different master explicit layouts at different times** (input
  layout `DeferredShadingFragment`, output layout `MultiLayerAlphaBlendFragments`) when the switch is done by a
  fragment-based tile dispatch. Note 2: the slide omits the `[[raster_order_group]]` attributes that MSL §5.6.2 says are
  mandatory on master explicit members in fragment functions; whether the compiler rejects their absence is
  **UNVERIFIED** (not compiled here). Note 3: `MultiLayerAlphaBlendFragments` has 3x8 + 3x4 = 36 B of members, 40 B with padding to the 8-byte alignment of `half4` (derived from the
  member types), i.e. Apple's own 3-layer MLAB example needs more than the 24 B this project measured as the explicit
  maximum for 32x32 tiles (section 3.2).
- Number of imageblocks per function: "Up to two imageblocks per input and output can be declared for each function."
  and "Using both forms together is easy, just provide two imageblock arguments." — TT603 (i.e. one implicit, one
  explicit).

### 2.11 Apple sample "Implementing Order-Independent Transparency with Image Blocks"

Source: https://developer.apple.com/documentation/metal/implementing-order-independent-transparency-with-image-blocks
(article text only; the downloadable project was **not** downloaded, so anything that is only in the project source is
marked NOT IN ARTICLE). Code listings below are as returned by the page-reading tool.

- Requirements: "A Mac with Apple silicon running macOS 12 or later"; "An iOS device with an A11 Bionic chip or later
  running iOS 15 or later"; "This sample can only run on a physical device because it uses the image block and tile shader
  features, which Simulator doesn't support." Support check:
  `_supportsOrderIndependentTransparency = [_device supportsFamily:MTLGPUFamilyApple4];`
- Imageblock structure (explicit layout, arrays of a packed type and of `half`, one ROG for everything):

```metal
/// The number of transparent geometry layers that the app stores in image block memory.
/// Each layer consumes tile memory and increases the value of the pipeline's `imageBlockSampleLength` property.
static constexpr constant short kNumLayers = 4;

struct TransparentFragmentValues
{
    // Store the color of the transparent fragment.
    // Use a packed data type to reduce the size of the explicit ImageBlock.
    rgba8unorm<half4> colors [[raster_order_group(0)]] [kNumLayers];

    // An array of transparent fragment distances from the camera.
    half depths              [[raster_order_group(0)]] [kNumLayers];
};

struct TransparentFragmentStore
{
    TransparentFragmentValues values [[imageblock_data]];
};
```

  Size derived from MSL Table 2.6: 4 x 4 B (`rgba8unorm`, align 1) + 4 x 2 B (`half`) = **24 B per pixel** for 4 layers (derived). That equals the largest explicit size this project measured as working with 32x32 tiles on M5 (24 B, section 3.2).
  The article's reason for ROGs: "Because the fragment shader writes this data to tile memory, each member needs to be
  part of a raster order group."
- Pass setup: `_forwardRenderPassDescriptor.imageblockSampleLength = _transparencyPipeline.imageblockSampleLength;` and
  `_forwardRenderPassDescriptor.tileWidth = _optimalTileSize.width; _forwardRenderPassDescriptor.tileHeight =
  _optimalTileSize.height;`. How `_optimalTileSize` is chosen: NOT IN ARTICLE.
- Tile-memory budget statements: "In general, a larger tile size yields better performance because the GPU incurs less
  overhead to render fewer tiles." "However, the GPU uses tile memory for both rasterization data and image block data."
  "If these values exceed the amount of tile memory, the GPU can't execute the tile shader in the render pass." "In that
  case, creation of the render pass fails." "You need to balance the dimensions chosen for the tile size with that of the
  value for kNumLayers."
- Initialisation by a **kernel tile function** dispatched at the start of the pass (so explicit contents are not assumed
  to be zero):

```objc
[renderEncoder pushDebugGroup:@"Init Image Block"];
[renderEncoder setRenderPipelineState:_initImageBlockPipeline];
[renderEncoder dispatchThreadsPerTile:_optimalTileSize];
[renderEncoder popDebugGroup];
```

```metal
kernel void initTransparentFragmentStore
(
    imageblock<TransparentFragmentValues, imageblock_layout_explicit> blockData,
    ushort2 localThreadID[[thread_position_in_threadgroup]]
)
{
    threadgroup_imageblock TransparentFragmentValues* fragmentValues = blockData.data(localThreadID);
    for (short i = 0; i < kNumLayers; ++i)
    {
        fragmentValues->colors[i] = half4(0.0h);
        fragmentValues->depths[i] = half(INFINITY);
    }
}
```

- Transparent geometry pass (after the opaque draws, same render pass): fragment function `processTransparentFragments`;
  "This fragment shader doesn't actually render to any of the render pass attachments and only writes to the structure in
  the image block." "Because it doesn't write to an attachment, the pipeline disables writes to color attachments.":
  `renderPipelineDesc.colorAttachments[AAPLRenderTargetColor].writeMask = MTLColorWriteMaskNone;`
  Sorted insertion (nearest first), dropping the farthest when full:

```metal
for (short i = 0; i < kNumLayers; ++i)
{
    half layerDepth = fragmentValues.depths[i];
    half4 layerColor = fragmentValues.colors[i];

    bool insert = (depth <= layerDepth);
    fragmentValues.colors[i] = insert ? finalColor : layerColor;
    fragmentValues.depths[i] = insert ? depth : layerDepth;

    finalColor = insert ? layerColor : finalColor;
    depth = insert ? layerDepth : depth;
}
out.values = fragmentValues;
```

  Overflow behaviour: "If the number of transparent layers for any pixel exceeds kNumLayers, the
  processTransparentFragment shader drops the excess values." "It also discards fragment values with the farthest depth
  value when fragment values occupy all layers." (No merge of the dropped layer into the last one: it is a k-buffer with
  truncation, not MLAB.)
  The full signature of `processTransparentFragments`, the depth/stencil state of the transparent pass (depth test,
  depth write) and any `[[early_fragment_tests]]`: NOT IN ARTICLE.
- Final blend: a full-screen quad with fragment function `blendFragments`, which takes **both** the explicit imageblock
  and the opaque colour through programmable blending, in the same raster order group:

```metal
TransparentFragmentValues fragmentValues     [[imageblock_data]],
half4                     forwardOpaqueColor [[color(AAPLRenderTargetColor), raster_order_group(0)]]
```

```metal
out.xyz = forwardOpaqueColor.xyz;
for (short i = kNumLayers - 1; i >= 0; --i)
{
    half4 layerColor = fragmentValues.colors[i];
    out.xyz = layerColor.xyz + (1.0h - layerColor.w) * out.xyz;
}
```

  i.e. the opaque colour is read from the colour attachment in tile memory (`[[color(n)]]` input), composited back to
  front with premultiplied-alpha "over", and written as the fragment's colour output. The stored layer colours are
  8-bit UNORM premultiplied (`rgba8unorm<half4>`), so HDR radiance does not fit that layout as is.

### 2.12 Tile functions

- "A tile shading function is a special type of compute kernel or fragment function that can execute inline with graphics
  operations and take advantage of the Tile-Based Deferred Rendering (TBDR) architecture." — MSL §5.1.9 (p. 131).
- "You may launch threads at any point in a render pass and as often as needed. Tile functions barrier against previous
  and subsequent draws, so a tile function does not execute until all earlier draws have completed. Likewise, later draws
  do not execute until the tile function completes." — MSL §5.1.9 (p. 131-132).
- "GPUs always process each tile and each dispatch to completion. Before processing the next tile, all draws and
  dispatches for a tile launch in submission." [sic] — ibid.
- "Tile functions have access to 32 KB of threadgroup memory that may be divided between imageblock storage and
  threadgroup storage. [...] The imageblock size is dependent on the tile width, tile height, and the bit depth of each
  sample. Either the render pass attachments (which use implicit imageblock layout [...]) or function-declared structures
  (which use explicit imageblock layout [...]) determines the bit depth of the sample." — ibid.
- Threads vs pixels: "Each thread in the threadgroup uses explicit 2D coordinates to access imageblocks. Do not assume any
  spatial relationship between the threads and the imageblock. The threadgroup dimensions may be smaller than the tile
  size." — MSL §4.5 (p. 121-122).
- Synchronisation inside a tile kernel: `threadgroup_barrier(mem_flags::mem_threadgroup_imageblock)` — MSL §6.14.3 example
  (p. 292-295); project use `WT/bench/soc/shaders/b15_imageblock.metal:33`.
- "You cannot use the `[[stencil]]` attribute in fragment-based tile shading functions." — MSL §5.2.3.5 (p. 152).

### 2.13 `discard_fragment` and side effects

- "Writes to a buffer or texture from a fragment thread made before calling `discard_fragment` are not discarded. [...]
  The fragment will discard the fragment output and discard all writes to buffer or texture after `discard_fragment`."
  — MSL §6.11.1.3 (p. 236). Imageblock output is returned as part of the fragment output struct (section 2.4), so a
  discarded fragment's imageblock output is part of "this fragment's output" that is discarded; the specification does
  not spell this out for `[[imageblock_data]]` specifically (**UNVERIFIED for imageblock members**).

## 3. Limits

Primary source: *Metal Feature Set Tables* (page footer "May 21, 2026"), local copy
`/Users/danielsan/Documents/phosphor/build/f13-sdk-exact-exposure-review/Metal-Feature-Set-Tables.pdf` (published at
https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf), read with `pdftotext`. Cited as **FST**.

### 3.1 Documented values (FST, "Feature limits" / "Render targets" tables; columns Apple2 … Apple10)

| Limit | Apple4…Apple8 | Apple9 (M3/M4) | Apple10 (M5) |
|---|---|---|---|
| Imageblocks, tile shaders, raster order groups available | from Apple4 | yes | yes |
| Nonsquare tile dispatch | from Apple5 | yes | yes |
| Maximum total threadgroup memory allocation | 32 KB | 32 KB | 32 KB |
| Maximum **explicit** image block allocation (footnote 6) | 32 KB | 32 KB | 32 KB |
| Maximum **implicit** image block allocation (footnote 6) | 128 KB | 256 KB | 256 KB |
| Maximum explicit image block size, per pixel, per sample, when using multiple color render targets | 64 B | 64 B | 64 B |
| Maximum implicit image block size, per pixel, per sample, when using multiple color render targets | 64 B (Apple4-6), 128 B (Apple7-8) | 128 B | 128 B |
| Maximum number of raster order groups per fragment function | 8 | 8 | 8 |
| Maximum number of color render targets per render pass descriptor | 8 | 8 | 8 |
| Maximum tile size, no MSAA / 2x MSAA | 32 x 32 | 32 x 32 | 32 x 32 |
| Maximum tile size, 4x MSAA | 32 x 16 | 32 x 16 | 32 x 16 |
| Maximum tile size, 8x MSAA | not available | not available | 16 x 16 |
| Threadgroup memory length alignment | 16 B | 16 B | 16 B |

- FST footnote 6 (verbatim): "You can allocate memory between imageblock and threadgroup memory, but the sum of these
  allocations can't exceed the maximum total image block memory limit. Some feature sets can't access image block memory
  directly, but they can access threadgroup memory. Which image block memory limit applies depends on the shader's usage
  of either implicit or explicit image block layout; see the Metal Shading Language specification for details."
- MSL counterpart: "Tile functions have access to 32 KB of threadgroup memory that may be divided between imageblock
  storage and threadgroup storage." — MSL §5.1.9 (p. 132).
- Arithmetic implied by the documented numbers (derived, not a quote): with 32 KB of explicit allocation, a 32x32 tile
  (1024 pixels) leaves at most 32 B per pixel in total; a 32x16 or 16x16 tile leaves 64 B / 128 B, where the separate
  64 B per-sample cap applies first.
- The FST does not list the allowed tile sizes other than the maxima above; the allowed set (web documentation of
  `tileWidth`) is in section 3.3.

### 3.2 What this project measured on M5 Max (Apple10), macOS 27.2 (kernel tile functions, explicit layout)

- Explicit imageblock maximum that actually runs: **24 B/pixel with 32x32 tiles** (tile memory 32 KiB =
  `maxThreadgroupMemoryLength`), **56 B/pixel with 32x16 and 16x16 tiles** (64 B per-sample limit; the driver reports
  `imageblockSampleLength` = explicit bytes + 8) — `WT/docs/APPLE_SOC_PLAYBOOK.md:155` (S-TBDR-1, benchmark B-15).
  The pass in that benchmark has one colour attachment (`WT/bench/soc/b15_imageblock.cpp:70-73`); what the extra 8 B are
  (attachment bytes, depth/stencil or bookkeeping) is **not identified** in the project notes.
- **Exceeding the limit is not reported as an error without the validation layer**: "Oltre il limite la pipeline si crea
  e il pass termina senza errori ma il tile kernel non gira" (the pipeline is created and the pass completes without
  error, but the tile kernel does not run) — `WT/docs/APPLE_SOC_PLAYBOOK.md:155`; detection in the benchmark:
  `WT/bench/soc/b15_imageblock.cpp:214`.
- With the Metal validation layer the same condition **aborts** with "Total allocated tile memory (40960) cannot be
  greater than (32768)" and "Per sample storage (72) cannot be greater than (64)" — messages recorded in
  `WT/bench/soc/b15_imageblock.cpp:141-144`.
- Tile sizes accepted by `MTL4RenderPassDescriptor` on that device: 32x32, 32x16, 16x16 only; others abort with "Invalid
  tile dimensions" — `WT/bench/soc/b15_imageblock.cpp:42-44`.
- These measurements are for **kernel** tile functions. Fragment functions with `[[imageblock_data]]` (the OIT case) have
  not been measured in this project (no `imageblock_data` occurrence in `WT/shaders` or `WT/bench`): **UNVERIFIED** that
  the same 24 B / 56 B figures and the same silent failure apply.

### 3.3 Web documentation of tile size and sample length

- `MTLRenderPassDescriptor.tileWidth`: "The valid tile sizes are `32 x 32`, `32 x 16`, and `16 x 16`. The Metal driver
  chooses a default size when your app doesn't set a tile size." —
  https://developer.apple.com/documentation/metal/mtlrenderpassdescriptor/tilewidth . This matches the three sizes the
  project found accepted on M5 (`WT/bench/soc/b15_imageblock.cpp:42-44`). The page does not say what happens with other
  values (measured here: validation abort "Invalid tile dimensions").
- "A render pass can be configured with one of three tile sizes, which will determine your imageblock dimensions. You most
  often want to choose the largest tile size that fits your imageblock -- which is 32 KB on A11 GPUs -- to minimize any
  overhead of the GPU's primitive processing stage. Some algorithms may, however, benefit from choosing a smaller tile
  size when fragment or tile processing is particularly complex, to increase the amount of tile parallelism in the shader
  cores." — TT604.
- "As we've already seen, threadgroup memory is also sourced from tile memory so it's size may also constrain your choice
  of tile size." — TT604.
- `MTLRenderPassDescriptor.imageblockSampleLength`: "If `imageBlockSampleLength` isn't specified, Metal determines the
  imageblock sample length from the render pass attachment formats. If any render pipelines bound to the encoder
  reference imageblocks with explicit layout, you need to set this property." —
  https://developer.apple.com/documentation/metal/mtlrenderpassdescriptor/imageblocksamplelength . The page gives no
  numeric limit.
- `dispatchThreadsPerTile(_:)`: "Set the size's `width` and `height` properties to values that are less than or equal to
  `tileWidth` and `tileHeight`, respectively. Some GPU families only support square tile dispatches and require the same
  value for `width` and `height`. [...] Set the `depth` property to `1`." —
  https://developer.apple.com/documentation/metal/mtlrendercommandencoder/dispatchthreadspertile(_:) (nonsquare dispatch
  is available from Apple5 per FST).
- "Unlike imageblocks in compute passes, imageblock dimensions in a render pass are constant for the entire pass" — TT603;
  "the tile grid is constant across the entire pass, but the threadgroup size can differ for each dispatch" — TT604.
  "Tile shading threadgroups are launched for each tile regardless of any geometry present. Viewport and scissor states do
  not restrict tile shading either." — TT604.

### 3.4 Is exceeding the limit an error? (summary of the three sources)

| Source | Statement |
|---|---|
| OIT sample article | "If these values exceed the amount of tile memory, the GPU can't execute the tile shader in the render pass. In that case, creation of the render pass fails." |
| Project, validation layer on (M5, macOS 27.2) | abort: "Total allocated tile memory (40960) cannot be greater than (32768)", "Per sample storage (72) cannot be greater than (64)" (`WT/bench/soc/b15_imageblock.cpp:141-144`) |
| Project, validation layer off (same device) | pipeline creation succeeds, the pass completes without an error, the tile kernel does not run (`WT/docs/APPLE_SOC_PLAYBOOK.md:155`) |

So the limit must be checked by the application before encoding (`pso->imageblockSampleLength()`,
`pso->imageblockMemoryLength(tile)` against 64 B and `device->maxThreadgroupMemoryLength()`), as the benchmark does
(`WT/bench/soc/b15_imageblock.cpp:135-145`). What a **fragment** pipeline with an oversized `[[imageblock_data]]` does
without validation is **UNVERIFIED**.

## 4. Partial renders (parameter buffer / tiled vertex buffer full mid-pass)

### 4.1 What Apple documents

- The only Apple description found of the mechanism (WWDC20 session 10602 "Harness Apple GPUs with Metal",
  https://developer.apple.com/videos/play/wwdc2020/10602/ , transcript): "The Tiled Vertex Buffer stores the Tiling phase
  output, which includes the post-transform vertex data, as well as other internal data. This data structure is mostly
  opaque to you. But it may cause a Partial Render if full. A Partial Render is when the GPU splits the render pass in
  order to flush the contents of that buffer. So the takeaway is for you to know that the Tiled Vertex Buffer exists, but
  don't worry too much over it."
- Load/store in the normal case (same session): "In the rendering phase, the GPU will, for each tile in the render pass,
  execute the load action, rasterize all of the primitives and compute their visibility, shade all of the visible pixels
  and, finally, execute the store action." and "The only time while we read or write any render target is when the load
  and store actions get executed."
- Memoryless attachments — SDK header: "This mode allows creation of resources that do not have a GPU or CPU memory
  backing, but do have on-chip storage for TBDR devices. The contents of the on-chip storage is undefined and does not
  persist" (`SDK/MTLResource.h:76-80`). Web: "The memoryless storage mode uses tile memory, and is only available on
  Apple family GPUs. Memoryless resources are temporary targets used in a pass and you can't access their contents with
  `load` or `store`." — https://developer.apple.com/documentation/metal/mtlstoragemode/memoryless .
- Memoryless attachments and pass size — archived *Metal Programming Guide*, "What's New in iOS 10, tvOS 10, and macOS
  10.12", section "Memoryless Render Targets"
  (https://developer.apple.com/library/archive/documentation/Miscellaneous/Conceptual/MetalProgrammingGuide/WhatsNewiniOS10tvOS10andOSX1012/WhatsNewiniOS10tvOS10andOSX1012.html):
  "Apps using memoryless render targets should carefully control the total amount of data passed for processing in a
  single rendering pass. Memoryless render targets use on-GPU tile memory for their temporary storage; as long as all
  data associated with the draw calls issued for a rendering pass can be cached, memoryless render targets will be
  processed one tile at a time. To ensure successful usage of memoryless render targets, make sure you follow these
  additional rules: All resources referenced in the rendering pass shouldn't consume more physical memory than available.
  You should not submit more than 64K unique viewports, scissors, and depth-bias values. The command buffer will report
  any memory errors via the MTLCommandBufferErrorMemoryless error code."
  The error still exists in the SDK: `MTLCommandBufferErrorMemoryless` = "One or more internal resources limits reached
  that prevent using memoryless render pass attachments. See error string for more detail."
  (`SDK/MTLCommandBuffer.h:97-98`, `:118`). This is the only Apple text found that ties memoryless attachments to the
  amount of geometry in a pass; it is a 2016 iOS-era document and does not use the words "partial render".
- Tile memory flush — TBDR article: "When rendering with attachments, load and store actions still read and write data
  in tile memory. However, if you're using explicit imageblocks, use a compute function to explicitly read and write to
  device memory. The GPU may automatically flush the contents of tile memory to system memory in an efficient block
  transfer that takes advantage of memory hardware."
- Explicit imageblocks have no memory backing — TT603: "Implicit imageblocks are also compatible with load and store
  actions because the structure is known by the API." and "Explicit imageblocks also don't require main memory backing,
  so they're a great fit for temporary data produced and consumed entirely within the scope of a render pass."
- Fragment-stage barriers flush the tile — WWDC20 session 10632: "memory barriers within the fragment stage are a very
  expensive operation on Apple GPUs. That's because they're required to flush the tile memory to system memory".

### 4.2 What Apple does NOT document

**Apple does not document what happens to explicit imageblock contents (or to persistent threadgroup memory) when a
partial render splits the pass.** None of the sources read for this document — the MSL specification 4.1 (no occurrence
of "partial render"; §2.11, §4.5, §5.1.9, §5.6, §6.14), the Metal Feature Set Tables, the SDK headers
(`SDK/MTLRenderPass.h`, `SDK/MTL4RenderPass.h`, `SDK/MTLResource.h`), the TBDR article, the OIT sample article, the
`memoryless` page, WWDC20 10602/10632, WWDC19 601, Tech Talks 603/604/605 — says whether that data is preserved, saved
and restored by the driver, or lost. The same is true for memoryless attachments on current macOS: the 2016 guide above
is the only text, and it describes a failure (`MTLCommandBufferErrorMemoryless`), not a save/restore.

The sentence "The GPU may automatically flush the contents of tile memory to system memory in an efficient block
transfer" (TBDR article) is the closest statement; it does not say when the flush happens or that the contents are
reloaded afterwards, so it cannot be read as a guarantee for explicit imageblocks.

### 4.3 Non-Apple evidence (reverse engineering; NOT an Apple primary source)

Alyssa Rosenzweig, "The Apple GPU and the Impossible Bug" (Asahi Linux driver work),
https://alyssarosenzweig.ca/blog/asahi-gpu-part-5.html : "To cope, the GPU stops accepting new geometry, renders the
existing geometry, and restarts rendering."; "the depth buffer must _also_ be stored after a partial render and loaded
back when resuming."; the driver supplies a separate store program for partial renders ("one program flushes the _final_
render, and the other flushes a _partial render_") and a load program that "_always_ loads the framebuffer"; "at the
start of a frame, the contents of the tilebuffer are undefined." This describes colour and depth attachments on the
AGX hardware through an open-source driver; it says nothing about Metal's explicit imageblocks or memoryless targets.

### 4.4 Project measurements relevant here

- Partial-render knee on M5 Max: ~23.7 M triangles per pass with 16 float4 varyings, ~47 M with 8, ~67 M with 4; the cost
  of each flush grows with the attachment bytes (`WT/docs/APPLE_SOC_PLAYBOOK.md:165-169`, S-TBDR-3, benchmark B-12).
- No project benchmark has combined a partial render with explicit imageblock data, persistent threadgroup memory or
  memoryless attachments (B-12 and B-15 are separate): correctness in that case is **UNVERIFIED**.

## 5. Depth access from a fragment function

### 5.1 Framebuffer fetch of depth: not available

- MSL Table 5.5 "Attributes for fragment function input arguments" lists `color(m)` ("The input value read from a color
  attachment") and **no depth or stencil input attribute** (the full list: `amplification_count`, `amplification_id`,
  `barycentric_coord`, `color(m)`, `front_facing`, `point_coord`, `position`, `primitive_id`,
  `render_target_array_index`, `sample_id`, `sample_mask`, `sample_mask, post_depth_coverage`,
  `thread_index_in_quadgroup`, `thread_index_in_simdgroup`, `threads_per_simdgroup`, `viewport_array_index`) — MSL
  §5.2.3.4 (p. 145-147). `depth(depth_argument)` exists only as an **output** attribute — MSL Table 5.7, §5.2.3.5.
- `[[position]]` gives the fragment's **own** depth: "Describes the window-relative coordinate (x, y, z, 1/w) values for
  the fragment." — MSL Table 5.5.
- Apple states the limitation and the workaround: "One important detail to highlight is that the tile memory stores color
  and depth attachments separately, so the depth is not directly accessible to a fragment shader. To work around this
  limitation, you can maintain the current fragment's depth in a dedicated color attachment to keep it available to all
  your fragment shaders." — WWDC20 session 10632. And: "we've created a new linear depth color attachment for our G-buffer
  and this is because when you're using programmable blending, you cannot access the depth attachments." — WWDC19 session
  601 "Modern Rendering with Metal", https://developer.apple.com/videos/play/wwdc2019/601/ .
- Apple's deferred-lighting sample does exactly that: `float depth [[color(AAPLRenderTargetDepth),
  raster_order_group(AAPLGBufferROG)]];` (DL, `GBufferData`).
- Consequence for an imageblock design: the opaque depth a transparent/decal/soft-particle fragment wants to compare
  against must be kept in a colour attachment (implicit imageblock, readable with `[[color(n)]]`) or in an explicit
  imageblock member written by the opaque pass or by a tile kernel. A tile **kernel** cannot read the depth attachment
  either: the kernel-side `imageblock<T, imageblock_layout_implicit>` struct members are colour attachments only ("each
  member of the structure may have a color attachment (see the `[[color(m)]]` attribute...)", MSL §5.6.4).

### 5.2 Sampling the depth texture while it is bound as the depth attachment (depth write off)

- **No Apple primary source found** that allows or forbids sampling a `depth2d` texture in a fragment function while the
  same texture is the pass's depth attachment with depth writes disabled. Not in the SDK headers (`rg -i
  "feedback|simultaneous"` over `SDK/MTLRenderPass.h`, `SDK/MTL4RenderPass.h`, `SDK/MTLRenderCommandEncoder.h`,
  `SDK/MTL4RenderCommandEncoder.h`, `SDK/MTLDepthStencil.h`, `SDK/MTLTexture.h` finds nothing), not in the MSL
  specification, not in the articles and sessions listed above. Two Apple Developer Forums threads on reading a texture
  that is also a render target (https://developer.apple.com/forums/thread/48910 ,
  https://developer.apple.com/forums/thread/756094) contain no answer from Apple on this. **UNVERIFIED.**
- Documented facts that bound the answer:
  - Attachments live in tile memory during the pass; device memory is touched only by load/store: "The only time while
    we read or write any render target is when the load and store actions get executed." — WWDC20 10602. So a texture
    sample of the depth attachment's texture reads **device memory**, i.e. at best the values stored by an *earlier* pass,
    never the depth written earlier in the *current* pass (derived from that statement, not an Apple quote about depth).
  - In-pass synchronisation of render targets does not exist on Apple GPUs: "GPU devices in Apple3 through Apple10
    families don't support memory barriers that include the MTLRenderStages.fragment or .tile stages in the after
    argument, or MTLBarrierScope.renderTargets in the scope argument" — FST footnote 3 (and
    `MTLBarrierScopeRenderTargets` is `API_UNAVAILABLE(ios)`, `SDK/MTLCommandEncoder.h:31`).
  - A memoryless depth attachment can never be sampled: it "Can only be used for the texture property of a
    MTLRenderPassAttachmentDescriptor object" and "Cannot be used by a MTLComputeCommandEncoder object" — archived Metal
    Programming Guide (URL in 4.1); `SDK/MTLResource.h:76-80`.
  - What the device texture contains after a pass that used `storeAction = dontCare` on it is not defined by any source
    read here.
- Project context: the render graph has a read-only depth usage (`Usage::DepthRead`, "raster: read-only depth attachment
  (test, no write)", `WT/src/rendergraph/render_graph.h:116`); whether any pass also samples that texture in the same
  pass was not audited for this document.

## 6. Hidden surface removal, early depth test and transparent fragments

- HSR works on opaque geometry before any shading and keeps one front-most primitive per pixel: "HSR allows the GPU to
  minimize overdraw by keeping track of the frontmost visible layer for each pixel. HSR is both pixel perfect and
  submission order independent." "Each pixel will keep the depth and primitive ID for the frontmost primitive." "The GPU
  will first calculate the visibility for each pixel before shading anything." — WWDC20 10602.
- Translucent primitives force a flush of deferred shading under them: "But now we have a primitive that needs to be
  blended. At this point, the HSR block will need to flush the pixels covered by the translucent primitive. In this
  context, flushing means running the fragment shader for all of the pixels covered. The GPU cannot defer fragment shading
  any longer. Once the pixels have been flushed, the GPU can now process the blended primitive correctly." — WWDC20 10602.
- Recommended order: "First, opaque. Second, alpha test, discard or depth feedback. And third, and finally, translucent
  meshes. You should avoid interleaving opaque and non-opaque meshes and also avoid interleaving opaque meshes with
  different color attachment write masks." — WWDC20 10602. Same in WWDC20 10632: "First opaque, then feedback, and
  finally translucent objects. Draw ordering within each category only matters for feedback and translucent fragments."
- Fragment classes — WWDC20 10632: "opaque fragments which always occlude or hide everything beneath them [...] feedback
  fragments, which are generated by fragment functions containing a discard statement or that return of depth value
  [...] translucent fragments, which blend with their background".
- Side effects and early tests — WWDC20 10632: "Metal supports writing to buffers and textures from fragment functions.
  These resources are not your render pass attachments. By default Metal is required to execute all such fragments even
  if they're occluded by later fragments. Metal does this to ensure that memory rights [sic: writes] are deterministic at
  the expense of hidden surface removal." "Metal provides the early fragment test attribute to recover some of that
  efficiency. That attribute tells Metal that it's ok to not shade the fragment if it fails the depth test. You should
  add the early fragment test attribute to these fragment functions wherever possible."
- Write masks — WWDC20 10632: "Another feature that reduces HSR efficiency is write masking." "fragment functions that
  don't write any channels of an attachment are also write masking." (Apple's OIT transparent pipeline sets
  `writeMask = MTLColorWriteMaskNone`, section 2.11; this only matters for opaque-vs-opaque HSR, the transparent draws
  come after the opaque ones.)
- MSL: "To request performing fragment tests before the fragment function executes, use the `[[early_fragment_tests]]`
  function attribute with a fragment function" and it is an error to combine it with a `[[depth(...)]]` or `[[stencil]]`
  output — MSL §5.1.2 (p. 126). Nothing in the specification forbids `[[early_fragment_tests]]` on a function
  with `[[imageblock_data]]` inputs/outputs (no such restriction in §5.1.2 or §5.6).
- **Direct answer to "are transparent fragments that read/write the imageblock still depth-tested early against the
  opaque depth with depth write off?"**: no Apple source read here states it for imageblock-writing fragments
  specifically. What is documented: (a) depth testing against the on-chip depth buffer is what HSR does before shading
  (10602); (b) for fragment functions with *buffer/texture* side effects the default is to execute them even when
  occluded by *later* fragments, and `[[early_fragment_tests]]` is the documented way to allow skipping fragments that
  fail the depth test (10632); (c) imageblock data is returned as part of the fragment output struct (MSL §5.6.3.2), not
  written through a device pointer. Whether the driver treats an `[[imageblock_data]]` output like an attachment output
  (depth test before shading, output dropped on failure) or like a side effect (shade, then late test) is
  **UNVERIFIED**; the project already uses `[[early_fragment_tests]]` on a fragment function with a ROG device-buffer
  write (`WT/shaders/forward_surface.inc:256-263`), and adding it to imageblock-writing transparent functions is
  permitted by the spec.
- Project measurement on HSR (for context): opaque overdraw is removed in both submission orders; back-to-front blending
  cost is linear in layers; `discard` costs 4-8.5x (`WT/docs/APPLE_SOC_PLAYBOOK.md:159-163`, S-TBDR-2, B-13).

## 7. Metal 4 differences for tile pipelines / imageblocks

- **Descriptor**: `MTL4TileRenderPipelineDescriptor` derives from `MTL4PipelineDescriptor`
  (`SDK/MTL4TileRenderPipeline.h:22-24`); the tile function is an `MTL4FunctionDescriptor`
  (`tileFunctionDescriptor`, `:26`) instead of an `id<MTLFunction>` (`MTLTileRenderPipelineDescriptor.tileFunction`,
  `SDK/MTLRenderPipeline.h:586`). Concrete function descriptors: `MTL4LibraryFunctionDescriptor` (name + library,
  `SDK/MTL4LibraryFunctionDescriptor.h:22-28`), `MTL4SpecializedFunctionDescriptor` (function constants,
  `SDK/MTL4SpecializedFunctionDescriptor.h:24-33`), `MTL4StitchedFunctionDescriptor`
  (`SDK/MTL4StitchedFunctionDescriptor.h:22-28`).
- **Removed relative to Metal 3** (present in `MTLTileRenderPipelineDescriptor`, `SDK/MTLRenderPipeline.h:571-665`, absent
  from `SDK/MTL4TileRenderPipeline.h:22-61`): `tileBuffers` (buffer mutability), `binaryArchives`, `preloadedLibraries`,
  `linkedFunctions`, `supportAddingBinaryFunctions`, `maxCallStackDepth`, `shaderValidation`. **Added**:
  `staticLinkingDescriptor` (`:54`), `supportBinaryLinking` (`:57`). Kept: `rasterSampleCount`, `colorAttachments`
  (same `MTLTileRenderPipelineColorAttachmentDescriptorArray`), `threadgroupSizeMatchesTileSize`,
  `maxTotalThreadsPerThreadgroup`, `requiredThreadsPerThreadgroup`.
  Web page: https://developer.apple.com/documentation/metal/mtl4tilerenderpipelinedescriptor (abstract only, no
  discussion; "Introduced in iOS 26.0, iPadOS 26.0, Mac Catalyst 26.0, macOS 26.0, tvOS 26.0, and visionOS 26.0").
- **Kernel or fragment tile function in Metal 4**: the Metal 3 header says `tileFunction` is "The kernel or fragment
  function" (`SDK/MTLRenderPipeline.h:579-586`); the Metal 4 header only says "Configures the tile function that the
  render pipeline executes for each tile in the tile shader stage" (`SDK/MTL4TileRenderPipeline.h:25-26`). Whether an
  `MTL4TileRenderPipelineDescriptor` accepts a **fragment** function (needed for the layout-transition technique of
  section 2.10) is **UNVERIFIED**: the project only creates kernel-based tile pipelines
  (`WT/src/platform/metal/pipeline_cache.cpp:164-175`, `WT/bench/soc/b15_imageblock.cpp:123-126`).
- **Creation**: one compiler entry point for all render pipeline kinds — "Use this method to build any render pipeline
  type, including render, tile, and mesh render pipeline states. The type of the descriptor you pass indicates the
  pipeline type this method builds." (`SDK/MTL4Compiler.h:156-170`; async variants `:176`, `:291`, `:309`;
  specialization `:196-212`). Result type is the Metal 3 `id<MTLRenderPipelineState>`, so
  `imageblockSampleLength`, `imageblockMemoryLengthForDimensions:`, `threadgroupSizeMatchesTileSize`,
  `maxTotalThreadsPerThreadgroup` are read exactly as in Metal 3 (`SDK/MTLRenderPipeline.h:420-440`).
- **Archive lookup**: `-[MTL4Archive newRenderPipelineStateWithDescriptor:error:]` — "You create any kind of render
  pipeline states with this method, including: Traditional render pipelines, Mesh render pipelines, Tile render
  pipelines" (`SDK/MTL4Archive.h:73-86`; with dynamic linking `:88-100`); metal-cpp
  `MTL4::Archive::newRenderPipelineState(const MTL4::PipelineDescriptor*, NS::Error**)` (`CPP/MTL4Archive.hpp:53`).
  Project use: tile descriptors go through the same call as render and mesh descriptors
  (`WT/src/platform/metal/pipeline_cache.cpp:675-684`). Project measurement: under `MTL_SHADER_VALIDATION` every archive
  lookup fails with "MTL4Archive instances are not compatible with Metal shader validation"
  (`WT/src/platform/metal/pipeline_cache.cpp:284-288`).
- **Pipeline scripts (`metal-tt`)**: scripts come from `MTL4PipelineDataSetSerializer`
  (`serializeAsPipelinesScriptWithError:`, `SDK/MTL4PipelineDataSetSerializer.h:78-83`; "serialize a pipeline script
  suitable for the offline binary generator (`metal-tt`)", `:62-64`). The project's committed script
  `WT/shaders/pipelines.mtl4-json` has a `pipeline_descriptors.tile_render_pipeline_descriptors` array (line 92681,
  94 entries) whose entries use exactly these keys: `color_attachments[].pixel_format`,
  `required_threads_per_threadgroup` (3 integers), `threadgroup_size_matches_tile_size`, `tile_function_descriptor`
  (a `"fnd:<hash>"` reference into `function_descriptors`), plus `options` / `shader_reflection` on a few entries.
  No `raster_sample_count`, no `max_total_threads_per_threadgroup` and **no imageblock field** appears in the 94
  existing entries (all are kernel tile functions with an implicit `R32Uint` layout); whether an explicit-imageblock
  fragment pipeline adds any key to the script, in the tile section or in `render_pipeline_descriptors`, is
  **UNVERIFIED** (regenerate with `tools/harvest_pipelines.sh` and diff).
- **Render pass descriptor**: `MTL4RenderPassDescriptor` keeps `imageblockSampleLength`, `threadgroupMemoryLength`,
  `tileWidth`, `tileHeight` (`SDK/MTL4RenderPass.h:44-66`) and adds `supportColorAttachmentMapping` (`:126`).
- **Logical-to-physical colour attachment mapping** is new in Metal 4 and is documented as covering tile pipelines:
  `MTL4LogicalToPhysicalColorAttachmentMappingStateIdentity` "Treats the logical color attachment descriptor array for
  render and tile render pipelines to match the physical one." (`SDK/MTL4RenderPipeline.h:27-32`);
  `-[MTL4RenderCommandEncoder setColorAttachmentMap:]` (`SDK/MTL4RenderCommandEncoder.h:66-75`). The property
  `colorAttachmentMappingState` exists on `MTL4RenderPipelineDescriptor` (`SDK/MTL4RenderPipeline.h:225`) and
  `MTL4MeshRenderPipelineDescriptor` (`SDK/MTL4MeshRenderPipeline.h:222`) but **not** on
  `MTL4TileRenderPipelineDescriptor` (`SDK/MTL4TileRenderPipeline.h:22-61`). How `[[color(n)]]` indices of an implicit
  imageblock in a tile kernel resolve when a colour attachment map is set is **UNVERIFIED**.
- **Binding**: Metal 4 has no `setTileBuffer/Texture/SamplerState`; the tile stage reads an `MTL4ArgumentTable` bound with
  `setArgumentTable:atStages:` and `MTLRenderStageTile` (`SDK/MTL4RenderCommandEncoder.h:612-622`,
  `SDK/MTLRenderCommandEncoder.h:122`); fragment functions with imageblock data use the fragment-stage table as any
  other fragment function.
- **Dispatch**: same selector `dispatchThreadsPerTile:` (`SDK/MTL4RenderCommandEncoder.h:591-598`).
- **Additional binary functions**: `MTL4RenderPipelineBinaryFunctionsDescriptor.tileAdditionalBinaryFunctions`
  (`SDK/MTL4RenderPipeline.h:138-139`), `MTL4RenderPipelineDynamicLinkingDescriptor.tileLinkingDescriptor`
  (`SDK/MTL4LinkingDescriptor.h:80-81`).
- **Barriers**: `MTLStageTile` exists as a Metal 4 barrier stage (`SDK/MTLCommandEncoder.h:50-51`, enum `MTLStages` `:42-52`); the project measured
  that it is accepted but synchronises nothing and that fragment/tile cannot be the producer side of an intra-encoder
  barrier (`WT/docs/APPLE_SOC_PLAYBOOK.md:178-181`). Draw/dispatch ordering *inside* the pass still comes from the
  implicit tile-dispatch barriers described in MSL §5.1.9 and TT604 (section 2.10).
- **MSL**: nothing imageblock-specific changed for Metal 4 in the specification: §2.11, §4.5, §5.6 and §6.14 carry no
  "Metal 4" availability notes (the availability lines read "iOS: Metal 2 and later", "macOS: Metal 2.3 and later").
- **Feature tables**: imageblocks, tile shaders and raster order groups are listed as "Metal 3 & 4" features from Apple4
  (FST, feature table rows "Imageblocks", "Tile shaders", "Raster order groups").

## Open questions that need a measured prototype

Each item is something no primary source read for this document settles; "today" refers to M5 Max / macOS 27.x.

1. **Explicit `[[imageblock_data]]` in FRAGMENT functions under Metal 4.** The project has only kernel tile functions with
   imageblocks. Prototype: a fragment pipeline (`MTL4RenderPipelineDescriptor`) whose function takes and returns an
   explicit struct; check that it compiles (with and without `[[raster_order_group]]` on the master members — MSL §5.6.2
   says mandatory, the WWDC20 slide omits them), that `pso->imageblockSampleLength()` is non-zero, and that the data
   written by draw N is read by draw N+1 at the same pixel.
2. **Budget per tile size for fragment pipelines.** Does the kernel result (24 B explicit at 32x32, 56 B at 32x16 and
   16x16, reported = explicit + 8) hold when the pass also has the real colour attachments (HDR colour, etc.) and a
   depth attachment? How do implicit (attachment) bytes and explicit bytes add up against 32 KB / 64 B / 128 B / 256 KB
   (FST)? What are the "+8" bytes?
3. **Silent failure.** Without the validation layer, does an oversized explicit layout in a *fragment* pipeline fail at
   pipeline creation, at encoder creation ("creation of the render pass fails", OIT article) or silently skip the draws
   (as the tile kernel did in B-15)? The engine needs an a-priori check either way.
4. **Initial contents of explicit imageblock data** at the start of each tile (undefined per the absence of any statement;
   Apple's sample always initialises with a tile kernel). Measure the cost of the init dispatch (per-tile kernel versus a
   full-screen fragment draw) at 1080p/1440p.
5. **Partial render with live explicit imageblock data.** Force a parameter-buffer overflow (B-12 gives the knee:
   ~23.7 M small triangles with 16 varyings) between the draw that writes the imageblock and the draw/dispatch that reads
   it; verify the data (checksum as in B-15). Repeat with persistent threadgroup memory and with memoryless colour
   attachments read through `[[color(n)]]`. Record any `MTLCommandBufferErrorMemoryless`-class error from the Metal 4
   commit feedback.
6. **Ordering without a ROG on a `[[color(n)]]` input** (two overlapping translucent triangles, read-modify-write through
   programmable blending, with and without `raster_order_group`): is draw order already guaranteed (DL sample wording) or
   racy (TBDR article wording)? Needs a negative control like `--debug-lobe-guide-no-rog`.
7. **ROG cost.** Time of N overlapping layers writing an explicit imageblock in one group versus two groups (read group +
   write group) versus fixed-function blending (B-13 baseline: 0.14 → 1.26 ms for 1 → 16 layers).
8. **Early depth test for imageblock-writing fragments.** With depth write off and compare enabled, are fragments behind
   opaque depth shaded? Count executed fragments (atomic counter in a device buffer, or GPU time) with and without
   `[[early_fragment_tests]]`, and check that a rejected fragment does not modify the imageblock.
9. **`discard_fragment()` and imageblock output**: does a discarded fragment leave the explicit imageblock entry
   untouched?
10. **Aliasing attributes** `[[alias_implicit_imageblock]]` / `[[alias_implicit_imageblock_color(n)]]` under Metal 4:
    do they compile, do they reduce the reported sample length, and what do the aliased attachments contain afterwards?
11. **Fragment-based tile pipeline in Metal 4** (`MTL4TileRenderPipelineDescriptor` with a fragment function descriptor)
    to transition between two master explicit layouts in one pass (WWDC20 10632, 32:20): accepted by the compiler?
    harvested into `tile_render_pipeline_descriptors`? found by `MTL4Archive` lookup?
12. **Archive / `metal-tt` round trip** for explicit-imageblock pipelines: does the harvested script carry everything
    needed (the 94 existing tile entries have no imageblock key), and does the archive lookup hit?
13. **Shader validation** (`MTL_SHADER_VALIDATION`) with explicit imageblocks and tile dispatches in Metal 4 (the project
    already found validation-specific defects: archives rejected, constant-array reads corrupted).
14. **Sampling the depth attachment's texture** with depth write off (section 5.2): API validation verdict, shader
    validation verdict, and pixel correctness versus the documented alternative (depth copied to a colour attachment or
    to an explicit imageblock member by the opaque pass).
15. **Tile size trade-off.** 32x32 (larger tiles, 24 B explicit) versus 16x16 (56 B explicit, 4x the tiles): frame cost of
    the whole pass on Sponza-class content, including the tiling overhead Apple mentions ("a larger tile size yields
    better performance").
16. **Colour attachment mapping** (`setColorAttachmentMap:`) with implicit imageblock indices in tile kernels (section 7).
17. **Interaction with the render graph's fused render groups and GPU timing**: a tile dispatch is a timed unit boundary
    candidate (at most 4 timestamps per render encoder, project rule); verify that adding init/resolve dispatches does not
    break the per-pass timing or the "empty encoder" rule.
